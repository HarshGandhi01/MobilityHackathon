#!/usr/bin/env python3
"""
pledge_navigator.py  –  v4  (Topic Fixes + Open Space Optimization)
=========================================================================
ROS 2 Humble | Differential-drive UGV | Map-less Pledge Algorithm
"""

import math
import time
from collections import defaultdict

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Twist

# ═══════════════════════════════════════════════════════════════════════════════
#  TUNABLE PARAMETERS
# ═══════════════════════════════════════════════════════════════════════════════

BASE_HEADING_RAD: float = 0.0   # 0 = East (+X axis). Change if start is rotated.

# ── Distance thresholds (metres) ──────────────────────────────────────────────
OBSTACLE_DIST: float   = 0.85   # [UPDATED] enter WALL_FOLLOWING when front < this
WALL_DIST: float       = 0.50   # desired right-wall standoff in WF
WALL_FAR: float        = 1.00   # [UPDATED] right wall "lost" threshold in WF
DEAD_END_DIST: float   = 0.32   # ALL three arcs < this -> true dead end

# ── Speeds ────────────────────────────────────────────────────────────────────
LINEAR_SPEED: float    = 0.18   # m/s cruise
TURN_SPEED: float      = 0.40   # rad/s in recovery / cornering
WF_TURN_SPEED: float   = 0.35   # rad/s inside wall-follower

# ── Pledge tolerances ─────────────────────────────────────────────────────────
TURN_ZERO_TOL: float   = math.radians(15.0)
HEADING_TOL: float     = math.radians(18.0)

# ── Wall-follower PD ─────────────────────────────────────────────────────────
WF_KP: float           = 1.20
WF_KD: float           = 0.50
WF_FRONT_CLEAR: float  = 0.42   # front blocked threshold inside WF

# ── Stuck detection ───────────────────────────────────────────────────────────
STUCK_TIMEOUT: float   = 5.0    # seconds of non-movement before recovery
STUCK_DIST: float      = 0.07   # metres – "meaningful" displacement per tick
BACKUP_DURATION: float = 1.6    # seconds to reverse in STUCK_RECOVERY

# ── Anti-loop visited grid ────────────────────────────────────────────────────
CELL_SIZE: float       = 0.45   # metres per cell
REVISIT_HEAT_LIMIT: int = 4     # cells visited this many times are "hot"
MIN_TRAVEL_BEFORE_BACKTRACK: float = 1.0   # metres

# ── Recovery spin precision ───────────────────────────────────────────────────
SPIN_ALIGN_TOL: float  = math.radians(6.0)   # stop spinning when within 6°

# ═══════════════════════════════════════════════════════════════════════════════
#  UTILITIES
# ═══════════════════════════════════════════════════════════════════════════════

def quat_to_yaw(qx, qy, qz, qw):
    return math.atan2(2.0 * (qw * qz + qx * qy),
                      1.0 - 2.0 * (qy * qy + qz * qz))

def angle_diff(a, b):
    """Shortest signed difference a-b, wrapped to (-π, π]."""
    return math.atan2(math.sin(a - b), math.cos(a - b))

def cell_key(x, y):
    return (int(math.floor(x / CELL_SIZE)),
            int(math.floor(y / CELL_SIZE)))

def fmt(v):
    """Format a float to 2 dp for logs."""
    return f"{v:.2f}"

# ═══════════════════════════════════════════════════════════════════════════════
#  NODE
# ═══════════════════════════════════════════════════════════════════════════════

class PledgeNavigator(Node):

    # FSM state IDs
    MOVE_TO_HEADING = 0
    WALL_FOLLOWING  = 1
    STUCK_RECOVERY  = 2   # phase 0 = backup, phase 1 = spin to target
    DEAD_END        = 3   # spin in place to best free heading
    BACKTRACK       = 4   # turn to least-visited + most open heading

    STATE_NAMES = {
        0: "MOVE_TO_HEADING",
        1: "WALL_FOLLOWING",
        2: "STUCK_RECOVERY",
        3: "DEAD_END",
        4: "BACKTRACK",
    }

    def __init__(self):
        super().__init__('pledge_navigator')

        # ── ROS I/O ───────────────────────────────────────────────────────────
        # [UPDATED] Using relative paths for cmd_vel and odom to match namespaces
        self._cmd_pub = self.create_publisher(Twist, 'cmd_vel', 10)
        self.create_subscription(LaserScan, '/r1_mini/lidar', self._lidar_cb, 10)
        self.create_subscription(Odometry,  'odom',          self._odom_cb,  10)

        # ── LiDAR cache (8 cones) ─────────────────────────────────────────────
        self._d: dict[str, float] = {
            'F':  float('inf'),   # front        0°  ±20°
            'FR': float('inf'),   # front-right -45° ±20°
            'R':  float('inf'),   # right       -90° ±35°
            'RR': float('inf'),   # rear-right -135° ±20°
            'Re': float('inf'),   # rear         180° ±20°
            'RL': float('inf'),   # rear-left   135° ±20°
            'L':  float('inf'),   # left         90° ±35°
            'FL': float('inf'),   # front-left   45° ±20°
        }

        # ── Odometry ─────────────────────────────────────────────────────────
        self._pos_x       = 0.0
        self._pos_y       = 0.0
        self._current_yaw = 0.0
        self._prev_yaw    = None

        # ── Pledge counter ────────────────────────────────────────────────────
        self._accumulated_turn = 0.0

        # ── FSM ───────────────────────────────────────────────────────────────
        self._state = self.MOVE_TO_HEADING

        # ── Wall-follower ─────────────────────────────────────────────────────
        self._prev_right_err = 0.0

        # ── Stuck detection ───────────────────────────────────────────────────
        self._last_moved_time = time.time()
        self._last_check_pos  = (0.0, 0.0)
        self._stuck_check_ts  = time.time()

        # ── Recovery state ────────────────────────────────────────────────────
        self._recovery_start      = 0.0
        self._recovery_phase      = 0       # 0=backup 1=spin
        self._recovery_target_yaw = 0.0

        # ── Visited-cell heat map ─────────────────────────────────────────────
        self._visit_counts = defaultdict(int)
        self._last_cell    = cell_key(0.0, 0.0)

        self._dist_since_recovery = 0.0
        self._last_recovery_pos   = (0.0, 0.0)

        # ── Diagnostics ───────────────────────────────────────────────────────
        self._tick            = 0
        self._state_enter_ts  = time.time()
        self._state_enter_pos = (0.0, 0.0)

        self.create_timer(0.10, self._control_loop)

        self.get_logger().info(
            f"\n{'═'*60}\n"
            f"  PledgeNavigator v4  –  Namespace & Donut Fixes\n"
            f"  Base heading : {math.degrees(BASE_HEADING_RAD):.1f}°\n"
            f"  Cell size    : {CELL_SIZE} m\n"
            f"  Obstacle dist: {OBSTACLE_DIST} m\n"
            f"  Dead-end dist: {DEAD_END_DIST} m\n"
            f"  Stuck timeout: {STUCK_TIMEOUT} s\n"
            f"{'═'*60}"
        )

    # ═══════════════════════════════════════════════════════════════════════════
    #  LIDAR HELPER
    # ═══════════════════════════════════════════════════════════════════════════

    def get_min_distance(self, msg, target_angle_deg, fov_deg):
        target_rad   = math.radians(target_angle_deg)
        half_fov_rad = math.radians(fov_deg) / 2.0
        min_dist     = msg.range_max
        for i, r in enumerate(msg.ranges):
            angle = msg.angle_min + i * msg.angle_increment
            diff  = abs(math.atan2(math.sin(angle - target_rad),
                                   math.cos(angle - target_rad)))
            if diff <= half_fov_rad:
                if math.isnan(r) or r <= msg.range_min:
                    return 0.0
                if not math.isinf(r) and r < min_dist:
                    min_dist = r
        return min_dist

    def _dist_along(self, abs_heading_rad, fov_deg=40.0):
        if hasattr(self, '_lidar_msg') and self._lidar_msg is None:
            return float('inf')
        sensor_angle_deg = math.degrees(
            angle_diff(abs_heading_rad, self._current_yaw))
        return self.get_min_distance(self._lidar_msg, sensor_angle_deg, fov_deg)

    # ═══════════════════════════════════════════════════════════════════════════
    #  CALLBACKS
    # ═══════════════════════════════════════════════════════════════════════════

    def _lidar_cb(self, msg):
        self._lidar_msg = msg
        d = self._d
        d['F']  = self.get_min_distance(msg,   0.0, 40.0)
        d['FR'] = self.get_min_distance(msg, -45.0, 40.0)
        d['R']  = self.get_min_distance(msg, -90.0, 70.0)
        d['RR'] = self.get_min_distance(msg,-135.0, 40.0)
        d['Re'] = self.get_min_distance(msg, 180.0, 40.0)
        d['RL'] = self.get_min_distance(msg, 135.0, 40.0)
        d['L']  = self.get_min_distance(msg,  90.0, 70.0)
        d['FL'] = self.get_min_distance(msg,  45.0, 40.0)

    def _odom_cb(self, msg):
        q = msg.pose.pose.orientation
        new_yaw = quat_to_yaw(q.x, q.y, q.z, q.w)
        new_x   = msg.pose.pose.position.x
        new_y   = msg.pose.pose.position.y

        if self._prev_yaw is not None and self._state == self.WALL_FOLLOWING:
            delta = angle_diff(new_yaw, self._prev_yaw)
            self._accumulated_turn += delta

        self._prev_yaw    = new_yaw
        self._current_yaw = new_yaw
        self._pos_x       = new_x
        self._pos_y       = new_y

        ck = cell_key(new_x, new_y)
        if ck != self._last_cell:
            self._visit_counts[ck] += 1
            self._last_cell = ck

        lx, ly = self._last_recovery_pos
        self._dist_since_recovery = math.hypot(new_x - lx, new_y - ly)

    # ═══════════════════════════════════════════════════════════════════════════
    #  ANTI-LOOP / FREE-SPACE HELPERS
    # ═══════════════════════════════════════════════════════════════════════════

    def _heat_at_heading(self, abs_heading_rad):
        dx = math.cos(abs_heading_rad) * CELL_SIZE
        dy = math.sin(abs_heading_rad) * CELL_SIZE
        return self._visit_counts[cell_key(self._pos_x + dx, self._pos_y + dy)]

    def _best_free_heading(self):
        HEAT_PENALTY = 0.30
        candidates = []
        for rel_deg in [0, 45, -45, 90, -90, 135, -135, 180]:
            abs_h = BASE_HEADING_RAD + math.radians(rel_deg)
            free  = self._dist_along(abs_h, fov_deg=40.0)
            heat  = self._heat_at_heading(abs_h)
            score = free - heat * HEAT_PENALTY
            dev   = abs(angle_diff(abs_h, BASE_HEADING_RAD))
            candidates.append((score, -dev, abs_h, rel_deg, free, heat))

        candidates.sort(key=lambda c: (c[0], c[1]), reverse=True)
        return candidates[0][2]

    def _all_neighbours_hot(self):
        for rel_deg in [0, 90, -90, 180]:
            h = BASE_HEADING_RAD + math.radians(rel_deg)
            if self._heat_at_heading(h) < REVISIT_HEAT_LIMIT:
                return False
        return True

    def _forward_cell_hot(self):
        return (self._heat_at_heading(self._current_yaw) >= REVISIT_HEAT_LIMIT
                and not self._all_neighbours_hot())

    def _is_dead_end(self):
        d = self._d
        return (d['F']  < DEAD_END_DIST and
                d['FL'] < DEAD_END_DIST and
                d['FR'] < DEAD_END_DIST)

    def _check_stuck(self):
        now = time.time()
        if now - self._stuck_check_ts < 1.0:
            return False
        self._stuck_check_ts = now

        cx, cy   = self._pos_x, self._pos_y
        lx, ly   = self._last_check_pos
        moved    = math.hypot(cx - lx, cy - ly)
        self._last_check_pos = (cx, cy)

        if moved < STUCK_DIST:
            idle = now - self._last_moved_time
            if idle > STUCK_TIMEOUT:
                return True
        else:
            self._last_moved_time = now
        return False

    # ═══════════════════════════════════════════════════════════════════════════
    #  CONTROL LOOP
    # ═══════════════════════════════════════════════════════════════════════════

    def _control_loop(self):
        self._tick += 1
        cmd = Twist()

        if self._tick % 10 == 0:
            d   = self._d
            ck  = self._last_cell
            idle = time.time() - self._last_moved_time
            self.get_logger().debug(
                f"[{self.STATE_NAMES[self._state]:<17}] "
                f"pos=({self._pos_x:.2f},{self._pos_y:.2f}) "
                f"yaw={math.degrees(self._current_yaw):+6.1f}° "
                f"acc={math.degrees(self._accumulated_turn):+6.1f}° | "
                f"F={d['F']:.2f} FR={d['FR']:.2f} R={d['R']:.2f} | "
                f"idle={idle:.1f}s"
            )

        if self._state not in (self.STUCK_RECOVERY, self.DEAD_END, self.BACKTRACK):
            if self._check_stuck():
                self._enter_recovery(self.STUCK_RECOVERY, reason="idle timeout")
                self._cmd_pub.publish(cmd)
                return

        if   self._state == self.MOVE_TO_HEADING: cmd = self._run_move_to_heading()
        elif self._state == self.WALL_FOLLOWING:  cmd = self._run_wall_following()
        elif self._state == self.STUCK_RECOVERY:  cmd = self._run_stuck_recovery()
        elif self._state == self.DEAD_END:         cmd = self._run_dead_end()
        elif self._state == self.BACKTRACK:        cmd = self._run_backtrack()

        self._cmd_pub.publish(cmd)

    # ═══════════════════════════════════════════════════════════════════════════
    #  STATE IMPLEMENTATIONS
    # ═══════════════════════════════════════════════════════════════════════════

    def _run_move_to_heading(self):
        cmd = Twist()
        d   = self._d

        if self._is_dead_end():
            self._enter_recovery(self.DEAD_END, reason="dead-end in MTH"); return cmd

        if d['F'] < OBSTACLE_DIST:
            self._enter_wall_following(reason=f"front={d['F']:.2f}m"); return cmd

        if (self._forward_cell_hot()
                and self._dist_since_recovery >= MIN_TRAVEL_BEFORE_BACKTRACK):
            self._enter_recovery(self.BACKTRACK, reason="cell hot in MTH"); return cmd

        heading_err   = angle_diff(BASE_HEADING_RAD, self._current_yaw)
        cmd.linear.x  = LINEAR_SPEED
        cmd.angular.z = max(-TURN_SPEED, min(TURN_SPEED, 1.20 * heading_err))
        return cmd

    def _run_wall_following(self):
        cmd = Twist()
        d   = self._d

        if self._is_dead_end():
            self._enter_recovery(self.DEAD_END, reason="dead-end in WF"); return cmd

        h_err    = abs(angle_diff(BASE_HEADING_RAD, self._current_yaw))
        t_zero   = abs(self._accumulated_turn) < TURN_ZERO_TOL
        h_ok     = h_err < HEADING_TOL
        f_open   = d['F'] > OBSTACLE_DIST
        not_hot  = (not self._forward_cell_hot()) or self._all_neighbours_hot()

        if t_zero and h_ok and f_open and not_hot:
            self._enter_move_to_heading(reason="Pledge escape"); return cmd

        if (f_open and self._forward_cell_hot()
                and self._dist_since_recovery >= MIN_TRAVEL_BEFORE_BACKTRACK):
            self._enter_recovery(self.BACKTRACK, reason="cell hot in WF"); return cmd

        if d['F'] < WF_FRONT_CLEAR:
            cmd.linear.x  = 0.0
            cmd.angular.z = WF_TURN_SPEED
            return cmd

        if d['R'] > WALL_FAR and d['FR'] > WALL_FAR and d['F'] > OBSTACLE_DIST:
            cmd.linear.x  = LINEAR_SPEED * 0.55
            cmd.angular.z = -WF_TURN_SPEED * 0.55
            return cmd

        right_err            = d['R'] - WALL_DIST
        d_err                = right_err - self._prev_right_err
        self._prev_right_err = right_err
        corr = -(WF_KP * right_err + WF_KD * d_err)
        corr = max(-WF_TURN_SPEED, min(WF_TURN_SPEED, corr))

        cmd.linear.x  = LINEAR_SPEED
        cmd.angular.z = corr
        return cmd

    def _run_stuck_recovery(self):
        cmd     = Twist()
        elapsed = time.time() - self._recovery_start

        if self._recovery_phase == 0:
            cmd.linear.x = -LINEAR_SPEED
            if elapsed > BACKUP_DURATION:
                self._recovery_target_yaw = self._best_free_heading()
                self._recovery_phase      = 1
                self._recovery_start      = time.time()
        else:
            err = angle_diff(self._recovery_target_yaw, self._current_yaw)
            if abs(err) < SPIN_ALIGN_TOL:
                self._accumulated_turn = 0.0
                self._enter_move_to_heading(reason="stuck recovery done")
            else:
                cmd.angular.z = math.copysign(TURN_SPEED, err)
        return cmd

    def _run_dead_end(self):
        cmd = Twist()
        err = angle_diff(self._recovery_target_yaw, self._current_yaw)
        if abs(err) < SPIN_ALIGN_TOL:
            self._accumulated_turn = 0.0
            self._enter_move_to_heading(reason="dead-end recovery done")
            return cmd
        cmd.angular.z = math.copysign(TURN_SPEED, err)
        return cmd

    def _run_backtrack(self):
        cmd = Twist()
        err = angle_diff(self._recovery_target_yaw, self._current_yaw)
        if abs(err) < SPIN_ALIGN_TOL:
            self._accumulated_turn = 0.0
            self._enter_move_to_heading(reason="backtrack done")
            return cmd
        cmd.angular.z = math.copysign(TURN_SPEED * 0.75, err)
        return cmd

    # ═══════════════════════════════════════════════════════════════════════════
    #  TRANSITION HELPERS
    # ═══════════════════════════════════════════════════════════════════════════

    def _enter_wall_following(self, reason=""):
        self.get_logger().info(f"→ WALL_FOLLOWING [{reason}]")
        self._accumulated_turn = 0.0
        self._prev_right_err   = 0.0
        self._state_enter_ts   = time.time()
        self._state_enter_pos  = (self._pos_x, self._pos_y)
        self._state            = self.WALL_FOLLOWING

    def _enter_move_to_heading(self, reason=""):
        self.get_logger().info(f"→ MOVE_TO_HEADING [{reason}]")
        self._accumulated_turn    = 0.0
        self._state               = self.MOVE_TO_HEADING
        self._state_enter_ts      = time.time()
        self._state_enter_pos     = (self._pos_x, self._pos_y)
        self._last_moved_time     = time.time()
        self._last_check_pos      = (self._pos_x, self._pos_y)

    def _enter_recovery(self, mode, reason=""):
        target  = self._best_free_heading()
        self.get_logger().warn(f"→ {self.STATE_NAMES[mode]} [{reason}] -> target_yaw={math.degrees(target):.1f}°")
        self._state               = mode
        self._recovery_start      = time.time()
        self._recovery_phase      = 0
        self._accumulated_turn    = 0.0
        self._recovery_target_yaw = target
        self._state_enter_ts      = time.time()
        self._state_enter_pos     = (self._pos_x, self._pos_y)
        self._last_recovery_pos   = (self._pos_x, self._pos_y)
        self._dist_since_recovery = 0.0
        self._last_moved_time     = time.time()
        self._last_check_pos      = (self._pos_x, self._pos_y)


# ═══════════════════════════════════════════════════════════════════════════════

def main(args=None):
    rclpy.init(args=args)
    node = PledgeNavigator()
    node._lidar_msg = None
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node._cmd_pub.publish(Twist())
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()