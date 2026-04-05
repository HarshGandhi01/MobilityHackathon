#!/usr/bin/env python3
"""
maze_navigator.py – DFS Frontier Navigator with Backtracking
Robot: r1_mini  |  ROS 2

Strategy:
  - Treats the maze as a graph of decision nodes (junctions + dead ends)
  - Pushes unexplored branches onto a frontier stack (true DFS)
  - When locally stuck, backtracks along the recorded path to the nearest
    node that still has unexplored exits
  - Wall-follow correction keeps the robot centred in corridors between nodes
"""

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Odometry
import math, time

# ── Tunable parameters ────────────────────────────────────────────────────────
LIDAR_TOPIC       = '/r1_mini/lidar'
ODOM_TOPIC        = '/odom'
CMD_TOPIC         = 'cmd_vel'
LOG_FILE          = 'maze_navigator.log'
PATH_FILE         = 'path_taken.txt'

FRONT_CLEAR_DIST  = 0.80   # m – corridor is open ahead
SIDE_OPEN_DIST    = 0.90   # m – lateral branch is open

LINEAR_SPEED      = 0.30   # m/s
TURN_SPEED        = 0.55   # rad/s
CORRECTION_SPEED  = 0.20   # rad/s

FRONT_DEG         = 30
SIDE_DEG          = 60
FAR_DEG           = 120

UTURN_DURATION    = (math.pi / TURN_SPEED) * 1.10
GRID_CELL_SIZE    = 0.50   # m  (finer than before)

# How long to drive forward after a committed turn, to clear the junction
FORWARD_COMMIT_DURATION = 1.8   # s

# Backtracking: drive at reduced speed toward a waypoint
BACKTRACK_SPEED   = 0.25   # m/s
BACKTRACK_TURN    = 0.55   # rad/s
BACKTRACK_DIST_TOL = 0.35  # m  – "close enough" to waypoint
BACKTRACK_ANG_TOL  = 0.20  # rad
# ─────────────────────────────────────────────────────────────────────────────


class MazeNavigator(Node):
    def __init__(self):
        super().__init__('maze_navigator')

        self.pub       = self.create_publisher(Twist, CMD_TOPIC, 10)
        self.sub_lidar = self.create_subscription(LaserScan, LIDAR_TOPIC, self.scan_callback, 10)
        self.sub_odom  = self.create_subscription(Odometry, ODOM_TOPIC, self.odom_callback, 10)

        # Pose
        self.x = self.y = self.yaw = 0.0

        # ── Memory ─────────────────────────────────────────────────────────
        # visited_cells: set of (cx, cy) grid cells we've physically entered
        self.visited_cells: set = set()

        # Junction graph: maps cell -> list of exit dicts {yaw, label, explored}
        # We record every decision point and which exits we've taken.
        self.junction_branches: dict = {}

        # Navigation stack: list of (x, y) waypoints for backtracking
        self.nav_stack: list = []
        self.last_waypoint_cell = None   # avoid duplicates

        # ── State machine ──────────────────────────────────────────────────
        self.state       = 'STARTING'
        self._prev_state = None

        # Committed-turn bookkeeping
        self.intersection_turn_start = None
        self.TURN_DURATION           = (math.pi / 2) / TURN_SPEED

        # Committed-forward bookkeeping
        self.forward_commit_start = None

        # U-turn bookkeeping
        self.uturn_start = None
        self.uturn_dir   = 1.0

        # Backtrack target waypoint
        self.backtrack_waypoints: list = []

        # ── Path recording ─────────────────────────────────────────────────
        self.path       = []
        self.start_time = time.time()
        self.last_x = self.last_y = None

        # ── Logging ────────────────────────────────────────────────────────
        self.log_fh = open(LOG_FILE, 'w', buffering=1)
        self._log("=" * 52)
        self._log("DFS Frontier MazeNavigator started")
        self._log("=" * 52)

    # ── Logging ───────────────────────────────────────────────────────────────
    def _log(self, msg, level='INFO'):
        stamp = time.strftime('%H:%M:%S')
        line  = f"[{stamp}] [{level:4s}] {msg}"
        if level == 'WARN':
            self.get_logger().warn(msg)
        else:
            self.get_logger().info(msg)
        self.log_fh.write(line + '\n')

    def _change_state(self, new_state, reason=''):
        if new_state != self.state:
            self._log(f"STATE: {self.state} → {new_state}  ({reason})")
            self.state = new_state

    # ── Odometry ─────────────────────────────────────────────────────────────
    def odom_callback(self, msg: Odometry):
        self.x = msg.pose.pose.position.x
        self.y = msg.pose.pose.position.y

        q = msg.pose.pose.orientation
        siny = 2.0 * (q.w * q.z + q.x * q.y)
        cosy = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        self.yaw = math.atan2(siny, cosy)

        cell = self._cell(self.x, self.y)
        if cell not in self.visited_cells:
            self._log(f"MEMORY: new cell {cell}")
            self.visited_cells.add(cell)

        # Record nav-stack waypoints every ~GRID_CELL_SIZE metres
        if cell != self.last_waypoint_cell:
            self.nav_stack.append((self.x, self.y))
            self.last_waypoint_cell = cell

        # Path log
        t = time.time() - self.start_time
        if self.last_x is None or math.hypot(self.x - self.last_x, self.y - self.last_y) >= 0.10:
            self.path.append((self.x, self.y, t))
            self.last_x, self.last_y = self.x, self.y

    # ── Helpers ───────────────────────────────────────────────────────────────
    def _cell(self, x, y):
        return (int(round(x / GRID_CELL_SIZE)), int(round(y / GRID_CELL_SIZE)))

    def _cell_visited(self, angle_offset, dist=1.2):
        px = self.x + math.cos(self.yaw + angle_offset) * dist
        py = self.y + math.sin(self.yaw + angle_offset) * dist
        return self._cell(px, py) in self.visited_cells

    def _cmd(self, linear, angular):
        t = Twist()
        t.linear.x  = float(linear)
        t.angular.z = float(angular)
        self.pub.publish(t)

    def _zone_min(self, ranges, mid, inc, start_deg, end_deg, mirror=False):
        sign = -1 if mirror else 1
        i0 = mid + sign * int(math.radians(start_deg) / inc)
        i1 = mid + sign * int(math.radians(end_deg)   / inc)
        if i0 > i1:
            i0, i1 = i1, i0
        vals = [r for r in ranges[max(0, i0):min(len(ranges)-1, i1)+1]
                if math.isfinite(r) and r > 0.01]
        return min(vals) if vals else float('inf')

    def _parse_zones(self, msg: LaserScan):
        r, mid, inc = msg.ranges, len(msg.ranges) // 2, msg.angle_increment
        return {
            'front':       self._zone_min(r, mid, inc, 0,        FRONT_DEG),
            'front_left':  self._zone_min(r, mid, inc, FRONT_DEG, SIDE_DEG),
            'front_right': self._zone_min(r, mid, inc, FRONT_DEG, SIDE_DEG, True),
            'left':        self._zone_min(r, mid, inc, SIDE_DEG,  FAR_DEG),
            'right':       self._zone_min(r, mid, inc, SIDE_DEG,  FAR_DEG,  True),
        }

    def _angle_diff(self, a, b):
        """Shortest signed difference a - b, in [-π, π]."""
        d = a - b
        while d >  math.pi: d -= 2 * math.pi
        while d < -math.pi: d += 2 * math.pi
        return d

    # ── Junction memory ───────────────────────────────────────────────────────
    def _record_junction(self, left_open, front_open, right_open):
        """
        Register the current cell as a junction.
        Returns the list of unexplored exit dicts.
        """
        cell = self._cell(self.x, self.y)

        label_to_offset = {'L': math.pi/2, 'F': 0.0, 'R': -math.pi/2}
        open_map = {'L': left_open, 'F': front_open, 'R': right_open}

        if cell not in self.junction_branches:
            self.junction_branches[cell] = [
                {'yaw': self.yaw + label_to_offset[lbl], 'label': lbl, 'explored': False}
                for lbl in ['L', 'F', 'R'] if open_map[lbl]
            ]
            labels = [e['label'] for e in self.junction_branches[cell]]
            self._log(f"JUNCTION: recorded {cell} exits={labels}")
        else:
            # Merge any newly visible exits
            existing_yaws = [e['yaw'] for e in self.junction_branches[cell]]
            for lbl in ['L', 'F', 'R']:
                if not open_map[lbl]:
                    continue
                yaw = self.yaw + label_to_offset[lbl]
                if not any(abs(self._angle_diff(yaw, ey)) < 0.4 for ey in existing_yaws):
                    self.junction_branches[cell].append({'yaw': yaw, 'label': lbl, 'explored': False})
                    self._log(f"JUNCTION: added exit {lbl} to {cell}")

        return [e for e in self.junction_branches[cell] if not e['explored']]

    def _mark_exit_explored(self, angle_offset):
        """Mark the exit closest to (self.yaw + angle_offset) as explored."""
        cell = self._cell(self.x, self.y)
        target_yaw = self.yaw + angle_offset
        if cell not in self.junction_branches:
            return
        best, best_diff = None, float('inf')
        for e in self.junction_branches[cell]:
            d = abs(self._angle_diff(e['yaw'], target_yaw))
            if d < best_diff:
                best, best_diff = e, d
        if best and best_diff < 0.5:
            best['explored'] = True
            self._log(f"JUNCTION: marked exit {best['label']} explored at {cell}")

    def _nearest_frontier_waypoints(self):
        """
        Walk backward through nav_stack to find the nearest junction with
        unexplored exits.  Returns waypoints (nearest-first) to drive there.
        """
        for i in range(len(self.nav_stack) - 1, -1, -1):
            wx, wy = self.nav_stack[i]
            cell = self._cell(wx, wy)
            if cell in self.junction_branches:
                unexplored = [e for e in self.junction_branches[cell] if not e['explored']]
                if unexplored:
                    self._log(f"BACKTRACK: frontier at cell {cell}, step {i}")
                    # Waypoints: from current pos back to the frontier cell
                    return list(reversed(self.nav_stack[i:]))
        return []

    # ── Backtrack driving ─────────────────────────────────────────────────────
    def _drive_toward(self, tx, ty):
        """P-controller toward (tx, ty). Returns True when arrived."""
        dx = tx - self.x
        dy = ty - self.y
        dist = math.hypot(dx, dy)

        if dist < BACKTRACK_DIST_TOL:
            return True

        target_yaw = math.atan2(dy, dx)
        ang_err    = self._angle_diff(target_yaw, self.yaw)

        if abs(ang_err) > BACKTRACK_ANG_TOL:
            self._cmd(0.0, math.copysign(BACKTRACK_TURN, ang_err))
        else:
            correction = max(-BACKTRACK_TURN, min(BACKTRACK_TURN, ang_err * 1.5))
            self._cmd(BACKTRACK_SPEED, correction)

        return False

    # ── Main sensor callback ──────────────────────────────────────────────────
    def scan_callback(self, msg: LaserScan):
        z  = self._parse_zones(msg)
        f  = z['front'];  fl = z['front_left'];  fr = z['front_right']
        l  = z['left'];   r  = z['right']

        # ── Committed turn ────────────────────────────────────────────────
        if self.state in ('TURN_LEFT_COMMITTED', 'TURN_RIGHT_COMMITTED'):
            elapsed = time.time() - self.intersection_turn_start
            if elapsed < self.TURN_DURATION:
                dir_ = 1.0 if self.state == 'TURN_LEFT_COMMITTED' else -1.0
                self._cmd(0.0, dir_ * TURN_SPEED)
                return
            self.forward_commit_start = time.time()
            self._change_state('FORWARD_COMMITTED', 'turn done')
            return

        # ── Committed forward ─────────────────────────────────────────────
        if self.state == 'FORWARD_COMMITTED':
            if time.time() - self.forward_commit_start < FORWARD_COMMIT_DURATION:
                if f > 0.4:
                    self._cmd(LINEAR_SPEED, 0.0)
                else:
                    self._change_state('FORWARD', 'wall ahead during commit')
                return
            self._change_state('FORWARD', 'forward commit done')

        # ── U-turn ────────────────────────────────────────────────────────
        if self.state == 'UTURN':
            if time.time() - self.uturn_start < UTURN_DURATION:
                self._cmd(0.0, self.uturn_dir * TURN_SPEED)
                return
            self.forward_commit_start = time.time()
            self._change_state('FORWARD_COMMITTED', 'u-turn done')
            return

        # ── Backtracking ──────────────────────────────────────────────────
        if self.state == 'BACKTRACKING':
            if self.backtrack_waypoints:
                tx, ty = self.backtrack_waypoints[0]
                if self._drive_toward(tx, ty):
                    self.backtrack_waypoints.pop(0)
                    self._log(f"BACKTRACK: waypoint reached, {len(self.backtrack_waypoints)} remaining")
            if not self.backtrack_waypoints:
                self._change_state('FORWARD', 'backtrack complete — at frontier')
            return

        # ── Normal navigation ─────────────────────────────────────────────
        left_open  = l > SIDE_OPEN_DIST  and fl > FRONT_CLEAR_DIST
        right_open = r > SIDE_OPEN_DIST  and fr > FRONT_CLEAR_DIST
        front_open = f > FRONT_CLEAR_DIST

        # Dead end → U-turn
        if not front_open and not left_open and not right_open:
            self.uturn_dir   = 1.0 if l >= r else -1.0
            self.uturn_start = time.time()
            self._cmd(0.0, self.uturn_dir * TURN_SPEED)
            self._change_state('UTURN', f'dead end F={f:.2f} L={l:.2f} R={r:.2f}')
            return

        open_count = sum([left_open, front_open, right_open])

        # ── Junction: record and apply DFS choice ─────────────────────────
        if open_count > 1:
            unexplored = self._record_junction(left_open, front_open, right_open)

            # DFS priority: front first (avoids spinning on open areas),
            # then left, then right — all filtered by physical visit status.
            chosen = None
            label_to_offset = {'F': 0.0, 'L': math.pi/2, 'R': -math.pi/2}
            for pref in ['F', 'L', 'R']:
                candidate = next((e for e in unexplored if e['label'] == pref), None)
                if candidate and not self._cell_visited(label_to_offset[pref]):
                    chosen = candidate
                    break

            # Fallback: any unexplored exit even if cell looks visited
            # (handles odometry drift scenarios)
            if chosen is None and unexplored:
                chosen = unexplored[0]

            if chosen:
                self._mark_exit_explored(label_to_offset[chosen['label']])
                if chosen['label'] == 'L':
                    self.intersection_turn_start = time.time()
                    self._cmd(0.0, TURN_SPEED)
                    self._change_state('TURN_LEFT_COMMITTED', 'DFS: left')
                elif chosen['label'] == 'R':
                    self.intersection_turn_start = time.time()
                    self._cmd(0.0, -TURN_SPEED)
                    self._change_state('TURN_RIGHT_COMMITTED', 'DFS: right')
                else:
                    correction = (
                        -CORRECTION_SPEED if fl < 0.45
                        else CORRECTION_SPEED * 0.6 if fl > SIDE_OPEN_DIST
                        else 0.0
                    )
                    self._cmd(LINEAR_SPEED, correction)
                    self._change_state('FORWARD', 'DFS: front')
                return

            # All exits at this junction explored → backtrack to frontier
            self._log("BACKTRACK: junction exhausted, seeking next frontier")
            waypoints = self._nearest_frontier_waypoints()
            if waypoints:
                self.backtrack_waypoints = waypoints
                self._change_state('BACKTRACKING', f'{len(waypoints)} waypoints')
            else:
                self._log("COMPLETE: no frontiers remain — maze fully explored!", 'WARN')
                self._cmd(0.0, 0.0)
            return

        # ── Single corridor: centred wall-follow ──────────────────────────
        if front_open:
            if   fl < 0.35:               angular = -CORRECTION_SPEED * 1.2
            elif fr < 0.35:               angular =  CORRECTION_SPEED * 1.2
            elif fl < 0.55 and fl < fr:   angular = -CORRECTION_SPEED * 0.5
            elif fr < 0.55 and fr < fl:   angular =  CORRECTION_SPEED * 0.5
            else:                          angular = 0.0
            self._cmd(LINEAR_SPEED, angular)
            self._change_state('FORWARD', 'corridor')
            return

        # ── Blind corner (only one side open) ────────────────────────────
        if left_open:
            self.intersection_turn_start = time.time()
            self._cmd(0.0, TURN_SPEED)
            self._change_state('TURN_LEFT_COMMITTED', 'blind left corner')
        elif right_open:
            self.intersection_turn_start = time.time()
            self._cmd(0.0, -TURN_SPEED)
            self._change_state('TURN_RIGHT_COMMITTED', 'blind right corner')

    # ── Shutdown ──────────────────────────────────────────────────────────────
    def _save_path(self):
        with open(PATH_FILE, 'w') as f:
            f.write("# x(m)      y(m)      t(s)\n")
            for x, y, t in self.path:
                f.write(f"{x:+.4f}   {y:+.4f}   {t:.2f}\n")

    def shutdown(self):
        self._cmd(0.0, 0.0)
        self._save_path()
        self._log(
            f"Shutdown. Visited {len(self.visited_cells)} cells, "
            f"recorded {len(self.junction_branches)} junctions."
        )
        self.log_fh.close()


def main(args=None):
    rclpy.init(args=args)
    node = MazeNavigator()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.shutdown()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()