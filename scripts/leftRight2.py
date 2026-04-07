#!/usr/bin/env python3
"""
maze_navigator.py – Reduced Decision Reactive Navigation (Tremaux)
Robot: r1_mini  |  ROS 2
"""

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Odometry
import math, time
from collections import namedtuple

# ══════════════════════════════════════════════════════════════════════════════
#  PARAMETERS
# ══════════════════════════════════════════════════════════════════════════════

LIDAR_TOPIC        = '/r1_mini/lidar'
ODOM_TOPIC         = '/odom'
CMD_TOPIC          = 'cmd_vel'
LOG_FILE           = 'maze_navigator.log'
PATH_FILE          = 'path_taken.txt'

FRONT_CLEAR_DIST   = 0.60   # m
SIDE_OPEN_DIST     = 0.85  # m
LIDAR_MIN_RANGE    = 0.12   # m
LIDAR_MAX_RANGE    = 30.0   # m

DEAD_END_THRESHOLD = 3.50  # m
CORRIDOR_SLICE_DEG = 45     # °
VIRTUAL_MAP_STEP   = 0.40   # m

# --- INCREASED SPEEDS ---
LINEAR_SPEED       = 3.0   # m/s
TURN_SPEED         = 0.5   # rad/s
CORRECTION_SPEED   = 0.35   # rad/s

FRONT_DEG          = 30
SIDE_DEG           = 60
FAR_DEG            = 120

GRID_CELL_SIZE     = 0.60   # m

CorridorInfo = namedtuple('CorridorInfo', ['max_depth', 'mean_depth', 'is_dead_end', 'ray_count'])

# ══════════════════════════════════════════════════════════════════════════════
#  NODE
# ══════════════════════════════════════════════════════════════════════════════

class MazeNavigator(Node):

    def __init__(self):
        super().__init__('maze_navigator')

        self.pub       = self.create_publisher(Twist, CMD_TOPIC, 10)
        self.sub_lidar = self.create_subscription(LaserScan, LIDAR_TOPIC, self.scan_callback, 10)
        self.sub_odom  = self.create_subscription(Odometry, ODOM_TOPIC, self.odom_callback, 10)

        self.x   = 0.0
        self.y   = 0.0
        self.yaw = 0.0
        self.visited_cells = set()
        self.closed_cells = set()
        self.is_retreating = False

        self.state       = 'STARTING'
        
        # Decision Limiter (as requested)
        self.last_decision_time = 0.0
        self.decision_cooldown = 0.3 # 300ms debounce
        self.current_cmd = (0.0, 0.0)

        self.path       = []
        self.start_time = time.time()
        self.last_x = self.last_y = None

        self.log_fh = open(LOG_FILE, 'w', buffering=1)
        self._log("=" * 60)
        self._log("MazeNavigator – Reactive Tremaux Navigation (High Speed)")
        self._log("=" * 60)

    def _log(self, msg, level='INFO'):
        stamp = time.strftime('%H:%M:%S')
        line  = f"[{stamp}] [{level:4s}] {msg}"
        self.get_logger().info(msg) if level != 'WARN' else self.get_logger().warn(msg)
        self.log_fh.write(line + '\n')

    def _change_state(self, new_state, reason):
        if new_state != self.state:
            self._log(f"STATE CHANGE: {self.state} -> {new_state} | {reason}")
            self.state = new_state

    def odom_callback(self, msg: Odometry):
        self.x = msg.pose.pose.position.x
        self.y = msg.pose.pose.position.y

        q = msg.pose.pose.orientation
        siny = 2.0 * (q.w * q.z + q.x * q.y)
        cosy = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        self.yaw = math.atan2(siny, cosy)

        current_cell = (int(round(self.x / GRID_CELL_SIZE)), int(round(self.y / GRID_CELL_SIZE)))
        if current_cell not in self.visited_cells:
            self.visited_cells.add(current_cell)

        if getattr(self, 'is_retreating', False) and self.state == 'FORWARD':
            back_x = self.x - math.cos(self.yaw) * 0.4
            back_y = self.y - math.sin(self.yaw) * 0.4
            closed_cell = (int(round(back_x / GRID_CELL_SIZE)), int(round(back_y / GRID_CELL_SIZE)))
            if closed_cell not in self.closed_cells:
                self.closed_cells.add(closed_cell)

        t = time.time() - self.start_time
        if self.last_x is None or math.hypot(self.x - self.last_x, self.y - self.last_y) >= 0.10:
            self.path.append((self.x, self.y, t))
            self.last_x, self.last_y = self.x, self.y

    def _cmd(self, linear, angular):
        t = Twist()
        t.linear.x, t.angular.z = float(linear), float(angular)
        self.current_cmd = (float(linear), float(angular))
        self.pub.publish(t)

    def _zone_min(self, ranges, mid, inc, start_deg, end_deg, mirror=False):
        sign = -1 if mirror else 1
        i0 = mid + sign * int(math.radians(start_deg) / inc)
        i1 = mid + sign * int(math.radians(end_deg)   / inc)
        if i0 > i1:
            i0, i1 = i1, i0
        vals = [r for r in ranges[max(0, i0):min(len(ranges)-1, i1)+1] if math.isfinite(r) and r > LIDAR_MIN_RANGE]
        return min(vals) if vals else float('inf')

    def _parse_zones(self, msg: LaserScan):
        r, mid, inc = msg.ranges, len(msg.ranges) // 2, msg.angle_increment
        return {
            'front'      : self._zone_min(r, mid, inc, 0,         FRONT_DEG),
            'front_left' : self._zone_min(r, mid, inc, FRONT_DEG, SIDE_DEG),
            'front_right': self._zone_min(r, mid, inc, FRONT_DEG, SIDE_DEG, True),
            'left'       : self._zone_min(r, mid, inc, SIDE_DEG,  FAR_DEG),
            'right'      : self._zone_min(r, mid, inc, SIDE_DEG,  FAR_DEG,  True),
        }

    def _is_unvisited(self, angle_offset):
        px = self.x + math.cos(self.yaw + angle_offset) * 1.0
        py = self.y + math.sin(self.yaw + angle_offset) * 1.0
        cell = (int(round(px / GRID_CELL_SIZE)), int(round(py / GRID_CELL_SIZE)))
        return cell not in self.visited_cells

    def _is_closed(self, angle_offset):
        px = self.x + math.cos(self.yaw + angle_offset) * GRID_CELL_SIZE
        py = self.y + math.sin(self.yaw + angle_offset) * GRID_CELL_SIZE
        cell = (int(round(px / GRID_CELL_SIZE)), int(round(py / GRID_CELL_SIZE)))
        return cell in self.closed_cells

    def analyze_corridor_depth(self, msg: LaserScan, angle_offset_rad: float) -> CorridorInfo:
        ranges = msg.ranges
        n      = len(ranges)
        inc    = msg.angle_increment

        if inc <= 0 or n == 0:
            return CorridorInfo(max_depth=LIDAR_MAX_RANGE, mean_depth=LIDAR_MAX_RANGE, is_dead_end=False, ray_count=0)

        mid = n // 2
        centre_idx = int(round(mid + (angle_offset_rad / inc))) % n
        
        CORRIDOR_SLICE_DEG_FIXED = 45 
        half_span = int(math.radians(CORRIDOR_SLICE_DEG_FIXED) / inc)

        valid_ranges = []
        for delta in range(-half_span, half_span + 1):
            idx = (centre_idx + delta) % n
            r   = ranges[idx]
            
            if math.isinf(r) or r == 0.0:
                valid_ranges.append(LIDAR_MAX_RANGE)
            elif math.isfinite(r) and LIDAR_MIN_RANGE < r <= LIDAR_MAX_RANGE:
                valid_ranges.append(r)

        if not valid_ranges:
            return CorridorInfo(max_depth=LIDAR_MAX_RANGE, mean_depth=LIDAR_MAX_RANGE, is_dead_end=False, ray_count=0)

        max_d  = max(valid_ranges)
        mean_d = sum(valid_ranges) / len(valid_ranges)
        
        is_dead_end = max_d < DEAD_END_THRESHOLD
        return CorridorInfo(max_depth=max_d, mean_depth=mean_d, is_dead_end=is_dead_end, ray_count=len(valid_ranges))

    def _virtual_map_dead_end(self, angle_offset_rad: float, corridor: CorridorInfo, direction_label: str):
        global_angle = self.yaw + angle_offset_rad
        cos_a = math.cos(global_angle)
        sin_a = math.sin(global_angle)

        dist = GRID_CELL_SIZE
        injected = 0
        while dist <= corridor.mean_depth:
            px   = self.x + cos_a * dist
            py   = self.y + sin_a * dist
            cell = (int(round(px / GRID_CELL_SIZE)), int(round(py / GRID_CELL_SIZE)))
            if cell not in self.closed_cells:
                self.closed_cells.add(cell)
                injected += 1
            dist += VIRTUAL_MAP_STEP

    def find_widest_gap(self, msg: LaserScan):
        ranges = msg.ranges
        n = len(ranges)
        inc = msg.angle_increment
        
        if inc <= 0 or n == 0: return 0.0, 0.0
        
        mid = n // 2
        window_size = int(math.radians(30) / inc)
        if window_size == 0: return 0.0, 0.0
        
        best_angle = 0.0
        max_mean_depth = -1.0
        
        for idx in range(n):
            valid_ranges = []
            for delta in range(-window_size//2, window_size//2 + 1):
                i = (idx + delta) % n
                r = ranges[i]
                if math.isinf(r) or r == 0.0:
                    valid_ranges.append(LIDAR_MAX_RANGE)
                elif math.isfinite(r) and LIDAR_MIN_RANGE < r <= LIDAR_MAX_RANGE:
                    valid_ranges.append(r)
            
            if valid_ranges:
                mean_d = sum(valid_ranges) / len(valid_ranges)
                if mean_d > max_mean_depth:
                    max_mean_depth = mean_d
                    angle = (idx - mid) * inc
                    while angle > math.pi: angle -= 2 * math.pi
                    while angle < -math.pi: angle += 2 * math.pi
                    best_angle = angle
                        
        return best_angle, max_mean_depth

    def scan_callback(self, msg: LaserScan):
        z  = self._parse_zones(msg)
        f  = z['front']; fl = z['front_left']; fr = z['front_right']
        l  = z['left'];  r  = z['right']

        # --- 0. IMMEDIATE COLLISION / DECISION THROTTLE ---
        # Scale the emergency brake distance by speed. At 3.0m/s a 10Hz node drives 0.3m per tick!
        brake_dist = max(0.40, LINEAR_SPEED * 0.25)
        wall_ahead = f < brake_dist
        time_since_last = time.time() - self.last_decision_time
        
        # We only re-evaluate the full decision tree if:
        # 1. Enough time has passed (reduces decision ping-ponging).
        # 2. OR we are about to hit a wall out of nowhere.
        if time_since_last < self.decision_cooldown and not wall_ahead:
            # Maintain our current decision, maybe with slight alignment correction
            if self.state == 'FORWARD':
                angular = (-CORRECTION_SPEED if fl < brake_dist else (CORRECTION_SPEED * 0.6 if fl > SIDE_OPEN_DIST else 0.0))
                self._cmd(LINEAR_SPEED, angular)
            else:
                self._cmd(*self.current_cmd) # Continue turning blindly for a fraction of a second
            return
            
        self.last_decision_time = time.time()

        # --- 1. CALCULATE PHYSICAL OPENINGS ---
        left_open  = l > SIDE_OPEN_DIST  and fl > FRONT_CLEAR_DIST
        right_open = r > SIDE_OPEN_DIST  and fr > FRONT_CLEAR_DIST
        front_open = f > FRONT_CLEAR_DIST

        # Filter out logically closed doors
        if left_open and self._is_closed(math.pi / 2): left_open = False
        if right_open and self._is_closed(-math.pi / 2): right_open = False
        if front_open and self._is_closed(0.0): front_open = False

        # --- 2. PHYSICAL DEAD END -> SPIN UNTIL OPEN ---
        if not front_open and not left_open and not right_open:
            self.is_retreating = True
            # Spin. Because it's pure reactive, it will keep entering this block/turning state
            # until a path rotates into the front, left, or right cones.
            self._cmd(0.0, -TURN_SPEED)
            self._change_state('TURNING_RIGHT', "Trapped. Spinning.")
            return

        # --- 3. CORRIDOR DEPTH ANALYSIS + VIRTUAL MAPPING ---
        ANGLE_LEFT  = math.pi / 2
        ANGLE_FRONT = 0.0
        ANGLE_RIGHT = -math.pi / 2

        unvis_left  = left_open  and self._is_unvisited(ANGLE_LEFT)
        unvis_front = front_open and self._is_unvisited(ANGLE_FRONT)
        unvis_right = right_open and self._is_unvisited(ANGLE_RIGHT)

        info_left = info_front = info_right = None
        dead_ends = []

        if unvis_left:
            info_left = self.analyze_corridor_depth(msg, ANGLE_LEFT)
            if info_left.is_dead_end: dead_ends.append((ANGLE_LEFT, info_left, 'LEFT'))
        if unvis_front:
            info_front = self.analyze_corridor_depth(msg, ANGLE_FRONT)
            if info_front.is_dead_end: dead_ends.append((ANGLE_FRONT, info_front, 'FRONT'))
        if unvis_right:
            info_right = self.analyze_corridor_depth(msg, ANGLE_RIGHT)
            if info_right.is_dead_end: dead_ends.append((ANGLE_RIGHT, info_right, 'RIGHT'))

        # PREVENT START ROOM TRAP (Dynamic Alignment Fallback)
        tot_unvis_open = sum([unvis_left, unvis_front, unvis_right])
        if tot_unvis_open > 0 and len(dead_ends) == tot_unvis_open:
            gap_angle, gap_depth = self.find_widest_gap(msg)
            # Spin towards gap
            dynamic_turn_dir = 1.0 if gap_angle > 0 else -1.0
            self._cmd(0.0, dynamic_turn_dir * TURN_SPEED)
            self._change_state('DYNAMIC_ALIGNMENT', "Trap avoided. Turning to gap.")
            self.last_decision_time = time.time() # Lock the debounce so it actually turns
            return
        
        # Virtual map confirmed dead ends
        for angle, info, label in dead_ends:
            self._virtual_map_dead_end(angle, info, label)
            if label == 'LEFT': left_open = False
            if label == 'FRONT': front_open = False
            if label == 'RIGHT': right_open = False

        # --- 4. RE-EVALUATE MEMORY AFTER VIRTUAL MAPPING ---
        unvisited_left  = left_open  and self._is_unvisited(ANGLE_LEFT)
        unvisited_front = front_open and self._is_unvisited(ANGLE_FRONT)
        unvisited_right = right_open and self._is_unvisited(ANGLE_RIGHT)

        # --- 5. PURE REACTIVE DECISION MATRIX WITH HYSTERESIS ---
        if unvisited_left or unvisited_front or unvisited_right:
            self.is_retreating = False # Found a new frontier

        # Priority 1: Keep running straight if we uncover the front
        if unvisited_front:
            angular = (-CORRECTION_SPEED if fl < brake_dist else (CORRECTION_SPEED * 0.6 if fl > SIDE_OPEN_DIST else 0.0))
            self._cmd(LINEAR_SPEED, angular)
            self._change_state('FORWARD', "Front open & unvisited.")
            return

        # Priority 2: Hysteresis (Don't bounce between left and right)
        if self.state == 'TURNING_LEFT' and unvisited_left:
            self._cmd(0.0, TURN_SPEED)
            return
        if self.state == 'TURNING_RIGHT' and unvisited_right:
            self._cmd(0.0, -TURN_SPEED)
            return

        # Priority 3: Pick a new direction
        if unvisited_right:
            self._cmd(0.0, -TURN_SPEED)
            self._change_state('TURNING_RIGHT', "Right open & unvisited.")
            return
        if unvisited_left:
            self._cmd(0.0, TURN_SPEED)
            self._change_state('TURNING_LEFT', "Left open & unvisited.")
            return

        # --- 6. SMART FALLBACK (DEAD END RETREAT) ---
        self.is_retreating = True 

        # Filter paths
        valid_front = front_open and (not info_front or not info_front.is_dead_end)
        valid_left = left_open and (not info_left or not info_left.is_dead_end)
        valid_right = right_open and (not info_right or not info_right.is_dead_end)

        # Priority 1: Retreat forwards
        if valid_front:
            self._cmd(LINEAR_SPEED, 0.0)
            self._change_state('FORWARD', "Fallback: Retreating forward.")
            return
            
        # Priority 2: Continuation Hysteresis
        if self.state == 'TURNING_LEFT' and valid_left:
            self._cmd(0.0, TURN_SPEED)
            return
        if self.state == 'TURNING_RIGHT' and valid_right:
            self._cmd(0.0, -TURN_SPEED)
            return

        # Priority 3: Turn and retreat
        if valid_right:
            self._cmd(0.0, -TURN_SPEED)
            self._change_state('TURNING_RIGHT', "Fallback: Retreating right.")
        elif valid_left:
            self._cmd(0.0, TURN_SPEED)
            self._change_state('TURNING_LEFT', "Fallback: Retreating left.")
        else:
            self._cmd(0.0, -TURN_SPEED)
            self._change_state('TURNING_RIGHT', "Dead-end. Forced spin.")

    def _save_path(self):
        with open(PATH_FILE, 'w') as f:
            f.write("# x(m)      y(m)      t(s)\n")
            for x, y, t in self.path:
                f.write(f"{x:+.4f}   {y:+.4f}   {t:.2f}\n")

    def shutdown(self):
        self._cmd(0.0, 0.0)
        self._save_path()
        self._log(f"Shutdown | visited_cells={len(self.visited_cells)} | path_points={len(self.path)}")
        self.log_fh.close()

def main(args=None):
    rclpy.init(args=args)
    node = MazeNavigator()
    try: rclpy.spin(node)
    except KeyboardInterrupt: pass
    finally:
        node.shutdown()
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()