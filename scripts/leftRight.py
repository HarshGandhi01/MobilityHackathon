#!/usr/bin/env python3
"""
maze_navigator.py – Memory-Augmented Hybrid Navigator (Verbose Logging)
Robot: r1_mini  |  ROS 2

Logs detailed decision-making to maze_navigator.log.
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

FRONT_CLEAR_DIST  = 0.80   # m
SIDE_OPEN_DIST    = 0.90   # m

LINEAR_SPEED      = 1.00   # m/s
TURN_SPEED        = 4.00   # rad/s
CORRECTION_SPEED  = 0.25   # rad/s

FRONT_DEG         = 30
SIDE_DEG          = 60
FAR_DEG           = 120

UTURN_DURATION    = (math.pi / TURN_SPEED) * 1.10   # s
GRID_CELL_SIZE    = 0.60   # m
# ─────────────────────────────────────────────────────────────────────────────

class MazeNavigator(Node):
    def __init__(self):
        super().__init__('maze_navigator')

        self.pub = self.create_publisher(Twist, CMD_TOPIC, 10)
        self.sub_lidar = self.create_subscription(LaserScan, LIDAR_TOPIC, self.scan_callback, 10)
        self.sub_odom = self.create_subscription(Odometry, ODOM_TOPIC, self.odom_callback, 10)

        self.x = 0.0
        self.y = 0.0
        self.yaw = 0.0
        
        self.visited_cells = set()

        self.state       = 'STARTING'
        self._prev_state = None
        
        # --- VARIABLES FOR COMMITTED STATES ---
        self.intersection_turn_start = None
        self.TURN_DURATION = (math.pi / 2) / TURN_SPEED  # Time to rotate exactly 90 degrees
        
        self.forward_commit_start = None
        self.FORWARD_COMMIT_DURATION = 1.8 # Drive straight for 1.8s to clear the intersection
        # -----------------------------------------
        
        self.uturn_start = None
        self.uturn_dir   = 1.0

        self.path   = []
        self.start_time = time.time()
        self.last_x, self.last_y = None, None

        # Overwrite log file on startup
        self.log_fh = open(LOG_FILE, 'w', buffering=1)
        self._log("==================================================")
        self._log("Hybrid MazeNavigator started: Verbose Memory Logic")
        self._log("==================================================")

    def _log(self, msg, level='INFO'):
        stamp = time.strftime('%H:%M:%S')
        line  = f"[{stamp}] [{level:4s}] {msg}"
        self.get_logger().info(msg) if level != 'WARN' else self.get_logger().warn(msg)
        self.log_fh.write(line + '\n')

    def _change_state(self, new_state, reason):
        """Changes state and logs the transition exactly once to prevent spam."""
        if new_state != self.state:
            self._log(f"STATE CHANGE: {self.state} -> {new_state} | Reason: {reason}")
            self.state = new_state

    def odom_callback(self, msg: Odometry):
        self.x = msg.pose.pose.position.x
        self.y = msg.pose.pose.position.y

        q = msg.pose.pose.orientation
        siny = 2.0 * (q.w * q.z + q.x * q.y)
        cosy = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        self.yaw = math.atan2(siny, cosy)

        # Track memory and log when entering a totally new area
        current_cell = (int(round(self.x / GRID_CELL_SIZE)), int(round(self.y / GRID_CELL_SIZE)))
        if current_cell not in self.visited_cells:
            self._log(f"MEMORY: Mapped new grid cell at {current_cell}")
            self.visited_cells.add(current_cell)

        # Record path
        t = time.time() - self.start_time
        if self.last_x is None or math.hypot(self.x - self.last_x, self.y - self.last_y) >= 0.10:
            self.path.append((self.x, self.y, t))
            self.last_x, self.last_y = self.x, self.y

    def _save_path(self):
        with open(PATH_FILE, 'w') as f:
            f.write("# x(m)      y(m)      t(s)\n")
            for x, y, t in self.path:
                f.write(f"{x:+.4f}   {y:+.4f}   {t:.2f}\n")

    def _cmd(self, linear, angular):
        t = Twist()
        t.linear.x, t.angular.z = float(linear), float(angular)
        self.pub.publish(t)

    def _zone_min(self, ranges, mid, inc, start_deg, end_deg, mirror=False):
        sign = -1 if mirror else 1
        i0, i1 = mid + sign * int(math.radians(start_deg)/inc), mid + sign * int(math.radians(end_deg)/inc)
        if i0 > i1: i0, i1 = i1, i0
        vals = [r for r in ranges[max(0, i0):min(len(ranges)-1, i1)+1] if math.isfinite(r) and r > 0.01]
        return min(vals) if vals else float('inf')

    def _parse_zones(self, msg: LaserScan):
        r, mid, inc = msg.ranges, len(msg.ranges)//2, msg.angle_increment
        return {
            'front': self._zone_min(r, mid, inc, 0, FRONT_DEG),
            'front_left': self._zone_min(r, mid, inc, FRONT_DEG, SIDE_DEG),
            'front_right': self._zone_min(r, mid, inc, FRONT_DEG, SIDE_DEG, True),
            'left': self._zone_min(r, mid, inc, SIDE_DEG, FAR_DEG),
            'right': self._zone_min(r, mid, inc, SIDE_DEG, FAR_DEG, True),
        }

    def _is_unvisited(self, angle_offset):
        dist = 1.0
        px = self.x + math.cos(self.yaw + angle_offset) * dist
        py = self.y + math.sin(self.yaw + angle_offset) * dist
        cell = (int(round(px / GRID_CELL_SIZE)), int(round(py / GRID_CELL_SIZE)))
        return cell not in self.visited_cells

    def scan_callback(self, msg: LaserScan):
        # Always parse sensors first so safeguards can use them
        z = self._parse_zones(msg)
        f, fl, fr = z['front'], z['front_left'], z['front_right']
        l, r = z['left'], z['right']

        # --- 1. HANDLE COMMITTED INTERSECTION TURNS ---
        if self.state in ['TURN_LEFT_COMMITTED', 'TURN_RIGHT_COMMITTED']:
            if time.time() - self.intersection_turn_start < self.TURN_DURATION:
                turn_dir = 1.0 if self.state == 'TURN_LEFT_COMMITTED' else -1.0
                self._cmd(0.0, turn_dir * TURN_SPEED)
                return
            # Turn is done, now lock into forward drive to clear the intersection
            self.forward_commit_start = time.time()
            self._change_state('FORWARD_COMMITTED', f"{self.state} completed. Locking forward drive.")

        # --- 2. HANDLE COMMITTED FORWARD DRIVE ---
        if self.state == 'FORWARD_COMMITTED':
            if time.time() - self.forward_commit_start < self.FORWARD_COMMIT_DURATION:
                # Emergency break if a wall is straight ahead
                if f > 0.4:
                    self._cmd(LINEAR_SPEED, 0.0)
                    return
                else:
                    self._change_state('FORWARD', "Wall ahead! Breaking forward commit early.")
            else:
                self._change_state('FORWARD', "Forward commit completed. Out of intersection.")

        # --- 3. HANDLE COMMITTED U-TURNS ---
        if self.state == 'UTURN':
            if time.time() - self.uturn_start < UTURN_DURATION:
                self._cmd(0.0, self.uturn_dir * TURN_SPEED)
                return
            # After a U-Turn, also commit to driving forward out of the dead end
            self.forward_commit_start = time.time()
            self._change_state('FORWARD_COMMITTED', "U-Turn completed. Locking forward drive.")

        # --- 4. CALCULATE OPENINGS ---
        left_open = l > SIDE_OPEN_DIST and fl > FRONT_CLEAR_DIST
        right_open = r > SIDE_OPEN_DIST and fr > FRONT_CLEAR_DIST
        front_open = f > FRONT_CLEAR_DIST

        # --- 5. DEAD END -> UTURN ---
        if not front_open and not left_open and not right_open:
            self.uturn_dir = 1.0 if l >= r else -1.0
            self.uturn_start = time.time()
            self._cmd(0.0, self.uturn_dir * TURN_SPEED)
            self._change_state('UTURN', f"Dead end detected. F={f:.2f}, L={l:.2f}, R={r:.2f}")
            return

        # --- 6. GRID MEMORY PROJECTIONS ---
        unvisited_left = left_open and self._is_unvisited(math.pi / 2)
        unvisited_front = front_open and self._is_unvisited(0.0)
        unvisited_right = right_open and self._is_unvisited(-math.pi / 2)

        open_paths_count = sum([left_open, right_open, front_open])
        if open_paths_count > 1 and self.state == 'FORWARD':
             self._log(f"INTERSECTION: L_open={left_open}(unvis={unvisited_left}), F_open={front_open}(unvis={unvisited_front}), R_open={right_open}(unvis={unvisited_right})")

        # --- 7. DECISION MATRIX (Locking the State) ---
        if unvisited_left:
            self.intersection_turn_start = time.time()
            self._cmd(0.0, TURN_SPEED) 
            self._change_state('TURN_LEFT_COMMITTED', "Left path is open and UNVISITED. Locking turn.")
            return
            
        if unvisited_front:
            angular = -CORRECTION_SPEED if fl < 0.45 else (CORRECTION_SPEED * 0.6 if fl > SIDE_OPEN_DIST else 0.0)
            self._cmd(LINEAR_SPEED, angular)
            self._change_state('FORWARD', "Front path is open and UNVISITED.")
            return
            
        if unvisited_right:
            self.intersection_turn_start = time.time()
            self._cmd(0.0, -TURN_SPEED) 
            self._change_state('TURN_RIGHT_COMMITTED', "Right path is open and UNVISITED. Locking turn.")
            return

        # --- 8. FALLBACK (All known paths visited) ---
        if left_open:
            self.intersection_turn_start = time.time()
            self._cmd(0.0, TURN_SPEED)
            self._change_state('TURN_LEFT_COMMITTED', "Fallback: All known paths visited. Reverting to Left-Wall Follow. Locking turn.")
        elif front_open:
            self._cmd(LINEAR_SPEED, 0.0)
            self._change_state('FORWARD', "Fallback: All known paths visited. Reverting to Forward.")
        elif right_open:
            self.intersection_turn_start = time.time()
            self._cmd(0.0, -TURN_SPEED)
            self._change_state('TURN_RIGHT_COMMITTED', "Fallback: All known paths visited. Reverting to Right-Wall Follow. Locking turn.")

    def shutdown(self):
        self._cmd(0.0, 0.0)
        self._save_path()
        self._log("Shutting down MazeNavigator. Logs closed.")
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