import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from sensor_msgs.msg import LaserScan
import math

class ObstacleAvoidance(Node):
    def __init__(self):
        super().__init__('obstacle_avoidance_node')
        
        # Publisher to send velocity commands to the bot
        self.publisher_ = self.create_publisher(Twist, 'cmd_vel', 10)
        
        # Subscriber to read LIDAR data
        self.subscription = self.create_subscription(
            LaserScan,
            '/r1_mini/lidar',
            self.scan_callback,
            10)
        
        # --- Configuration Parameters ---
        self.safe_distance = 1  # Stop and turn if obstacle is closer than this (in meters)
        self.forward_speed = 0.2  # Speed when moving forward (m/s)
        self.turn_speed = 0.5     # Speed when turning (rad/s)
        
        self.get_logger().info("Obstacle Avoidance Node has been started.")

    def scan_callback(self, msg):
        # 1. Find the center of the data array
        num_readings = len(msg.ranges)
        mid_index = num_readings // 2
        
        # 2. Define how many points to look at (30 degrees left and 30 degrees right of center)
        angle_range = math.radians(30)
        indices_to_check = int(angle_range / msg.angle_increment)
        
        # 3. Slice the MIDDLE of the array (The Front)
        # This grabs the window around the 180-degree mark
        front_ranges = msg.ranges[mid_index - indices_to_check : mid_index + indices_to_check]
        
        # 4. Clean the data
        valid_ranges = [r for r in front_ranges if not math.isnan(r) and not math.isinf(r) and r > msg.range_min]
        
        # 5. Determine distance
        if valid_ranges:
            min_distance = min(valid_ranges)
        else:
            min_distance = msg.range_max # No obstacle seen within max range
            
        self.get_logger().info(f"Distance to obstacle: {min_distance:.2f} m")

        # 6. Command the robot
        twist = Twist()
        if min_distance < self.safe_distance:
            self.get_logger().warn("OBSTACLE TOO CLOSE! Turning...")
            twist.linear.x = 0.0
            twist.angular.z = self.turn_speed
        else:
            twist.linear.x = self.forward_speed
            twist.angular.z = 0.0
            
        self.publisher_.publish(twist)

def main(args=None):
    rclpy.init(args=args)
    node = ObstacleAvoidance()
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
