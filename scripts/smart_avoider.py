import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from sensor_msgs.msg import LaserScan
import math

class BulletproofNavigator(Node):
    def __init__(self):
        super().__init__('smart_maze_navigator')
        
        self.publisher_ = self.create_publisher(Twist, 'cmd_vel', 10)
        self.subscription = self.create_subscription(
            LaserScan,
            '/r1_mini/lidar',
            self.scan_callback,
            10)
        
        self.safe_distance = 0.5  
        self.forward_speed = 0.2  
        self.turn_speed = 0.6     
        
        self.get_logger().info("Bulletproof Navigator Started.")

    def get_min_distance(self, msg, target_angle_deg, fov_deg):
        """
        Calculates the minimum distance in a specific direction using math.atan2 
        to perfectly handle LiDAR array wrap-around, regardless of min/max angles.
        """
        target_rad = math.radians(target_angle_deg)
        half_fov_rad = math.radians(fov_deg) / 2.0
        
        min_dist = msg.range_max
        
        for i, r in enumerate(msg.ranges):
            # 1. Calculate the exact angle of this specific laser ray
            angle = msg.angle_min + (i * msg.angle_increment)
            
            # 2. Normalize the difference between this ray and our target angle
            # This magic prevents bugs when passing the 360/0 degree mark
            diff = abs(math.atan2(math.sin(angle - target_rad), math.cos(angle - target_rad)))
            
            # 3. If this ray is inside our requested Field of View window
            if diff <= half_fov_rad:
                # If the ray is invalid or closer than the physical sensor limit,
                # we assume we are touching a wall. Return 0 to force a turn!
                if math.isnan(r) or r <= msg.range_min:
                    return 0.0  
                
                # Otherwise, track the closest object
                if not math.isinf(r) and r < min_dist:
                    min_dist = r
                    
        return min_dist

    def scan_callback(self, msg):
        # 0 degrees is Front, 90 is Left, -90 is Right. 
        # We use a 40-degree FOV for the front, and 60-degree FOVs for the sides.
        dist_front = self.get_min_distance(msg, 0.0, 40.0)
        dist_left  = self.get_min_distance(msg, 90.0, 60.0)
        dist_right = self.get_min_distance(msg, -90.0, 60.0)

        twist = Twist()

        if dist_front > self.safe_distance:
            # Clear path ahead
            twist.linear.x = self.forward_speed
            twist.angular.z = 0.0
            self.get_logger().info(f"Moving Forward. F: {dist_front:.2f}m")
        else:
            # Wall detected! Decide to turn left or right
            twist.linear.x = 0.0
            if dist_left > dist_right:
                twist.angular.z = self.turn_speed
                self.get_logger().warn(f"Blocked (F: {dist_front:.2f}m)! Turning LEFT. L: {dist_left:.2f}m > R: {dist_right:.2f}m")
            else:
                twist.angular.z = -self.turn_speed
                self.get_logger().warn(f"Blocked (F: {dist_front:.2f}m)! Turning RIGHT. R: {dist_right:.2f}m > L: {dist_left:.2f}m")
                
        self.publisher_.publish(twist)

def main(args=None):
    rclpy.init(args=args)
    node = BulletproofNavigator()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()