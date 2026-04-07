import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
import cv2
import numpy as np

class SimplePathTracker(Node):
    def __init__(self):
        super().__init__('simple_path_tracker')
        
        # Create a blank white canvas (600x600 pixels)
        self.display_img = np.ones((600, 600, 3), dtype=np.uint8) * 255
        
        self.prev_pt = None
        
        # Subscribe to Odometry
        self.subscription = self.create_subscription(
            Odometry,
            '/r1_mini/odom',
            self.odom_callback,
            10
        )
        self.get_logger().info("Simple Tracker started. Drive the robot to start plotting!")

    def odom_callback(self, msg):
        # Grab raw X and Y
        x = msg.pose.pose.position.x
        y = msg.pose.pose.position.y

        # Simple scaling: Center the start at (300, 300) and make 1 meter = 15 pixels
        # We invert the Y axis because image pixels count down, but odometry counts up
        px = int(300 + (x * 15))
        py = int(300 - (y * 15))
        current_pt = (px, py)

        # Draw a blue line from the last point to the new point
        if self.prev_pt is not None:
            cv2.line(self.display_img, self.prev_pt, current_pt, (255, 0, 0), 3)

        self.prev_pt = current_pt

        # Show live view
        cv2.imshow('Simple Robot Trajectory', self.display_img)
        cv2.waitKey(1)

def main(args=None):
    rclpy.init(args=args)
    tracker = SimplePathTracker()
    
    rclpy.spin(tracker)
        
    tracker.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()