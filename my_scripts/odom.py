import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry

class OdomSubscriber(Node):
    def __init__(self):
        super().__init__('odom_print_node')
        # Create a subscription to the /r1_mini/odom topic
        self.subscription = self.create_subscription(
            Odometry,
            '/r1_mini/odom',
            self.listener_callback,
            10) # QoS profile depth
        self.get_logger().info('Subscribed to /r1_mini/odom...')

    def listener_callback(self, msg):
        """Callback function that triggers every time a message is received."""
        print("-" * 30)
        # Print Header
        print(f"header:")
        print(f"  stamp:")
        print(f"    sec: {msg.header.stamp.sec}")
        print(f"    nanosec: {msg.header.stamp.nanosec}")
        print(f"  frame_id: {msg.header.frame_id}")
        
        # Print Child Frame ID
        print(f"child_frame_id: {msg.child_frame_id}")
        
        # Print Pose
        p = msg.pose.pose.position
        o = msg.pose.pose.orientation
        print(f"pose:")
        print(f"  pose:")
        print(f"    position:    x: {p.x:.1f}, y: {p.y:.1f}, z: {p.z:.1f}")
        print(f"    orientation: x: {o.x:.1f}, y: {o.y:.1f}, z: {o.z:.1f}, w: {o.w:.1f}")

def main(args=None):
    rclpy.init(args=args)
    node = OdomSubscriber()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()