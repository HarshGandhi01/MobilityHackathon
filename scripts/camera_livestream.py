#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from rclpy.qos import qos_profile_sensor_data
from cv_bridge import CvBridge
import cv2
from flask import Flask, Response
import threading
import time

# Initialize Flask app and CvBridge globally
app = Flask(__name__)
bridge = CvBridge()
current_frame = None

class ImageSubscriber(Node):
    def __init__(self):
        super().__init__('r1_mini_livestream_node')
        # Use sensor_data QoS profile. This is crucial for ROS 2 camera streams!
        self.subscription = self.create_subscription(
            Image,
            '/r1_mini/camera/image_raw',
            self.image_callback,
            qos_profile_sensor_data
        )
        self.get_logger().info('Web server starting on port 5000...')
        self.get_logger().info('Subscribed to /r1_mini/camera/image_raw')

    def image_callback(self, msg):
        global current_frame
        try:
            # Convert ROS 2 Image message to OpenCV BGR image
            cv_image = bridge.imgmsg_to_cv2(msg, "bgr8")
            
            # Encode as JPEG
            ret, jpeg = cv2.imencode('.jpg', cv_image)
            if ret:
                current_frame = jpeg.tobytes()
        except Exception as e:
            self.get_logger().error(f"Error processing image: {e}")


# --- Flask Streaming Functions ---

def generate_frames():
    """Continuously yield JPEG frames for the web stream."""
    global current_frame
    while True:
        if current_frame is not None:
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + current_frame + b'\r\n\r\n')
        else:
            time.sleep(0.05) 

@app.route('/')
def index():
    return '''
        <html>
            <head><title>R1 Mini Camera Stream</title></head>
            <body style="background-color: black; color: white; text-align: center; font-family: sans-serif;">
                <h1>/r1_mini/camera/image_raw Stream</h1>
                <img src="/video_feed" style="max-width: 100%; border: 2px solid white;">
            </body>
        </html>
    '''

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

def run_flask():
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)


# --- Main ROS 2 Execution ---

def main(args=None):
    rclpy.init(args=args)
    image_subscriber = ImageSubscriber()

    # Start Flask in a separate daemon thread
    flask_thread = threading.Thread(target=run_flask)
    flask_thread.daemon = True 
    flask_thread.start()

    try:
        # Spin the ROS 2 node to keep receiving callbacks
        rclpy.spin(image_subscriber)
    except KeyboardInterrupt:
        pass
    finally:
        # Clean up
        image_subscriber.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()