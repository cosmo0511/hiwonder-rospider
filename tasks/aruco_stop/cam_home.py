import sys, time, rclpy
from ros_robot_controller_msgs.msg import ServosPosition, ServoPosition
p = int(sys.argv[1]) if len(sys.argv) > 1 else 340
rclpy.init(); n = rclpy.create_node('cam_home')
pub = n.create_publisher(ServosPosition, '/ros_robot_controller/bus_servo/set_position', 1)
t = time.time()
while pub.get_subscription_count() == 0 and time.time() - t < 5: rclpy.spin_once(n, timeout_sec=0.05)
m = ServosPosition(); m.duration = 1.5
s = ServoPosition(); s.id = 21; s.position = p; m.position.append(s)
pub.publish(m); time.sleep(2.0)
print(f'[준비] 카메라(21번) {p} 로 이동'); rclpy.shutdown()
