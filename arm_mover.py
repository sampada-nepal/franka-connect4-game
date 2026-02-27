#!/usr/bin/env python3
"""
Simple Robot Arm Mover
Just moves arm to drop positions based on human input
No piece manipulation
"""
import rclpy
from rclpy.node import Node
from std_msgs.msg import Int32, Float64MultiArray
from sensor_msgs.msg import JointState
import json
import os

class ArmMover(Node):
    def __init__(self):
        super().__init__('arm_mover')

        # Subscriptions
        self.human_sub = self.create_subscription(Int32, '/connect4/human_move', self.human_callback, 10)
        self.robot_sub = self.create_subscription(Int32, '/connect4/next_move', self.robot_callback, 10)
        self.joint_sub = self.create_subscription(JointState, '/joint_states', self.joint_callback, 10)

        # Publisher
        self.joint_pub = self.create_publisher(Float64MultiArray, '/arm_controller/commands', 10)

        # Load positions
        self.positions = self.load_positions()

        # State
        self.state = 'HOME'
        self.target_column = None
        self.state_time = None

        self.target = self.positions['home']
        self.current = None

        # Timer
        self.create_timer(0.01, self.publish_cmd)
        self.create_timer(0.2, self.update_state)
        self.create_timer(2.0, self.print_status)

        self.get_logger().info("="*60)
        self.get_logger().info("🤖 Simple Arm Mover")
        self.get_logger().info("Moves to drop positions only")
        self.get_logger().info("="*60)

    def load_positions(self):
        path = os.path.expanduser('~/sampada_ws/robot_positions.json')
        with open(path, 'r') as f:
            positions = json.load(f)
        self.get_logger().info(f"Loaded positions: {list(positions.keys())}")
        return positions

    def publish_cmd(self):
        msg = Float64MultiArray()
        msg.data = self.target
        self.joint_pub.publish(msg)

    def joint_callback(self, msg):
        j1, j3, j2, j4, j5, j6, j7 = list(msg.position[:7])
        self.current = [j1, j2, j3, j4, j5, j6, j7]

    def print_status(self):
        self.get_logger().info(f"State: {self.state}")

    def elapsed(self):
        if self.state_time is None:
            return 0.0
        return (self.get_clock().now() - self.state_time).nanoseconds / 1e9

    def go_to(self, new_state):
        self.get_logger().info(f"→ {new_state}")
        self.state = new_state
        self.state_time = self.get_clock().now()

    def update_state(self):
        t = self.elapsed()

        if self.state == 'HOME':
            self.target = self.positions['home']

        elif self.state == 'MOVING_TO_DROP':
            # Move to drop position
            if self.target_column is not None:
                key = f'drop_{self.target_column}'
                if key in self.positions:
                    self.target = self.positions[key]
                else:
                    self.get_logger().warn(f"Position {key} not found!")
                    self.target = self.positions['drop_3']

            # Stay there for 3 seconds
            if t >= 3.0:
                self.go_to('RETURNING_HOME')

        elif self.state == 'RETURNING_HOME':
            self.target = self.positions['home']

            if t >= 5.0:
                self.get_logger().info("✅ Back at home")
                self.target_column = None
                self.go_to('HOME')

    def human_callback(self, msg):
        if msg.data < 0 or msg.data > 6:
            return
        if self.state != 'HOME':
            self.get_logger().warn("Busy, ignoring")
            return

        self.get_logger().info(f"🔴 Human plays column {msg.data}")
        self.target_column = msg.data
        self.go_to('MOVING_TO_DROP')

    def robot_callback(self, msg):
        if msg.data < 0 or msg.data > 6:
            return
        if self.state != 'HOME':
            self.get_logger().warn("Busy, ignoring")
            return

        self.get_logger().info(f"🟡 Robot plays column {msg.data}")
        self.target_column = msg.data
        self.go_to('MOVING_TO_DROP')


def main(args=None):
    rclpy.init(args=args)
    node = ArmMover()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()