#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from std_msgs.msg import Int32
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2
import numpy as np
from connect4_game import Connect4Game
import subprocess
import os

class Connect4Simple(Node):
    def __init__(self):
        super().__init__('connect4_simple')

        self.bridge = CvBridge()
        self.game = Connect4Game(rows=6, cols=7)
        self.robot_player = 2
        self.human_player = 1

        self.image_sub = self.create_subscription(Image, '/camera/image_raw', self.image_callback, 10)

        # ADD: Publishers for arm movement
        self.human_move_pub = self.create_publisher(Int32, '/connect4/human_move', 10)
        self.robot_move_pub = self.create_publisher(Int32, '/connect4/next_move', 10)

        self.board_x = 0.7
        self.board_z = 0.45
        self.col_y = {
            0: 0.18, 1: 0.12, 2: 0.06, 3: 0.00,
            4: -0.06, 5: -0.12, 6: -0.18
        }

        self.yellow_sdf = os.path.expanduser('~/sampada_ws/src/franka_control_scripts/yellow_piece.sdf')
        self.red_sdf = os.path.expanduser('~/sampada_ws/src/franka_control_scripts/red_piece.sdf')
        self.piece_count = 0

        self.latest_image = None
        self.game_started = False
        self.next_turn_timer = None

        self.detection_enabled = True
        self.min_radius = 15
        self.max_radius = 50

        self.create_timer(2.0, self.start_game_once)

    def start_game_once(self):
        if not self.game_started:
            self.game_started = True
            self.prompt_human_move()

    def print_board(self):
        print("\n  1 2 3 4 5 6 7")
        for row in self.game.board:
            print(" ", end="")
            for cell in row:
                if cell == 0:
                    print(".", end=" ")
                elif cell == 1:
                    print("R", end=" ")
                else:
                    print("Y", end=" ")
            print()
        print()

    def get_human_column(self) -> int:
        while True:
            try:
                s = input("🔴 Your turn! Enter column (1-7): ").strip()
                col = int(s)
                if not (1 <= col <= 7):
                    print("Invalid. Enter 1-7.")
                    continue
                return col - 1
            except ValueError:
                print("Invalid input.")
            except KeyboardInterrupt:
                rclpy.shutdown()
                return -1

    def prompt_human_move(self):
        human_col = self.get_human_column()
        if human_col == -1:
            return

        # Don't publish for arm - robot only moves on its turn
        print(f"Human plays column {human_col}")

        self.spawn_piece(human_col, 'red')
        self.game.drop_piece(human_col, self.human_player)
        self.print_board()

        if self.game.check_win(self.human_player):
            print("Human wins!")
            return
        if np.all(self.game.board != 0):
            print("Draw!")
            return

        # ADD: 2 second pause before robot move
        print("⏳ Robot thinking...")
        import time
        time.sleep(2.0)

        self.robot_move()

    def robot_move(self):
        best_col = self.game.get_best_move(self.robot_player, depth=4)
        if best_col is None:
            return

        # Publish robot move for arm - ARM MOVES ON ROBOT TURN ONLY
        msg = Int32()
        msg.data = int(best_col)
        self.robot_move_pub.publish(msg)
        print(f"🤖 Robot plays column {best_col} - ARM MOVING")

        self.spawn_piece(best_col, 'yellow')
        self.game.drop_piece(best_col, self.robot_player)
        self.print_board()

        if self.game.check_win(self.robot_player):
            print("Robot wins!")
            return
        if np.all(self.game.board != 0):
            print("Draw!")
            return

        self.prompt_human_move()

    def spawn_piece(self, column, color):
        self.piece_count += 1
        name = f'{color}_piece_{self.piece_count}'

        y = self.col_y[column]
        x = self.board_x
        z = self.board_z

        sdf = self.red_sdf if color == 'red' else self.yellow_sdf

        subprocess.run([
            'ign', 'service', '-s', '/world/empty/create',
            '--reqtype', 'ignition.msgs.EntityFactory',
            '--reptype', 'ignition.msgs.Boolean',
            '--timeout', '3000',
            '--req', f'sdf_filename: "{sdf}" name: "{name}" pose: {{position: {{x: {x} y: {y} z: {z}}}}}'
        ], capture_output=True, timeout=4.0, check=False)

    def detect_circles(self, image):
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

        red_mask1 = cv2.inRange(hsv, np.array([0, 100, 100]), np.array([10, 255, 255]))
        red_mask2 = cv2.inRange(hsv, np.array([170, 100, 100]), np.array([180, 255, 255]))
        red_mask = cv2.bitwise_or(red_mask1, red_mask2)

        yellow_mask = cv2.inRange(hsv, np.array([20, 100, 100]), np.array([30, 255, 255]))

        kernel = np.ones((5, 5), np.uint8)
        red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_CLOSE, kernel)
        red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_OPEN, kernel)
        yellow_mask = cv2.morphologyEx(yellow_mask, cv2.MORPH_CLOSE, kernel)
        yellow_mask = cv2.morphologyEx(yellow_mask, cv2.MORPH_OPEN, kernel)

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        gray = cv2.medianBlur(gray, 5)

        circles = cv2.HoughCircles(
            gray,
            cv2.HOUGH_GRADIENT,
            dp=1,
            minDist=30,
            param1=50,
            param2=30,
            minRadius=self.min_radius,
            maxRadius=self.max_radius
        )

        detected_pieces = {'red': [], 'yellow': []}

        if circles is not None:
            circles = np.uint16(np.around(circles))

            for circle in circles[0, :]:
                x, y, r = circle

                if red_mask[y, x] > 0:
                    detected_pieces['red'].append((x, y, r))
                elif yellow_mask[y, x] > 0:
                    detected_pieces['yellow'].append((x, y, r))

        return detected_pieces

    def draw_detected_pieces(self, image, detected_pieces):
        output = image.copy()

        for (x, y, r) in detected_pieces['red']:
            cv2.circle(output, (x, y), r, (0, 0, 255), 3)
            cv2.circle(output, (x, y), 2, (0, 0, 255), 3)
            cv2.putText(output, 'R', (x - 10, y + 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        for (x, y, r) in detected_pieces['yellow']:
            cv2.circle(output, (x, y), r, (0, 255, 255), 3)
            cv2.circle(output, (x, y), 2, (0, 255, 255), 3)
            cv2.putText(output, 'Y', (x - 10, y + 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        red_count = len(detected_pieces['red'])
        yellow_count = len(detected_pieces['yellow'])
        cv2.putText(output, f"Red: {red_count} | Yellow: {yellow_count}",
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(output, "Press 'd' to toggle detection | 'q' to quit",
                   (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        return output

    def image_callback(self, msg: Image):
        cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        self.latest_image = cv_image

        if self.detection_enabled:
            detected_pieces = self.detect_circles(cv_image)
            display_image = self.draw_detected_pieces(cv_image, detected_pieces)
        else:
            display_image = cv_image.copy()
            cv2.putText(display_image, "Detection OFF - Press 'd' to enable",
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        cv2.imshow("Connect 4 - Live View", display_image)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            rclpy.shutdown()
        elif key == ord('d'):
            self.detection_enabled = not self.detection_enabled


def main(args=None):
    rclpy.init(args=args)
    node = Connect4Simple()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()