#!/usr/bin/env python3
import rospy
from std_msgs.msg import String
import sys
import tty
import termios

def get_key():
    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)

    try:
        tty.setraw(fd)
        key = sys.stdin.read(1)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)

    return key

def keyboard_publisher():
    pub = rospy.Publisher('/keyboard_input', String, queue_size=10)
    rospy.init_node('keyboard_publisher', anonymous=True)
    rate = rospy.Rate(10)

    print("Press keys to publish. Press 'q' to quit.")
    while not rospy.is_shutdown():
        key = get_key()
        pub.publish(key)
        print(f"Published: {key}")
        if key == 'q':
            break
        rate.sleep()

if __name__ == '__main__':
    try:
        keyboard_publisher()
    except rospy.ROSInterruptException:
        pass
