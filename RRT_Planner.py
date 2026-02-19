import rclpy
from rclpy.node import Node
import random
import math

from nav_msgs.msg import OccupancyGrid, Path
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped


class RRTNode:
    def __init__(self, x, y, parent=None):
        self.x = x
        self.y = y
        self.parent = parent
        
        
class RRTPlanner(Node):

    def __init__(self):
        super().__init__('rrt_planner')

        # Writing Subscribers
        self.create_subscription(OccupancyGrid, '/costmap/costmap', self.map_callback, 10)
        self.create_subscription(PoseWithCovarianceStamped,
                                 '/initialpose', self.start_callback, 10)
        self.create_subscription(PoseStamped,
                                 '/goal_pose', self.goal_callback, 10)

        # Writing Publisher
        self.path_pub = self.create_publisher(Path, '/rrt_path', 10)

        self.map = None
        self.start = None
        self.goal = None

        self.step_size = 0.3       # meters
        self.goal_tolerance = 0.5  # meters
        self.max_iterations = 5000
        self.goal_bias = 0.1

        self.get_logger().info("RRT Planner node started")

    # Callback functions

    def map_callback(self, msg):
        self.map = msg
        self.width = msg.info.width
        self.height = msg.info.height
        self.resolution = msg.info.resolution
        self.origin_x = msg.info.origin.position.x
        self.origin_y = msg.info.origin.position.y
        self.map_data = msg.data

    def start_callback(self, msg):
        self.start = (msg.pose.pose.position.x,
                      msg.pose.pose.position.y)
        self.try_plan()

    def goal_callback(self, msg):
        self.goal = (msg.pose.position.x,
                     msg.pose.position.y)
        self.try_plan()

    # Planning functions

    def try_plan(self):
        if self.map is None or self.start is None or self.goal is None:
            return

        self.get_logger().info("Planning RRT path...")
        path = self.rrt_plan()
        if path:
            self.publish_path(path)

    def rrt_plan(self):
        start_node = RRTNode(self.start[0], self.start[1])
        goal_node = RRTNode(self.goal[0], self.goal[1])

        tree = [start_node]

        for _ in range(self.max_iterations):

            # Sample a random point
            if random.random() < self.goal_bias:
                x_rand, y_rand = self.goal
            else:
                x_rand, y_rand = self.sample_free()

            nearest = self.nearest(tree, x_rand, y_rand)
            new_x, new_y = self.steer(nearest, x_rand, y_rand)

            if self.collision_free(nearest, new_x, new_y):
                new_node = RRTNode(new_x, new_y, nearest)
                tree.append(new_node)

                if self.distance(new_x, new_y,
                                 goal_node.x, goal_node.y) < self.goal_tolerance:
                    goal_node.parent = new_node
                    return self.extract_path(goal_node)

        self.get_logger().warn("RRT failed to find path")
        return None

    def sample_free(self):
        x = random.uniform(self.origin_x,
                           self.origin_x + self.width * self.resolution)
        y = random.uniform(self.origin_y,
                           self.origin_y + self.height * self.resolution)
        return x, y

    def nearest(self, tree, x, y):
        return min(tree,
                   key=lambda n: (n.x - x) ** 2 + (n.y - y) ** 2)

    def steer(self, from_node, x, y):
        theta = math.atan2(y - from_node.y, x - from_node.x)
        new_x = from_node.x + self.step_size * math.cos(theta)
        new_y = from_node.y + self.step_size * math.sin(theta)
        return new_x, new_y
    
    def distance(self, x1, y1, x2, y2):
        return math.sqrt(((x1 - x2) ** 2) + ((y1 - y2) ** 2))

    def world_to_map(self, x, y):
        mx = int((x - self.origin_x) / self.resolution)
        my = int((y - self.origin_y) / self.resolution)
        return mx, my

    def is_occupied(self, mx, my):
        if mx < 0 or my < 0 or mx >= self.width or my >= self.height:
            return True
        
        raw_value = self.map_data[my * self.width + mx]
        # In ROS, -1 is unknown space
        if raw_value == -1:
            return True    
        return raw_value > 50

    def collision_free(self, from_node, x, y):
        dist = self.distance(from_node.x, from_node.y, x, y)
        steps = int(dist / self.resolution)

        for i in range(steps + 1):
            t = i / max(steps, 1)
            xi = from_node.x + t * (x - from_node.x)
            yi = from_node.y + t * (y - from_node.y)
            mx, my = self.world_to_map(xi, yi)
            if self.is_occupied(mx, my):
                return False
        return True

    def extract_path(self, goal_node):
        path = []
        node = goal_node
        while node:
            path.append((node.x, node.y))
            node = node.parent
        path.reverse()
        return path

    def publish_path(self, path):
        msg = Path()
        msg.header.frame_id = 'map'

        for x, y in path:
            pose = PoseStamped()
            pose.header.frame_id = 'map'
            pose.pose.position.x = x
            pose.pose.position.y = y
            pose.pose.orientation.w = 1.0
            msg.poses.append(pose)

        self.path_pub.publish(msg)
        self.get_logger().info("RRT path published")


def main(args=None):
    rclpy.init(args=args)
    node = RRTPlanner()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()

