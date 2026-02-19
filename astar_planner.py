#!/usr/bin/env python3

import rclpy
from rclpy.node import Node

from nav_msgs.msg import OccupancyGrid, Path
from geometry_msgs.msg import PoseStamped

import heapq
import math


class AStarPlanner(Node):
    """
    Grid-based A* planner
    - Subscribes to /map (OccupancyGrid)
    - Inflates obstacles
    - Converts world → grid
    - Runs A*
    - Publishes /astar_path
    """

    def __init__(self):
        super().__init__('astar_planner')

        self.map_sub = self.create_subscription(
            OccupancyGrid,
            '/map',
            self.map_callback,
            10
        )

        self.path_pub = self.create_publisher(
            Path,
            '/astar_path',
            10
        )

        self.map_received = False
        self.get_logger().info("A* planner node started")

    # ----------------------------------------------------
    # WORLD → GRID CONVERSION
    # ----------------------------------------------------
    def world_to_grid(self, wx, wy):
        gx = int((wx - self.origin.x) / self.resolution)
        gy = int((wy - self.origin.y) / self.resolution)
        return gx, gy

    # ----------------------------------------------------
    # MAP CALLBACK
    # ----------------------------------------------------
    def map_callback(self, msg):
        if self.map_received:
            return

        self.map_received = True
        self.get_logger().info("Map received")

        self.width = msg.info.width
        self.height = msg.info.height
        self.resolution = msg.info.resolution
        self.origin = msg.info.origin.position

        # Convert map to 2D grid (0 = free, 1 = occupied)
        self.grid = [[0 for _ in range(self.width)] for _ in range(self.height)]
        for y in range(self.height):
            for x in range(self.width):
                value = msg.data[y * self.width + x]
                self.grid[y][x] = 0 if value == 0 else 1

        # Inflate obstacles
        self.inflate_obstacles(robot_radius=0.15)

        # -----------------------------
        # START & GOAL (WORLD COORDS)
        # -----------------------------
        start_world = (-1.1, -0.8)
        goal_world  = ( 1.1,  1.1)

        self.start = self.world_to_grid(*start_world)
        self.goal  = self.world_to_grid(*goal_world)

        self.get_logger().info(f"Start grid: {self.start}")
        self.get_logger().info(f"Goal grid: {self.goal}")

        # Check validity
        sx, sy = self.start
        gx, gy = self.goal

        if not (0 <= sx < self.width and 0 <= sy < self.height):
            self.get_logger().error("Start outside map")
            return

        if not (0 <= gx < self.width and 0 <= gy < self.height):
            self.get_logger().error("Goal outside map")
            return

        if self.grid[sy][sx] == 1 or self.grid[gy][gx] == 1:
            self.get_logger().error("Start or Goal in obstacle")
            return

        path = self.run_astar()

        if path:
            self.publish_path(path)
            self.get_logger().info("A* path published")
        else:
            self.get_logger().error("No path found")

    # ----------------------------------------------------
    # OBSTACLE INFLATION
    # ----------------------------------------------------
    def inflate_obstacles(self, robot_radius):
        inflation_cells = int(robot_radius / self.resolution)
        inflated = [row[:] for row in self.grid]

        for y in range(self.height):
            for x in range(self.width):
                if self.grid[y][x] == 1:
                    for dy in range(-inflation_cells, inflation_cells + 1):
                        for dx in range(-inflation_cells, inflation_cells + 1):
                            ny, nx = y + dy, x + dx
                            if 0 <= ny < self.height and 0 <= nx < self.width:
                                inflated[ny][nx] = 1

        self.grid = inflated

    # ----------------------------------------------------
    # A* IMPLEMENTATION
    # ----------------------------------------------------
    def heuristic(self, a, b):
        return math.hypot(a[0] - b[0], a[1] - b[1])

    def run_astar(self):
        open_set = []
        heapq.heappush(open_set, (0, self.start))

        came_from = {}
        g_cost = {self.start: 0}

        moves = [
            (1, 0, 1), (-1, 0, 1), (0, 1, 1), (0, -1, 1),
            (1, 1, math.sqrt(2)), (-1, 1, math.sqrt(2)),
            (1, -1, math.sqrt(2)), (-1, -1, math.sqrt(2))
        ]

        while open_set:
            _, current = heapq.heappop(open_set)

            if current == self.goal:
                return self.reconstruct_path(came_from)

            for dx, dy, cost in moves:
                nx, ny = current[0] + dx, current[1] + dy

                if not (0 <= nx < self.width and 0 <= ny < self.height):
                    continue
                if self.grid[ny][nx] == 1:
                    continue

                neighbor = (nx, ny)
                new_g = g_cost[current] + cost

                if neighbor not in g_cost or new_g < g_cost[neighbor]:
                    g_cost[neighbor] = new_g
                    f = new_g + self.heuristic(neighbor, self.goal)
                    heapq.heappush(open_set, (f, neighbor))
                    came_from[neighbor] = current

        return None

    # ----------------------------------------------------
    # PATH RECONSTRUCTION
    # ----------------------------------------------------
    def reconstruct_path(self, came_from):
        path = []
        node = self.goal

        while node in came_from:
            path.append(node)
            node = came_from[node]

        path.append(self.start)
        path.reverse()
        return path

    # ----------------------------------------------------
    # PATH PUBLISHING
    # ----------------------------------------------------
    def publish_path(self, path):
        msg = Path()
        msg.header.frame_id = "map"

        for x, y in path:
            pose = PoseStamped()
            pose.header.frame_id = "map"
            pose.pose.position.x = x * self.resolution + self.origin.x
            pose.pose.position.y = y * self.resolution + self.origin.y
            msg.poses.append(pose)

        self.path_pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = AStarPlanner()
    rclpy.spin(node)
    rclpy.shutdown()


if __name__ == '__main__':
    main()

