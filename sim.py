import math
import heapq
import random
import pygame


WIDTH, HEIGHT = 1200, 760
ARENA_W, ARENA_H = 900, 760
PANEL_X = ARENA_W

FPS = 60
CELL = 25

ROBOT_RADIUS = 16
WHEEL_BASE = 42
MAX_SPEED = 150
MAX_TURN = 3.0

LIDAR_RAYS = 96
LIDAR_FOV = math.radians(270)
LIDAR_RANGE = 210
LIDAR_STEP = 4

BG = (18, 20, 24)
ARENA_BG = (27, 31, 38)
PANEL_BG = (14, 16, 20)
GRID = (43, 48, 57)
TEXT = (220, 224, 230)
MUTED = (135, 145, 160)
ROBOT = (80, 170, 255)
ROBOT_DARK = (35, 90, 150)
LIDAR = (80, 255, 160)
PATH = (255, 205, 90)
OBSTACLE = (95, 105, 125)
TARGET = (255, 105, 105)
TARGET_DONE = (90, 210, 135)
WHITE = (245, 245, 245)
RED = (255, 80, 80)


def clamp(value, low, high):
    return max(low, min(high, value))


def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def angle_wrap(a):
    while a > math.pi:
        a -= 2 * math.pi
    while a < -math.pi:
        a += 2 * math.pi
    return a


def circle_rect_collision(cx, cy, radius, rect):
    closest_x = clamp(cx, rect.left, rect.right)
    closest_y = clamp(cy, rect.top, rect.bottom)
    return math.hypot(cx - closest_x, cy - closest_y) < radius


class Robot:
    def __init__(self, x, y, theta=0.0):
        self.start = (x, y, theta)
        self.x = x
        self.y = y
        self.theta = theta
        self.v = 0.0
        self.w = 0.0
        self.battery = 100.0
        self.crashed = False

    def reset(self):
        self.x, self.y, self.theta = self.start
        self.v = 0.0
        self.w = 0.0
        self.battery = 100.0
        self.crashed = False

    def wheel_speeds(self):
        left = self.v - self.w * WHEEL_BASE / 2
        right = self.v + self.w * WHEEL_BASE / 2
        return left, right

    def collides(self, obstacles):
        if self.x - ROBOT_RADIUS < 0 or self.x + ROBOT_RADIUS > ARENA_W:
            return True
        if self.y - ROBOT_RADIUS < 0 or self.y + ROBOT_RADIUS > ARENA_H:
            return True

        for rect in obstacles:
            if circle_rect_collision(self.x, self.y, ROBOT_RADIUS, rect):
                return True

        return False

    def update(self, dt, obstacles):
        old_x, old_y, old_theta = self.x, self.y, self.theta

        self.x += self.v * math.cos(self.theta) * dt
        self.y += self.v * math.sin(self.theta) * dt
        self.theta = angle_wrap(self.theta + self.w * dt)

        if self.collides(obstacles):
            self.x, self.y, self.theta = old_x, old_y, old_theta
            self.v = 0.0
            self.w = 0.0
            self.crashed = True
        else:
            self.crashed = False

        drain = (abs(self.v) / MAX_SPEED + abs(self.w) / MAX_TURN) * 0.55 * dt
        self.battery = max(0.0, self.battery - drain)


class World:
    def __init__(self):
        self.obstacles = [
            pygame.Rect(140, 90, 70, 270),
            pygame.Rect(300, 0, 55, 180),
            pygame.Rect(280, 290, 240, 50),
            pygame.Rect(560, 100, 65, 280),
            pygame.Rect(675, 430, 130, 60),
            pygame.Rect(100, 560, 250, 55),
            pygame.Rect(465, 590, 75, 130),
            pygame.Rect(695, 120, 125, 55),
        ]

        self.targets = [
            {"pos": (820, 80), "rescued": False},
            {"pos": (760, 650), "rescued": False},
            {"pos": (110, 690), "rescued": False},
            {"pos": (510, 450), "rescued": False},
        ]

    def reset_targets(self):
        for target in self.targets:
            target["rescued"] = False

    def add_target(self, pos):
        if pos[0] >= ARENA_W:
            return

        for rect in self.obstacles:
            if rect.inflate(40, 40).collidepoint(pos):
                return

        self.targets.append({"pos": pos, "rescued": False})

    def add_obstacle(self, pos):
        if pos[0] >= ARENA_W:
            return

        w = random.randint(50, 95)
        h = random.randint(35, 80)
        rect = pygame.Rect(pos[0] - w // 2, pos[1] - h // 2, w, h)

        if rect.left < 0 or rect.right > ARENA_W:
            return
        if rect.top < 0 or rect.bottom > ARENA_H:
            return

        self.obstacles.append(rect)


class Planner:
    def __init__(self, obstacles):
        self.obstacles = obstacles
        self.cols = ARENA_W // CELL
        self.rows = ARENA_H // CELL

    def world_to_grid(self, point):
        gx = int(point[0] // CELL)
        gy = int(point[1] // CELL)
        return clamp(gx, 0, self.cols - 1), clamp(gy, 0, self.rows - 1)

    def grid_to_world(self, cell):
        return cell[0] * CELL + CELL // 2, cell[1] * CELL + CELL // 2

    def passable(self, cell):
        x, y = self.grid_to_world(cell)

        if x < ROBOT_RADIUS or x > ARENA_W - ROBOT_RADIUS:
            return False
        if y < ROBOT_RADIUS or y > ARENA_H - ROBOT_RADIUS:
            return False

        for rect in self.obstacles:
            inflated = rect.inflate(ROBOT_RADIUS * 2 + 8, ROBOT_RADIUS * 2 + 8)
            if inflated.collidepoint(x, y):
                return False

        return True

    def neighbors(self, cell):
        x, y = cell

        moves = [
            (-1, 0), (1, 0), (0, -1), (0, 1),
            (-1, -1), (-1, 1), (1, -1), (1, 1)
        ]

        result = []

        for dx, dy in moves:
            nxt = (x + dx, y + dy)

            if 0 <= nxt[0] < self.cols and 0 <= nxt[1] < self.rows:
                if self.passable(nxt):
                    cost = math.sqrt(2) if dx != 0 and dy != 0 else 1.0
                    result.append((nxt, cost))

        return result

    def heuristic(self, a, b):
        return math.hypot(a[0] - b[0], a[1] - b[1])

    def line_of_sight(self, a, b):
        steps = max(1, int(dist(a, b) // 6))

        for i in range(steps + 1):
            t = i / steps
            x = a[0] + (b[0] - a[0]) * t
            y = a[1] + (b[1] - a[1]) * t

            if x < ROBOT_RADIUS or x > ARENA_W - ROBOT_RADIUS:
                return False
            if y < ROBOT_RADIUS or y > ARENA_H - ROBOT_RADIUS:
                return False

            for rect in self.obstacles:
                inflated = rect.inflate(ROBOT_RADIUS * 2 + 8, ROBOT_RADIUS * 2 + 8)
                if inflated.collidepoint(x, y):
                    return False

        return True

    def smooth_path(self, path):
        if len(path) <= 2:
            return path

        smoothed = [path[0]]
        i = 0

        while i < len(path) - 1:
            j = len(path) - 1

            while j > i + 1:
                if self.line_of_sight(path[i], path[j]):
                    break
                j -= 1

            smoothed.append(path[j])
            i = j

        return smoothed

    def astar(self, start_world, goal_world):
        start = self.world_to_grid(start_world)
        goal = self.world_to_grid(goal_world)

        if not self.passable(start) or not self.passable(goal):
            return []

        frontier = []
        heapq.heappush(frontier, (0, start))

        came_from = {start: None}
        cost_so_far = {start: 0.0}

        while frontier:
            _, current = heapq.heappop(frontier)

            if current == goal:
                break

            for nxt, move_cost in self.neighbors(current):
                new_cost = cost_so_far[current] + move_cost

                if nxt not in cost_so_far or new_cost < cost_so_far[nxt]:
                    cost_so_far[nxt] = new_cost
                    priority = new_cost + self.heuristic(nxt, goal)
                    heapq.heappush(frontier, (priority, nxt))
                    came_from[nxt] = current

        if goal not in came_from:
            return []

        path_cells = []
        current = goal

        while current is not None:
            path_cells.append(current)
            current = came_from[current]

        path_cells.reverse()

        path = [self.grid_to_world(cell) for cell in path_cells]
        path[0] = start_world
        path[-1] = goal_world

        return self.smooth_path(path)


class Autopilot:
    def __init__(self):
        self.path = []
        self.target_index = None
        self.path_index = 0
        self.replan_timer = 0.0

    def reset(self):
        self.path = []
        self.target_index = None
        self.path_index = 0
        self.replan_timer = 0.0

    def nearest_target(self, robot, world):
        best_i = None
        best_d = float("inf")

        for i, target in enumerate(world.targets):
            if target["rescued"]:
                continue

            d = dist((robot.x, robot.y), target["pos"])
            if d < best_d:
                best_d = d
                best_i = i

        return best_i

    def update(self, robot, world, dt):
        target_i = self.nearest_target(robot, world)

        if target_i is None:
            robot.v = 0.0
            robot.w = 0.0
            self.path = []
            return

        target = world.targets[target_i]
        target_pos = target["pos"]

        if dist((robot.x, robot.y), target_pos) < 30:
            target["rescued"] = True
            self.reset()
            robot.v = 0.0
            robot.w = 0.0
            return

        self.replan_timer -= dt

        should_replan = (
            target_i != self.target_index
            or not self.path
            or self.replan_timer <= 0
        )

        if should_replan:
            planner = Planner(world.obstacles)
            self.path = planner.astar((robot.x, robot.y), target_pos)
            self.target_index = target_i
            self.path_index = 0
            self.replan_timer = 0.8

        if not self.path:
            robot.v = 0.0
            robot.w = 1.2
            return

        while self.path_index < len(self.path) - 1:
            if dist((robot.x, robot.y), self.path[self.path_index]) < 22:
                self.path_index += 1
            else:
                break

        waypoint = self.path[min(self.path_index, len(self.path) - 1)]

        desired = math.atan2(waypoint[1] - robot.y, waypoint[0] - robot.x)
        error = angle_wrap(desired - robot.theta)
        distance_to_waypoint = dist((robot.x, robot.y), waypoint)

        robot.w = clamp(error * 3.8, -MAX_TURN, MAX_TURN)

        speed_factor = max(0.15, 1.0 - min(1.0, abs(error) / 1.4))
        robot.v = clamp(distance_to_waypoint * 2.2, 35, MAX_SPEED) * speed_factor

        if abs(error) > 1.25:
            robot.v *= 0.25


def cast_lidar(robot, obstacles):
    points = []

    start_angle = robot.theta - LIDAR_FOV / 2
    delta = LIDAR_FOV / max(1, LIDAR_RAYS - 1)

    for i in range(LIDAR_RAYS):
        angle = start_angle + i * delta
        hit = None

        for r in range(0, LIDAR_RANGE, LIDAR_STEP):
            x = robot.x + math.cos(angle) * r
            y = robot.y + math.sin(angle) * r

            if x < 0 or x >= ARENA_W or y < 0 or y >= ARENA_H:
                hit = (x, y, r)
                break

            blocked = False

            for rect in obstacles:
                if rect.collidepoint(x, y):
                    blocked = True
                    break

            if blocked:
                hit = (x, y, r)
                break

        if hit is None:
            x = robot.x + math.cos(angle) * LIDAR_RANGE
            y = robot.y + math.sin(angle) * LIDAR_RANGE
            hit = (x, y, LIDAR_RANGE)

        points.append(hit)

    return points


def draw_grid(screen):
    for x in range(0, ARENA_W, CELL):
        pygame.draw.line(screen, GRID, (x, 0), (x, ARENA_H), 1)

    for y in range(0, ARENA_H, CELL):
        pygame.draw.line(screen, GRID, (0, y), (ARENA_W, y), 1)


def draw_lidar(screen, robot, lidar_points):
    origin = (int(robot.x), int(robot.y))

    for x, y, r in lidar_points:
        color = LIDAR if r < LIDAR_RANGE - 2 else (50, 105, 80)
        pygame.draw.line(screen, color, origin, (int(x), int(y)), 1)

    for x, y, r in lidar_points[::8]:
        if r < LIDAR_RANGE - 2:
            pygame.draw.circle(screen, LIDAR, (int(x), int(y)), 3)


def draw_path(screen, path):
    if len(path) < 2:
        return

    pygame.draw.lines(screen, PATH, False, path, 4)

    for point in path:
        pygame.draw.circle(screen, PATH, (int(point[0]), int(point[1])), 5)


def draw_targets(screen, world):
    font = pygame.font.SysFont("consolas", 14, bold=True)

    for i, target in enumerate(world.targets):
        x, y = target["pos"]
        color = TARGET_DONE if target["rescued"] else TARGET

        pygame.draw.circle(screen, color, (int(x), int(y)), 14)
        pygame.draw.circle(screen, WHITE, (int(x), int(y)), 14, 2)

        label = font.render(str(i + 1), True, WHITE)
        screen.blit(label, (x - label.get_width() // 2, y - label.get_height() // 2))


def draw_robot(screen, robot):
    center = (int(robot.x), int(robot.y))

    pygame.draw.circle(screen, ROBOT_DARK, center, ROBOT_RADIUS + 4)
    pygame.draw.circle(screen, ROBOT, center, ROBOT_RADIUS)

    front = (
        int(robot.x + math.cos(robot.theta) * 28),
        int(robot.y + math.sin(robot.theta) * 28)
    )

    pygame.draw.line(screen, WHITE, center, front, 4)

    left_angle = robot.theta + math.pi / 2
    right_angle = robot.theta - math.pi / 2

    left_wheel = (
        int(robot.x + math.cos(left_angle) * 18),
        int(robot.y + math.sin(left_angle) * 18)
    )

    right_wheel = (
        int(robot.x + math.cos(right_angle) * 18),
        int(robot.y + math.sin(right_angle) * 18)
    )

    pygame.draw.circle(screen, WHITE, left_wheel, 4)
    pygame.draw.circle(screen, WHITE, right_wheel, 4)


def draw_panel(screen, font, small_font, robot, world, mode):
    pygame.draw.rect(screen, PANEL_BG, (PANEL_X, 0, WIDTH - PANEL_X, HEIGHT))

    x = PANEL_X + 24
    y = 28

    def write(text, color=TEXT, gap=26, used_font=None):
        nonlocal y
        surface = (used_font or font).render(text, True, color)
        screen.blit(surface, (x, y))
        y += gap

    rescued = sum(1 for t in world.targets if t["rescued"])
    total = len(world.targets)

    left, right = robot.wheel_speeds()

    write("RESCUEBOT LAB", WHITE, 36)
    write(f"Mode: {mode}", PATH if mode == "AUTO" else ROBOT, 32)

    write(f"Victims: {rescued}/{total}")
    write(f"Robot x: {robot.x:7.1f}")
    write(f"Robot y: {robot.y:7.1f}")
    write(f"Theta: {math.degrees(robot.theta):6.1f} deg")
    write(f"Speed v: {robot.v:7.1f}")
    write(f"Turn w: {robot.w:7.2f}")
    write(f"Left wheel:  {left:7.1f}")
    write(f"Right wheel: {right:7.1f}")

    y += 10
    write("Battery", MUTED, 22)

    bar_w = 230
    bar_h = 16

    pygame.draw.rect(screen, (45, 50, 60), (x, y, bar_w, bar_h))
    pygame.draw.rect(screen, (100, 215, 130), (x, y, int(bar_w * robot.battery / 100), bar_h))
    pygame.draw.rect(screen, WHITE, (x, y, bar_w, bar_h), 1)

    y += 34
    write(f"{robot.battery:5.1f}%")

    if robot.crashed:
        write("Collision detected", RED, 34)

    y += 18
    write("Controls", WHITE, 30)
    write("M        auto/manual", MUTED, 22, small_font)
    write("WASD     manual drive", MUTED, 22, small_font)
    write("Left     add victim", MUTED, 22, small_font)
    write("Right    add obstacle", MUTED, 22, small_font)
    write("R        reset robot", MUTED, 22, small_font)
    write("T        reset victims", MUTED, 22, small_font)
    write("C        clear path", MUTED, 22, small_font)
    write("ESC      quit", MUTED, 22, small_font)

    y += 18
    write("Pipeline", WHITE, 30)
    write("LiDAR raycasting", MUTED, 22, small_font)
    write("A* path planning", MUTED, 22, small_font)
    write("Waypoint following", MUTED, 22, small_font)
    write("Differential drive", MUTED, 22, small_font)


def handle_manual(keys, robot):
    v = 0.0
    w = 0.0

    if keys[pygame.K_w] or keys[pygame.K_UP]:
        v += 120

    if keys[pygame.K_s] or keys[pygame.K_DOWN]:
        v -= 90

    if keys[pygame.K_a] or keys[pygame.K_LEFT]:
        w -= 2.3

    if keys[pygame.K_d] or keys[pygame.K_RIGHT]:
        w += 2.3

    robot.v = v
    robot.w = w


def main():
    pygame.init()
    pygame.display.set_caption("RescueBot Robotics Simulator")

    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    clock = pygame.time.Clock()

    font = pygame.font.SysFont("consolas", 20)
    small_font = pygame.font.SysFont("consolas", 15)

    world = World()
    robot = Robot(55, 60, 0.0)
    autopilot = Autopilot()

    auto_mode = True
    running = True

    while running:
        dt = clock.tick(FPS) / 1000.0

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False

                if event.key == pygame.K_m:
                    auto_mode = not auto_mode
                    robot.v = 0.0
                    robot.w = 0.0

                if event.key == pygame.K_r:
                    robot.reset()
                    autopilot.reset()

                if event.key == pygame.K_t:
                    world.reset_targets()
                    autopilot.reset()

                if event.key == pygame.K_c:
                    autopilot.reset()

            if event.type == pygame.MOUSEBUTTONDOWN:
                mx, my = pygame.mouse.get_pos()

                if mx < ARENA_W:
                    if event.button == 1:
                        world.add_target((mx, my))
                        autopilot.reset()

                    if event.button == 3:
                        world.add_obstacle((mx, my))
                        autopilot.reset()

        keys = pygame.key.get_pressed()

        if auto_mode:
            autopilot.update(robot, world, dt)
        else:
            handle_manual(keys, robot)

        if robot.battery <= 0:
            robot.v = 0.0
            robot.w = 0.0

        robot.update(dt, world.obstacles)
        lidar_points = cast_lidar(robot, world.obstacles)

        screen.fill(BG)

        pygame.draw.rect(screen, ARENA_BG, (0, 0, ARENA_W, ARENA_H))
        draw_grid(screen)

        for rect in world.obstacles:
            pygame.draw.rect(screen, OBSTACLE, rect, border_radius=4)
            pygame.draw.rect(screen, (150, 160, 180), rect, 2, border_radius=4)

        draw_targets(screen, world)
        draw_lidar(screen, robot, lidar_points)
        draw_path(screen, autopilot.path)
        draw_robot(screen, robot)

        mode = "AUTO" if auto_mode else "MANUAL"
        draw_panel(screen, font, small_font, robot, world, mode)

        pygame.display.flip()

    pygame.quit()


if __name__ == "__main__":
    main()