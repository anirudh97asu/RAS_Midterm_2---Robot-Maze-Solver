import cv2
import numpy as np
from heapq import heappush, heappop

DT = cv2.distanceTransform


def dist_transform(free: np.ndarray) -> np.ndarray:
    """Distance transform on a free-space mask (255=free, 0=wall)."""
    return DT((free * 255).astype("uint8"), cv2.DIST_L2, 3).astype(np.float32)


def remove_circles(binary_maze: np.ndarray, circle_bboxes):
    """Erase circular start/goal markers from the binarized maze."""
    for bbox in circle_bboxes or []:
        xmin, ymin, xmax, ymax = bbox
        binary_maze[int(ymin): int(ymax), int(xmin): int(xmax)] = 255
    return binary_maze


def _reconstruct_path_and_turns(came_from, start, goal, include_endpoints=True):
    """
    Reconstruct path from start->goal and extract axis-parallel turning points.
    Returns (path, turns) where both are lists of (y, x) pixel coordinates.
    """
    path = [goal]
    turns = []
    cur = goal
    last_step = None  # (dy, dx)

    while cur != start:
        parent = came_from[cur]
        step = (cur[0] - parent[0], cur[1] - parent[1])  # direction parent->cur

        if last_step is None:
            last_step = step
        elif step != last_step:
            # Direction changed at `cur` -> this is a turn.
            turns.append(cur)
            last_step = step

        cur = parent
        path.append(cur)

    path.reverse()
    turns.reverse()
    if include_endpoints:
        turns = [start] + turns + [goal]
    return path, turns


def astar(maze, start, goal, clearance_px=25, alpha=12.0, p=2.0, flag=False):
    """
    A* over a binary maze (0=wall, 255=free).
    Returns (path, turning_points). If no path, returns (None, None).
    All coordinates are (y, x).
    """
    h, w = maze.shape
    if not (0 <= start[0] < h and 0 <= start[1] < w):
        raise ValueError("start out of bounds")
    if not (0 <= goal[0] < h and 0 <= goal[1] < w):
        raise ValueError("goal out of bounds")

    if maze[start[0], start[1]] == 0:
        print(f"Start {start} is a wall!")
        return None, None
    if maze[goal[0], goal[1]] == 0:
        print(f"Goal {goal} is a wall!")
        return None, None

    def heuristic(a, b):
        return abs(a[0] - b[0]) + abs(a[1] - b[1])  # Manhattan

    open_set = []
    heappush(open_set, (0, start))
    came_from = {}
    g_score = {start: 0.0}
    f_score = {start: heuristic(start, goal)}

    free = (maze == 255).astype(np.uint8)
    D = dist_transform(free)
    if clearance_px > 0:
        penalty = np.clip((clearance_px - D) / max(clearance_px, 1e-6), 0.0, 1.0) ** p
    else:
        penalty = np.zeros_like(D, dtype=np.float32)

    while open_set:
        _, current = heappop(open_set)

        if current == goal:
            return _reconstruct_path_and_turns(came_from, start, goal)

        for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            ny, nx = current[0] + dy, current[1] + dx
            if 0 <= ny < h and 0 <= nx < w and maze[ny, nx] == 255:
                neighbor = (ny, nx)
                step_cost = 1.0 + alpha * float(penalty[ny, nx])
                tentative_g = g_score[current] + step_cost

                if neighbor not in g_score or tentative_g < g_score[neighbor]:
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g
                    f_score[neighbor] = tentative_g + heuristic(neighbor, goal)
                    heappush(open_set, (f_score[neighbor], neighbor))

    return None, None


def _draw_axis_parallel_lines(img_bgr, turns_yx, thickness=2, color=(0, 0, 255)):
    """
    Draw ONLY axis-parallel, crisp straight segments between (y,x) turning points.
    Uses LINE_8 (no anti-aliasing).
    """
    pts = [(int(y), int(x)) for (y, x) in turns_yx]
    for (y1, x1), (y2, x2) in zip(pts, pts[1:]):
        if y1 == y2 or x1 == x2:
            cv2.line(img_bgr, (x1, y1), (x2, y2), color, thickness, lineType=cv2.LINE_8)
        else:
            # Shouldn't happen for 4-connected A*; split into an L to remain axis-parallel.
            cv2.line(img_bgr, (x1, y1), (x2, y1), color, thickness, lineType=cv2.LINE_8)
            cv2.line(img_bgr, (x2, y1), (x2, y2), color, thickness, lineType=cv2.LINE_8)


def run_astar_search(warped_maze, start, goal, transformed_bboxes, visualize=True, out_path="path_axis_red.png"):
    """
    Binarize the maze, erase circles, run A*, and (optionally) draw only
    crisp axis-parallel straight lines connecting the turning points.
    """
    warped_gray = cv2.cvtColor(warped_maze, cv2.COLOR_BGR2GRAY)

    binary_maze = cv2.adaptiveThreshold(
        warped_gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY,
        15, 5,
    )

    final_maze = remove_circles(binary_maze=binary_maze, circle_bboxes=transformed_bboxes)

    flag = (start[0] / final_maze.shape[0]) <= 0.1 or (start[0] / final_maze.shape[0]) >= 0.9

    path, turns = astar(final_maze, start, goal, flag=flag)

    # Draw ONLY straight axis-parallel segments (no smoothing) between (y,x) turns
    if visualize and turns and len(turns) >= 2:
        img = warped_maze.copy()
        _draw_axis_parallel_lines(img, turns, thickness=2, color=(0, 0, 255))
        cv2.imwrite(out_path, img)

    return path, turns  # turns is a list of (y, x) pixels


if __name__ == "__main__":
    # Example inputs
    tf = [[286, 105, 328, 147], [2, 182, 40, 219]]  # (xmin, ymin, xmax, ymax)
    start = (209, 30)   # (y, x)
    goal = (115, 296)   # (y, x)

    img = cv2.imread("maze.png")
    path, turns = run_astar_search(img, start, goal, transformed_bboxes=tf, visualize=True)

    print("Path length:", 0 if path is None else len(path))
    print("Turning points (y, x):", turns)
