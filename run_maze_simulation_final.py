from opencv_module.opencam import capture_camera_feed
from maze_extraction import MazeExtraction
from agentic_module.gemini_agent import GeminiVisionAPI
from dobot_movement.pydobot_port import analyze_port
from dobot_movement.homography_dobot import run_homography
from path_planning.solve_maze import run_astar_search

maze_detector = MazeExtraction()

from time import time as timer

import json
import os
from serial.tools import list_ports
from pydobot import Dobot
import sys
import time
import cv2
import numpy as np
np.set_printoptions(threshold=sys.maxsize)


#port = analyze_port()
DOBOT_PORT = "/dev/ttyACM0"

agent = GeminiVisionAPI()


def connect_dobot():
    device = Dobot(port=DOBOT_PORT)
    return device



# dobot Home Position Coordinates
HOME_X = 224.62
HOME_Y = -11.58
HOME_Z = 88.30
HOME_R = 2.95

CAMERA_X = 230.38
CAMERA_Y = -10.10
CAMERA_Z = 40.20
CAMERA_R = -5.67

NORMAL_VELOCITY = 120.0     # mm/s
NORMAL_ACCELERATION = 120.0 # mm/s^2

Z_WORK  = -25.0



def move_dobot(robot_points):

    def wait(dobot_device):
        """Wait for current command to complete"""
        try:
            if hasattr(dobot_device, 'wait'):
                dobot_device.wait()
            else:
                time.sleep(0.3)
        except Exception:
            time.sleep(0.3)

    if robot_points is not None:
        
        dobot_device = connect_dobot()
        dobot_device.speed(NORMAL_VELOCITY, NORMAL_ACCELERATION)
        
        for x, y in robot_points:

            dobot_device.move_to(x=float(x), y=float(y), z=float(Z_WORK), r=float(HOME_R))
            wait(dobot_device)

        
        dobot_device.move_to(x=HOME_X, y=HOME_Y, z=HOME_Z, r=HOME_R)
        dobot_device.close()


def gemini_prompt(task="1", grid_size=None, bboxes=[], start_symbol="RED", end_symbol="GREEN"):
    systen_prompt = """You are an expert in solving maze puzzles. Given a grid configuration, your job is identify exactly what the user_query is
                    and answer accordingly"""
    
    if task == "1":
        user_query = f"""Analyze this maze image containing two colored circles.

                            TASK: Match each bounding box to its circle color (Red or Green).

                            INPUT COORDINATES:
                            Bbox_1: {bboxes[0]}
                            Bbox_2: {bboxes[1]}

                            OUTPUT REQUIREMENTS:
                            Return ONLY a valid JSON object mapping colors to bounding box identifiers.
                            No markdown formatting, no code blocks, no explanations.

                            Required format:
                            {{"Red":"Bbox_1","Green":"Bbox_2"}}
                        """

    return systen_prompt, user_query


def get_start_end(input_str):


    if input_str == "1":
        start = "Green"
        end = "Red"
        return start, end
        
    elif input_str == "2":
        start = "Red"
        end = "Green"

        return start, end

    else:
        return "invalid"

def create_axis_aligned_keypoints(pixel_points, step_size=30):
    """
    Create axis-aligned path by sampling at intervals and forcing axis-parallel movement.
    """
    keypoints = [pixel_points[0]]
    
    i = 0
    while i < len(pixel_points) - 1:
        current = keypoints[-1]
        
        # Look ahead by step_size
        target_idx = min(i + step_size, len(pixel_points) - 1)
        target = pixel_points[target_idx]
        
        dx = target[0] - current[0]
        dy = target[1] - current[1]
        
        # Move in dominant direction first
        if abs(dx) > abs(dy):
            # Move horizontally first
            next_point = np.array([target[0], current[1]])
        else:
            # Move vertically first
            next_point = np.array([current[0], target[1]])
        
        # Only add if different from current
        if not np.array_equal(next_point, current):
            keypoints.append(next_point)
        
        i = target_idx
    
    # Ensure we reach the end point
    if not np.array_equal(keypoints[-1], pixel_points[-1]):
        end = pixel_points[-1]
        last = keypoints[-1]
        
        # Add intermediate point if needed
        if last[0] != end[0] and last[1] != end[1]:
            if abs(end[0] - last[0]) > abs(end[1] - last[1]):
                keypoints.append(np.array([end[0], last[1]]))
            else:
                keypoints.append(np.array([last[0], end[1]]))
        
        keypoints.append(end)
    
    return np.array(keypoints)



# For drawing - NO diagonals
def draw_axis_aligned_path(image, points, color=(0, 255, 0), thickness=2):
    """Draw ONLY horizontal and vertical lines."""
    for i in range(len(points) - 1):
        p1 = points[i].astype(int)
        p2 = points[i + 1].astype(int)
        
        # Force axis-aligned by going horizontal first, then vertical
        if p1[0] != p2[0] and p1[1] != p2[1]:
            mid = np.array([p2[0], p1[1]])
            cv2.line(image, tuple(p1), tuple(mid), color, thickness)
            cv2.line(image, tuple(mid), tuple(p2), color, thickness)
        else:
            cv2.line(image, tuple(p1), tuple(p2), color, thickness)

def run_simulation(home_position=False, camera_feed=False, camera_index=0):

    def yx_to_xy(pts):         # pts shape (N, 2) or (N,1,2) flattened later
        return pts[:, ::-1].copy()

    start_coord = None
    end_coord = None

    delta = 10

    print("What is the grid starting and ending points that you want to choose? 1 for Green and 2 for Red:")
    input_str = input()

    start, end = get_start_end(input_str=input_str)

    if home_position:
        
        dobot_var = connect_dobot()
        dobot_var.move_to(HOME_X, HOME_Y, HOME_Z, HOME_R)
    
    if camera_feed:
        dobot_var.move_to(CAMERA_X, CAMERA_Y, CAMERA_Z, CAMERA_R)
        image_path = capture_camera_feed(camera_index)
        dobot_var.move_to(HOME_X, HOME_Y, HOME_Z, HOME_R)
        print(image_path)
    
    else:
        
        image_path = "/home/anirudh97/Downloads/midterm_2/opencv_module/imgs_to_test/cardboard_frame_2.png"

    if dobot_var:
        dobot_var.close()

    extracted_results = maze_detector.run_extraction(image_path=image_path)
    maze_warped, transformed_bboxes, circle_bboxes, transformation_matrix, rotation = extracted_results["warped_maze"], extracted_results["transformed_bboxes"],extracted_results["circle_bbox_original"], extracted_results["transformation_matrix"],extracted_results["rotation"]
    

    system_prompt, user_prompt = gemini_prompt(task="1", bboxes=circle_bboxes)
    response = agent.query(image=maze_warped,prompt=user_prompt,system_prompt=system_prompt)
    response = response.replace("`", "")
    response = response.replace("json", "")
    response = json.loads(response)
    print("task_1_response", response)

    print(transformed_bboxes)

    if response.get(start) == "Bbox_1":
        start_coord = (transformed_bboxes[0][1] + delta, transformed_bboxes[0][0] + delta)
        end_coord = (transformed_bboxes[1][3] - delta, transformed_bboxes[1][2] - delta)
    
    else:
        start_coord = (transformed_bboxes[1][3] - delta, transformed_bboxes[1][2] - delta)
        end_coord = (transformed_bboxes[0][1] + delta, transformed_bboxes[0][0] + delta)
    

    if start_coord is not None and end_coord is not None:

        pixel_path = run_astar_search(maze_warped, start_coord, end_coord, transformed_bboxes=transformed_bboxes)
        
        pixel_way_points = np.array(pixel_path)

        # Usage:
        warped_path_points_transform = pixel_way_points.reshape(-1, 1, 2)
        print(pixel_way_points.shape)

        if rotation:
            warped_path_xy = warped_path_points_transform.copy()
            warped_path_xy[:, :, [0, 1]] = warped_path_xy[:, :, [1, 0]]  # Swap to (x, y)
    
            # Now apply the inverse transform
            original_path_points = cv2.perspectiveTransform(
                warped_path_xy.astype(np.float32), 
                np.linalg.inv(transformation_matrix)
            )

            #original_path_points = cv2.perspectiveTransform(warped_path_points_transform.astype(np.float32), np.linalg.inv(transformation_matrix))
            original_path_points = original_path_points.reshape(-1, 2)
            original_path_points = create_axis_aligned_keypoints(original_path_points)
        
        else:
            x_offset, y_offset = transformation_matrix  # This is (x, y) from crop
            warped_path_xy = warped_path_points_transform.copy()
            warped_path_xy[:, :, [0, 1]] = warped_path_xy[:, :, [1, 0]] 
            original_path_points = warped_path_xy.reshape(-1, 2)
            # Path points are in (y, x) format
            original_path_points[:, 0] += x_offset  # Add y_offset to y-coordinates (column 0)
            original_path_points[:, 1] += y_offset  # Ad
            original_path_points = create_axis_aligned_keypoints(original_path_points)
            #original_path_points_xy = yx_to_xy(original_path_points)


        original_image = cv2.imread(image_path)

        print(original_path_points.shape)


        for i in range(len(original_path_points) - 1):
            pt1 = tuple(original_path_points[i].astype(int))
            pt2 = tuple(original_path_points[i + 1].astype(int))
            cv2.line(original_image, pt1, pt2, (0, 0, 255), 2)
        
        #Draw circles at each point
        for point in original_path_points:
            pt = tuple(point.astype(int))
            cv2.circle(original_image, pt, 5, (255, 0, 0), -1)


        # for (x0,y0),(x1,y1) in zip(segments[:-1], segments[1:]):
        #     cv2.line(out, (x0,y0), (x1,y1), (0,0,255), 3, cv2.LINE_8)
        
        cv2.imwrite("maze_solved_path_overlayed_original.png", original_image)

        robot_points = run_homography(original_image, original_path_points)

        print(f"Length of robot_points: {robot_points.shape}")

        move_dobot(robot_points=robot_points[::-1])

        #move_dobot(overlayed_img=original_image, original_path_points=keypoints_path_points)


    return

if __name__ == "__main__":
    run_simulation(home_position=True, camera_feed=True, camera_index=2)