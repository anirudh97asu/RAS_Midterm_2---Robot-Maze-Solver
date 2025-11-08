"""
Dobot + camera runner (matrix traversal, NOT diagonal)
- Fixed port: /dev/ttyACM0
- Live camera feed ON
- Traverse the 640x480 image like a matrix (boustrophedon/zig-zag scan)
- Map each pixel (via homography H) to real-world XY and move there at Z_WORK
- Return to HOME, turn camera OFF, exit

Tunable:
  X_STEP, Y_STEP   -> pixel stride for the scan (keep modest to avoid huge queues)
  Z_TRAVEL, Z_WORK -> safe heights

Deps: opencv-python, numpy, pyserial, pydobot
"""

import cv2
import numpy as np
import time
from pydobot import Dobot
from utils import compute_homography, transform_points
import pickle

# ----------- Fixed serial port -----------
DOBOT_PORT = "/dev/ttyACM0"

# Current pose: Position(x=232.71726989746094, y=-8.917600631713867, z=81.44151306152344, r=3.7067291736602783)
 
# ----------- Given calibration -----------
FRAME_W, FRAME_H = 640, 480
#[(17, 45), (553, 67), (506, 441), (23, 425)]
img_pts = np.array([[39, 30], [624, 52], [569, 469], [53, 440]], dtype=np.float32)
world_pts = np.array([
    [199.58, -99.04],   # img (0,   0)
    [209.82, 66.01],   # img (640, 0)
    [337.82, 65.64],    # img (640, 480)
    [327.85, -119.24],  # img (0,   480)
], dtype=np.float32)
# H, _ = cv2.findHomography(img_pts, world_pts)
# HINV = np.linalg.inv(H)

# ----------- Motion params -----------
HOME      = (215.39, 1.06, 91.73, 0.28) 
Z_TRAVEL  = 60.0
Z_WORK    = 30.0
VELOCITY  = 150
ACCEL     = 150

def view_path_movement(image, reqd_points):

    # Convert to OpenCV pixel format (y, x)
    #opencv_points = [(y, x) for x, y in reqd_points]
    # Result: [(50, 100), (150, 200), (250, 300)]

    # Or if you're accessing pixels in an image:
    #image = np.zeros((480, 640, 3), dtype=np.uint8)  # height=480, width=640

    for x, y in reqd_points:
        # Access using [y, x] or [row, col]
        image[int(x), int(y)] = [0, 0, 0]  # Se
    
    cv2.imshow("image_path", image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
        

def compute_robot_points(image, homography_matrix, path_points):
    reqd_points = []
    for point in path_points:
        reqd_points.append(np.array([point[1], point[0]], dtype=np.float32))  # (x, y) in pixel coords


    view_path_movement(image, reqd_points)

    robot_points = transform_points(homography_matrix, reqd_points)

    return robot_points

def run_homography(image, path_points):
    homography_matrix = cv2.getPerspectiveTransform(img_pts, world_pts)
    #homography_matrix = compute_homography(img_pts, world_pts)
    robot_points = compute_robot_points(image=image,homography_matrix= homography_matrix, path_points=path_points)
    print(robot_points[0], robot_points[-1])
    return robot_points


if __name__ == "__main__":
    robot_path = run_homography()       
