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
from opencv_module.charuco_markers import get_charuco_corners
from dobot_movement.homography_standalone import compute_homography
import os
import pickle

# ----------- Fixed serial port -----------
DOBOT_PORT = "/dev/ttyACM0"
 
world_pts = np.array([
        [331.37, 95.41],   # dobot (0,   0)
        [335.43, -93.78],   # dobot (640, 0)
        [243.20, -95.19],    # dobot (640, 480)
        [239.13, 95.69],  # dobot (0,   480)
    ], dtype=np.float32)

# H, _ = cv2.findHomography(img_pts, world_pts)
# HINV = np.linalg.inv(H)

HOME_X = 224.62
HOME_Y = -5
HOME_Z = 140
HOME_R = 2.95

# ----------- Motion params -----------
HOME      = (224.62, -5, 140, 2.95) 
Z_TRAVEL  = 60.0
Z_WORK    = 30.0
VELOCITY  = 150
ACCEL     = 150

def view_path_movement(image, reqd_points):

    # Convert to OpenCV pixel format (y, x)
    #opencv_points = [(y, x) for x, y in reqd_points]
    # Result: [(50, 100), (150, 200), (250, 300)]

    # Or if you're accessing pixels in an image:
    new_image = np.zeros((480, 640, 3), dtype=np.uint8)  # height=480, width=640

    for x, y in reqd_points:
        # Access using [y, x] or [row, col]
        new_image[int(x), int(y)] = [0, 0, 0]  # Se
    
    cv2.imshow("image_path", new_image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
        

def compute_robot_points(maze_image, homography_matrix, path_points):
    reqd_points = []
    for point in path_points:
        reqd_points.append(np.array([point[1], point[0]], dtype=np.float32))  # (x, y) in pixel coords


    #view_path_movement(maze_image, reqd_points)

    if path_points.ndim == 2 and path_points.shape[1] == 2:
        # Shape is (N, 2), reshape to (N, 1, 2)
        path_points = path_points.reshape(-1, 1, 2)
    elif path_points.ndim == 1:
        # Shape is (2,) for a single point, reshape to (1, 1, 2)
        path_points = path_points.reshape(1, 1, 2)

    path_points = path_points.astype(np.float32)
    print("Shape of points in Path: ", path_points.shape)

    robot_points = cv2.perspectiveTransform(path_points, homography_matrix)

    return robot_points

def run_homography(maze_image, charuco_image_path, path_points):
    image_points = get_charuco_corners(image_path=charuco_image_path)
    if not os.path.exists("homography_matrix.pkl"):
        homography_matrix = compute_homography(world_pts, image_points)
        pickle.dump(homography_matrix, open(r"homography_matrix.pkl", "wb"))
    
    else:
        homography_matrix = pickle.load(open(r"homography_matrix.pkl", "rb"))


    #homography_matrix = compute_homography(img_pts, world_pts)
    robot_points = compute_robot_points(maze_image=maze_image,homography_matrix= homography_matrix, path_points=path_points)
    return robot_points


if __name__ == "__main__":
    charuco_image_path = r""
    maze_image = ""
    path_points = []
    robot_path = run_homography(maze_image=maze_image, charuco_image_path=charuco_image_path, path_points=path_points)       
