import cv2
import numpy as np
import pickle
from opencv_module.charuco_markers import get_charuco_corners


def compute_homography(image_points, world_points):
    H, mask = cv2.findHomography(np.array(image_points), np.array(world_points), method=cv2.RANSAC, ransacReprojThreshold=2.0)
    return H



if __name__ == "__main__":
    image_path = "camera_charuco.png"

    charuco_reqd_points = get_charuco_corners(image_path)

    world_pts = np.array([
        [331.37, 95.41],   # dobot (0,   0)
        [335.43, -93.78],   # dobot (640, 0)
        [243.20, -95.19],    # dobot (640, 480)
        [239.13, 95.69],  # dobot (0,   480)
    ], dtype=np.float32)

    image_points = get_charuco_corners(image_path=image_path)

    homography_matrix = compute_homography(image_points, world_pts)

    pickle.dump(homography_matrix, open(r"homography_matrix.pkl", "wb"))


