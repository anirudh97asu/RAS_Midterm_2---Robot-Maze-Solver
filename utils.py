import numpy as np
from typing import List, Tuple, Optional

[(125, 80), (430,96), (411, 395), (114, 387)]

def compute_homography(source_points: np.ndarray, target_points: np.ndarray) -> np.ndarray:
    """
    Calculate 3x3 homography matrix using DLT algorithm.
    Solves: target ~ H @ source in homogeneous coordinates
    
    Args:
        source_points: Nx2 array of source coordinates
        target_points: Nx2 array of target coordinates
        
    Returns:
        3x3 homography matrix
    """
    num_points = source_points.shape[0]
    constraint_matrix = []
    
    for i in range(num_points):
        src_x, src_y = source_points[i]
        tgt_x, tgt_y = target_points[i]
        
        # Build constraint equations for DLT
        constraint_matrix.append([
            -src_x, -src_y, -1.0, 
            0.0, 0.0, 0.0, 
            src_x * tgt_x, src_y * tgt_x, tgt_x
        ])
        constraint_matrix.append([
            0.0, 0.0, 0.0, 
            -src_x, -src_y, -1.0, 
            src_x * tgt_y, src_y * tgt_y, tgt_y
        ])
    
    A = np.array(constraint_matrix, dtype=np.float64)
    
    # Solve using SVD - solution is last row of V^T
    _, _, V_transpose = np.linalg.svd(A)
    homography_vector = V_transpose[-1]
    
    # Reshape to 3x3 matrix and normalize
    H = homography_vector.reshape(3, 3)
    
    if np.abs(H[2, 2]) > 1e-10:
            H = H / H[2, 2]
        
    return H

def transform_points(H_matrix, pixel_coords: List[Tuple[float, float]]) -> np.ndarray:
    """
    Transform pixel coordinates to robot coordinates using the homography.
    
    Args:
        pixel_coords: List of (x, y) tuples in pixel space
        
    Returns:
        Nx2 numpy array of transformed coordinates in robot space
    """
    points = np.array(pixel_coords, dtype=np.float64)
    
    if points.ndim == 1:
        points = points.reshape(1, -1)
    
    # Convert to homogeneous coordinates
    num_points = points.shape[0]
    homogeneous_coords = np.hstack([points, np.ones((num_points, 1))])
    
    # Apply homography transformation
    transformed = (H_matrix @ homogeneous_coords.T).T
    
    # Normalize by w coordinate (handle division by near-zero)
    w_coords = transformed[:, 2:3]
    w_coords = np.where(np.abs(w_coords) < 1e-10, 1.0, w_coords)
    
    robot_coords = transformed[:, :2] / w_coords
    
    return robot_coords