import cv2
import numpy as np

# Create dictionary
aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)

# Create ChArUco board (squares_x, squares_y, square_length, marker_length, dictionary)
board = cv2.aruco.CharucoBoard(
    size=(5, 8),           # 5 columns, 7 rows of squares
    squareLength=0.03,     # 40mm squares (adjust to your actual size)
    markerLength=0.024,     # 20mm markers (adjust to your actual size)
    dictionary=aruco_dict
)

# Generate board image
img = board.generateImage(outSize=(2000, 2800))  # High resolution for printing

# Save
cv2.imwrite('charuco_board.png', img)