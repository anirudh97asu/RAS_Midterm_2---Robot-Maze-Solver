import cv2
import numpy as np

def get_charuco_corners(image_path):

    image = cv2.imread(image_path)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    ARUCO_DICT = cv2.aruco.DICT_4X4_50

    # Get the dictionary object
    dictionary = cv2.aruco.getPredefinedDictionary(ARUCO_DICT)

    # Create CharucoBoard
    board = cv2.aruco.CharucoBoard(
        size=(5, 8),  # 5 columns, 8 rows of squares
        squareLength=0.03,  # 30mm squares
        markerLength=0.024,  # 24mm markers
        dictionary=dictionary
)

    # Create CharucoParameters
    charucoParams = cv2.aruco.CharucoParameters()

    # Create DetectorParameters
    detectorParams = cv2.aruco.DetectorParameters()

    # Create CharucoDetector
    detector = cv2.aruco.CharucoDetector(board, charucoParams, detectorParams)

    # Detect charuco board
    charucoCorners, charucoIds, markerCorners, markerIds = detector.detectBoard(image)

    wanted = [3, 27, 24, 0]   # TL, TR, BR, BL (choose an order and stick to it)

    ids = charucoIds.ravel().tolist()
    pts = charucoCorners.reshape(-1, 2)        # (x, y) pixel coords
    id2pt = {i: p for i, p in zip(ids, pts)}

    missing = [i for i in wanted if i not in id2pt]
    if missing:
        #pass
        raise ValueError(f"Missing Charuco IDs: {missing}")

    img_points = np.array([id2pt[i] for i in wanted], dtype=np.float32)  # shape (4,2)


    # if charucoIds is not None and len(charucoIds) > 0:
    #     print(f"\n\nNumber of Charuco corners detected: {len(charucoIds)}")
    #     for i, corner_id in enumerate(charucoIds):
    #         print(f"Charuco Corner ID: {corner_id[0]}")
    #         # charucoCorners[i] is a (1, 2) array with (x, y)
    #         corner = charucoCorners[i][0]
    #        print(f"  Position (pixels): ({corner[0]:.2f}, {corner[1]:.2f})")
    
    draw = image.copy()
    # if markerIds is not None and len(markerIds) > 0:
    #     cv2.aruco.drawDetectedMarkers(draw, markerCorners, markerIds)
        
    if charucoIds is not None and len(charucoIds) > 0:
        cv2.aruco.drawDetectedCornersCharuco(draw, charucoCorners, charucoIds, (255, 0, 0))

    # cv2.imshow('Detected Charuco Board', draw)
    # cv2.waitKey(0)
    # cv2.destroyAllWindows()

    cv2.imwrite('charuco_detected.png', draw)

    print(img_points)
    return img_points


if __name__ =="__main__":

    image_path = r"/home/anirudh97/Downloads/midterm_2/resized_charucofeed.png"
    get_charuco_corners(image_path=image_path)