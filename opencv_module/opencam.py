# import cv2

# def capture_camera_feed(camera_index=0):
#     # Open the default camera (camera index 0)
#     cap = cv2.VideoCapture(camera_index)

#     image_path = r"frame.png"

#     if not cap.isOpened():
#         print("Error: Could not open the camera.")
#         exit()

#     # Set the desired resolution (e.g., 640x480)
#     cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
#     cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

#     while True:
#         # Capture frame-by-frame
#         ret, frame = cap.read()

#         if not ret:
#             print("Error: Could not read frame.")
#             break

#         # Display the resulting frame
#         #cv2.imwrite(image_path, frame)

#         #Exit the loop when 'q' is pressed
#         if cv2.waitKey(1) & 0xFF == ord('q'):
#             cv2.imwrite(image_path, frame)
#             break

#     # Release the camera and close all OpenCV windows
#     cap.release()
#     cv2.destroyAllWindows()

#     return image_path

# if __name__ == "__main__":
#     image_path = capture_camera_feed(camera_index=1)





import cv2
from pydobot import Dobot

def capture_camera_feed(camera_index=0):
    print(f"Attempting to open camera {camera_index}...")
    image_path = "/home/anirudh97/Downloads/midterm_2/frame.png"
    cap = cv2.VideoCapture(camera_index)
    
    if not cap.isOpened():
        print(f"Error: Could not open camera {camera_index}.")
        # Try to find available cameras
        print("Searching for available cameras...")
        for i in range(5):
            test_cap = cv2.VideoCapture(i)
            if test_cap.isOpened():
                print(f"Found camera at index {i}")
                test_cap.release()
        return None
    
    # Set the desired resolution
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    print("Camera opened successfully! Press 'q' to capture and quit.")
    
    while True:
        ret, frame = cap.read()
        
        if not ret:
            print("Error: Could not read frame.")
            break
        
        # Display the frame so you can see it's working
        cv2.imshow('Camera Feed', frame)
        
        # Exit and save when 'q' is pressed
        if cv2.waitKey(1) & 0xFF == ord('q'):
            cv2.imwrite(image_path, frame)
            print(f"Frame saved to {image_path}")
            break

        #cv2.imwrite(image_path, frame)

    cap.release()
    cv2.destroyAllWindows()
    return image_path

if __name__ == "__main__":
    image_path = capture_camera_feed(camera_index=2)  # Start with 0
    if image_path:
        print(f"Image saved successfully: {image_path}")
    else:
        print("Failed to capture image")