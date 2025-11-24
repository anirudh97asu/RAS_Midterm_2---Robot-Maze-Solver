import cv2
import argparse
from pydobot import Dobot

HOME_X = 224.62
HOME_Y = -5
HOME_Z = 140
HOME_R = 2.95

DOBOT_PORT = "/dev/ttyACM0"

def connect_dobot():
    device = None
    try:
        device = Dobot(port=DOBOT_PORT)
    except Exception as e:
        print(f"Error connecting to Dobot: {e}")
    return device


def capture_camera_feed(camera_index=0, robot_field=False, debug=False):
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
    dobot_device = None
    while True:

        if robot_field:
            dobot_device = connect_dobot()
            idx = dobot_device.move_to(HOME_X, HOME_Y, HOME_Z, HOME_R)
            dobot_device.wait_for_cmd(idx) 
        
        
        if debug:

            ret, frame = cap.read()
        
            if not ret:
                print("Error: Could not read frame.")
                break

            # Display the frame so you can see it's working
            cv2.imshow('Camera Feed', frame)
            
            # Exit and save when 'q' is pressed
            if cv2.waitKey(1) & 0xFF == ord('q'):
                cv2.imwrite(image_path, frame)
                pose, joints = dobot_device.get_pose()
                print(f"Current Dobot Pose: {pose}")
                print(f"Frame saved to {image_path}")
                cv2.destroyAllWindows()
                break
            
        
        else:
            ret, frame = cap.read()
        
            if not ret:
                print("Error: Could not read frame.")
                break
            cv2.imwrite(image_path, frame)
            print(f"Frame saved to {image_path}")
            break

        if dobot_device:
            dobot_device.close()

    
    cap.release()
    return image_path

if __name__ == "__main__":
    # Create argument parser
    parser = argparse.ArgumentParser(description='Capture camera feed and save frame')
    parser.add_argument('--camera_index', type=int, default=0, 
                        help='Camera index (default: 0)')
    parser.add_argument('--robot_field', action='store_true', 
                        help='Robot field flag (default: False)')
    
    parser.add_argument("--debug", action='store_true')
    
    # Parse arguments
    args = parser.parse_args()
    
    print(f"Using camera index: {args.camera_index}")
    print(f"Robot field: {args.robot_field}")
    print("DEbug:", args.debug)

    
    # Capture image with specified camera index
    image_path = capture_camera_feed(camera_index=args.camera_index, debug=args.debug, robot_field=args.robot_field)
    
    if image_path:
        print(f"Image saved successfully: {image_path}")
    else:
        print("Failed to capture image")