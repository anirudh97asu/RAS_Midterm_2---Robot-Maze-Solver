# Robotic Maze Solver with Dobot Arm

An autonomous system that detects, solves, and physically navigates mazes using a Dobot robotic arm and computer vision.

## Overview

This project combines computer vision, path planning, and robotic control to:
1. Capture a maze image from a camera
2. Extract the maze structure and identify start/end points (colored circles)
3. Compute an optimal path using A* search
4. Transform pixel coordinates to real-world robot coordinates via homography
5. Command the Dobot arm to physically trace the solution path

## 🎬 Demo

https://github.com/user-attachments/assets/5f2fffa3-525d-492a-abcf-6656e2d118e6



> 📹 *Demo video coming soon — watch the Dobot arm autonomously detect, solve, and trace a maze in real time.*

## System Architecture

```
Camera Feed → Maze Detection → Path Planning → Homography → Robot Control
```

### Core Components

#### 1. **Vision & Detection** (`maze_extraction.py`)
- **Grounding DINO**: Zero-shot object detection for maze grid and colored circles
- **SAM (Segment Anything Model)**: Precise maze segmentation
- **Perspective Transform**: Corrects rotation and extracts axis-aligned maze region
- Handles both rotated and axis-aligned mazes automatically

#### 2. **AI Agent** (`gemini_agent.py`)
- Uses Google Gemini 2.5 Flash vision model
- Identifies colored circles (Red/Green) as start/end markers
- Returns structured JSON mapping of circle positions to colors

#### 3. **Path Planning** (`solve_maze.py`)
- A* search algorithm for optimal pathfinding
- Generates axis-aligned waypoints (horizontal/vertical movement only)
- Avoids obstacles and finds shortest valid path

#### 4. **Coordinate Transformation** (`homography_dobot.py`, `homography_standalone.py`)
- **ChArUco Board Calibration**: Uses 5×8 ChArUco pattern for accurate calibration
- **Homography Matrix**: Maps image pixels → robot workspace coordinates
- Cached calibration for efficiency (stored as `homography_matrix.pkl`)

#### 5. **Robot Control** (`run_maze_simulation_final.py`)
- Dobot arm interface via PyDobot
- Smooth trajectory execution with velocity/acceleration control
- Safety features (home position, Z-travel height)

#### 6. **Camera Interface** (`opencam.py`)
- Live camera feed capture (640×480 resolution)
- Optional robot field positioning for consistent viewpoint
- Debug mode for manual capture with preview

## Installation

### Dependencies

```bash
pip install opencv-python numpy torch transformers ultralytics
pip install google-generativeai pillow pyserial pydobot python-dotenv
```

### Hardware Requirements
- Dobot Magician robotic arm
- USB camera (webcam)
- ChArUco calibration board (5×8, 30mm squares, 24mm markers)

### Environment Setup

Create a `.env` file:
```
GEMINI_API_KEY=your_gemini_api_key_here
```

## Usage

### Quick Start

```bash
python run_maze_simulation_final.py
```

**Interactive Prompts:**
1. Choose start/end points: `1` (Green→Red) or `2` (Red→Green)
2. System captures image, detects maze, solves path, and moves robot

### Camera Calibration

First-time setup requires ChArUco board calibration:

```bash
# 1. Capture calibration image
python opencam.py --camera_index 0 --robot_field --debug

# 2. Verify ChArUco detection
python charuco_markers.py

# 3. Compute homography
python homography_standalone.py
```

This creates `homography_matrix.pkl` for pixel→robot coordinate mapping.

### Manual Camera Capture

```bash
# With robot positioning
python opencam.py --camera_index 0 --robot_field --debug

# Static capture
python opencam.py --camera_index 0
```

### Testing Components

```bash
# Test Dobot connection
python pydobot_port.py

# Test maze detection
python maze_extraction.py

# Test Gemini vision API
python gemini_agent.py
```

## Configuration

### Robot Parameters (`run_maze_simulation_final.py`)

```python
HOME_X = 224.62          # Home position (mm)
HOME_Y = -5.0
HOME_Z = 140.0
HOME_R = 2.95            # Rotation (degrees)

Z_WORK = -35.0           # Working height (mm)
NORMAL_VELOCITY = 120.0  # mm/s
NORMAL_ACCELERATION = 120.0  # mm/s²
```

### Detection Thresholds (`maze_extraction.py`)

```python
threshold = 0.25         # Grounding DINO confidence
text_threshold = 0.2     # Text matching threshold
```

### Path Planning (`solve_maze.py`)

```python
step_size = 15           # Keypoint sampling interval (pixels)
```

## Output Files

| File | Description |
|------|-------------|
| `maze.png` | Extracted and warped maze image |
| `bboxes_drawn.png` | Maze with detected circle bounding boxes |
| `maze_solved_path_overlayed_original.png` | Solution path on original image |
| `maze_solved_with_robot_coords.png` | Path with robot coordinates annotated |
| `maze_extraction.pkl` | Serialized detection results |
| `homography_matrix.pkl` | Cached calibration matrix |
| `robot_pts.txt` | Robot waypoint coordinates |

## Algorithm Details

### Maze Detection Pipeline

1. **Object Detection**: Grounding DINO locates "maze grid" and "colored circles"
2. **Segmentation**: SAM generates precise mask of maze region
3. **Rotation Correction**: 
   - Computes minimum area rectangle
   - Applies perspective transform if rotation > 5°
   - Otherwise uses simple crop (faster)
4. **Circle Mapping**: Transforms circle bounding boxes to warped coordinates

### Path Planning

1. **Grid Construction**: Converts image to binary occupancy grid
2. **A\* Search**: Finds optimal path avoiding obstacles
3. **Waypoint Sampling**: Reduces dense pixel path to keypoints
4. **Axis-Alignment**: Forces horizontal/vertical robot movements only

### Coordinate Transformation

```
Pixel Coords (y,x) → Swap to (x,y) → Apply Homography → Robot Coords (X,Y)
```

**ChArUco Corners Used:**
- ID 3 (Top-Left)
- ID 27 (Top-Right)  
- ID 24 (Bottom-Right)
- ID 0 (Bottom-Left)

Mapped to manually measured Dobot workspace coordinates.

## Troubleshooting

### Dobot Connection Issues

```bash
# Check permissions
sudo chmod 666 /dev/ttyACM0

# Add user to dialout group
sudo usermod -a -G dialout $USER
# Then logout and login again

# Find correct port
python pydobot_port.py
```

### Camera Not Found

```bash
# List available cameras
v4l2-ctl --list-devices  # Linux
python opencam.py  # Will show available indices
```

### Poor Maze Detection

- Ensure good lighting (no shadows)
- Position camera perpendicular to maze
- Use high-contrast maze (black walls, white paths)
- Adjust `threshold` values in `maze_extraction.py`

### Calibration Drift

- Recalibrate homography if robot movements are inaccurate
- Ensure ChArUco board is flat and fully visible
- Delete `homography_matrix.pkl` to force recalibration

## Safety Notes

⚠️ **Robot Safety:**
- Always supervise robot operation
- Keep workspace clear of obstacles
- Emergency stop: Unplug Dobot immediately if needed
- Default Z-travel height (60mm) prevents collisions during moves

## Project Structure

```
├── run_maze_simulation_final.py    # Main orchestration script
├── agentic_module/
│   └── gemini_agent.py             # Gemini vision API interface
├── maze_extraction/
│   └── maze_extraction.py          # Object detection & segmentation
├── path_planning/
│   └── solve_maze.py               # A* pathfinding
├── dobot_movement/
│   ├── homography_dobot.py         # Coordinate transformation
│   ├── homography_standalone.py    # Calibration script
│   └── pydobot_port.py             # Dobot connection utilities
├── opencv_module/
│   ├── opencam.py                  # Camera capture
│   └── charuco_markers.py          # ChArUco detection
└── models/
    └── sam2_b.pt                   # SAM model weights
```

## Credits

**Models Used:**
- [Grounding DINO](https://github.com/IDEA-Research/GroundingDINO) - Zero-shot object detection
- [SAM](https://github.com/facebookresearch/segment-anything) - Image segmentation
- [Gemini 2.5 Flash](https://deepmind.google/technologies/gemini/) - Vision language model

**Libraries:**
- OpenCV - Computer vision
- PyDobot - Robot control
- Ultralytics - SAM integration
- Transformers - Grounding DINO

## License

[Specify your license here]

## Future Enhancements

- [ ] Real-time path visualization on camera feed
- [ ] Support for multiple maze solutions
- [ ] Obstacle avoidance during execution
- [ ] Web interface for remote operation
- [ ] Dynamic replanning if obstacles detected
