# Robotic Maze Solver System

A comprehensive robotic system that uses computer vision, AI-powered maze analysis, and robotic arm control to autonomously solve physical mazes. The system captures maze images, extracts maze structure, plans optimal paths, and executes the solution using a Dobot robotic arm.

## System Overview

This project integrates multiple technologies to create an end-to-end maze-solving robot:

- **Computer Vision**: Captures and processes maze images from camera feed
- **AI-Powered Analysis**: Uses Gemini Vision API to identify start/end positions
- **Maze Extraction**: Employs GroundingDINO and SAM2 for precise maze detection and segmentation
- **Path Planning**: Implements A* search algorithm for optimal pathfinding
- **Robot Control**: Controls Dobot robotic arm to physically trace the solution path

## Features

- **Automated Maze Detection**: Detects maze grids and colored circle markers (red/green) automatically
- **Perspective Correction**: Handles rotated and skewed maze images with automatic alignment
- **Intelligent Path Planning**: Generates axis-aligned paths optimized for robotic execution
- **Real-time Camera Integration**: Captures maze images directly from connected camera
- **Homography Transformation**: Converts pixel coordinates to robot workspace coordinates
- **Flexible Start/End Selection**: User-selectable maze entry and exit points

## System Architecture

### Core Components

1. **Main Orchestrator** (`main.py`)
   - Coordinates the entire pipeline
   - Manages Dobot robot connection and movement
   - Handles user input and workflow control

2. **Maze Extraction Module** (`maze_extraction.py`)
   - Uses GroundingDINO for object detection
   - Applies SAM2 (Segment Anything Model) for precise segmentation
   - Performs perspective transformation and rotation correction
   - Extracts and transforms colored circle bounding boxes

3. **Camera Module** (`opencv_module.opencam`)
   - Captures images from specified camera index
   - Stores frames for processing

4. **AI Agent** (`agentic_module.gemini_agent`)
   - Interfaces with Gemini Vision API
   - Identifies start/end positions based on colored circles

5. **Path Planning** (`path_planning.solve_maze`)
   - Implements A* search algorithm
   - Generates optimal maze solution paths

6. **Robot Control** (`dobot_movement`)
   - Manages Dobot robotic arm communication
   - Performs homography transformations
   - Executes path trajectories

## Technical Specifications

### Hardware Requirements

- **Robot**: Dobot Magician robotic arm
- **Camera**: USB camera (configurable index)
- **Connection**: Serial port `/dev/ttyACM0` (configurable)

### Software Dependencies

```
- opencv-python (cv2)
- numpy
- torch
- ultralytics (SAM)
- transformers (GroundingDINO)
- pydobot
- pyserial
- Google Gemini API
```

### Robot Configuration

**Home Position**:
- X: 224.62 mm
- Y: -11.58 mm
- Z: 88.30 mm
- R: 2.95°

**Camera Position**:
- X: 230.38 mm
- Y: -10.10 mm
- Z: 40.20 mm
- R: -5.67°

**Working Parameters**:
- Velocity: 120.0 mm/s
- Acceleration: 120.0 mm/s²
- Working Z-height: -25.0 mm

## Installation

1. Clone the repository and install dependencies:
```bash
pip install opencv-python numpy torch ultralytics transformers pyserial
```

2. Download required models:
   - SAM2 model: `sam2_b.pt` (place in `models/` directory)
   - GroundingDINO: Automatically loaded from HuggingFace

3. Configure Dobot connection:
   - Update `DOBOT_PORT` in `main.py` if needed
   - Ensure proper serial permissions

4. Set up Gemini API credentials:
   - Configure API key in `agentic_module/gemini_agent.py`

## Usage

### Basic Operation

Run the main simulation:

```python
python main.py
```

The system will prompt:
```
What is the grid starting and ending points that you want to choose? 
1 for Green and 2 for Red:
```

**Input Options**:
- `1`: Start at Green circle, end at Red circle
- `2`: Start at Red circle, end at Green circle

### Advanced Configuration

Customize the run parameters:

```python
run_simulation(
    home_position=True,   # Move robot to home before starting
    camera_feed=True,     # Capture from camera (False to use static image)
    camera_index=2        # Camera device index
)
```

### Static Image Processing

To process a pre-captured image, set `camera_feed=False` and update the image path:

```python
image_path = "/path/to/your/maze/image.png"
```

## Processing Pipeline

### 1. Image Acquisition
- Robot moves to camera position
- Captures maze image
- Returns to home position

### 2. Maze Detection
- GroundingDINO detects maze grid and colored circles
- SAM2 segments the maze region
- Extracts precise bounding boxes

### 3. Perspective Correction
- Detects if maze requires rotation (threshold: 5°)
- Applies perspective transformation for rotated mazes
- Uses simple cropping for axis-aligned mazes
- Transforms circle bounding boxes to corrected coordinates

### 4. Start/End Identification
- Gemini Vision API analyzes the warped maze
- Matches each colored circle to its bounding box
- Returns JSON mapping: `{"Red": "Bbox_1", "Green": "Bbox_2"}`

### 5. Path Planning
- A* algorithm computes optimal path from start to end
- Generates pixel coordinates for entire path
- Applies 10-pixel delta from circle centers for safety

### 6. Path Optimization
- Creates axis-aligned keypoints (step size: 30 pixels)
- Forces horizontal/vertical movements only (no diagonals)
- Ensures smooth robot motion

### 7. Coordinate Transformation
- Converts pixel path back to original image space
- Applies inverse perspective transformation
- Adjusts for crop offsets

### 8. Homography Mapping
- Transforms image coordinates to robot workspace
- Generates robot trajectory points

### 9. Robot Execution
- Moves Dobot through calculated waypoints
- Traces complete maze solution
- Returns to home position

## Maze Extraction Details

### Detection Models

**GroundingDINO**:
- Model: `IDEA-Research/grounding-dino-tiny`
- Detection threshold: 0.25
- Text threshold: 0.2
- Prompts: "maze grid detection", "circles coloured"

**SAM2**:
- Model: `sam2_b.pt`
- Provides pixel-perfect segmentation masks
- Handles complex maze boundaries

### Transformation Logic

**Rotation Detection**:
```python
ROTATION_THRESHOLD = 5.0°  # Degrees
needs_rotation = not (abs(angle) < 5.0 or abs(angle + 90) < 5.0)
```

**No Rotation Path**:
- Uses `cv2.boundingRect()` for axis-aligned crop
- Simple translation transformation: `(x - x_offset, y - y_offset)`

**Rotation Path**:
- Orders corner points: [top-left, top-right, bottom-right, bottom-left]
- Computes perspective transform matrix
- Applies `cv2.warpPerspective()`
- Transforms all circle bounding boxes accordingly

### Bounding Box Validation

Circles are validated to ensure they're inside the maze mask:
```python
def is_box_inside_mask(bbox, mask):
    mask_region = mask[y1:y2, x1:x2]
    return np.all(mask_region)
```

## Path Planning Details

### Axis-Aligned Keypoint Generation

The system creates robot-friendly paths by:
1. Sampling at 30-pixel intervals
2. Moving in dominant direction first (horizontal or vertical)
3. Adding intermediate points for direction changes
4. Ensuring the final point matches the end coordinate

### Visualization

Paths are visualized with:
- **Blue circles**: Keypoint markers
- **Red lines**: Path segments
- Output saved to: `maze_solved_path_overlayed_original.png`

## Output Files

- `maze.png`: Warped and corrected maze image
- `bboxes_drawn.png`: Maze with detected circle bounding boxes
- `maze_solved_path_overlayed_original.png`: Original image with solution path
- `maze_extraction.pkl`: Serialized extraction results

## Error Handling

- **Robot Connection**: Graceful fallback if Dobot connection fails
- **Wait Mechanism**: Ensures command completion before next movement
- **GPU Memory**: Automatic CUDA cache clearing after model inference
- **Missing Contours**: Validates mask extraction success

## Customization

### Adjust Detection Sensitivity

In `MazeExtraction.__init__()`:
```python
self.threshold = 0.25        # Object detection confidence
self.text_threshold = 0.2    # Text matching confidence
```

### Modify Path Smoothing

In `create_axis_aligned_keypoints()`:
```python
step_size = 30  # Increase for fewer keypoints, decrease for finer control
```

### Change Robot Speed

In `main.py`:
```python
NORMAL_VELOCITY = 120.0      # mm/s
NORMAL_ACCELERATION = 120.0  # mm/s²
```

## Troubleshooting

**Issue**: Robot doesn't move
- Check serial port connection (`DOBOT_PORT`)
- Verify robot is powered and initialized
- Ensure proper USB permissions

**Issue**: Poor maze detection
- Improve lighting conditions
- Ensure maze has clear borders
- Adjust detection thresholds

**Issue**: Incorrect start/end identification
- Verify colored circles are clearly visible
- Check circle colors are distinctly red and green
- Examine Gemini API response in console

**Issue**: Path goes outside maze
- Verify mask extraction quality (`bboxes_drawn.png`)
- Check transformation matrix computation
- Adjust `delta` parameter for circle offset

## Future Enhancements

- Support for multiple maze sizes
- Dynamic obstacle avoidance
- Real-time path adjustment
- Support for additional marker colors
- Multi-robot coordination
- Web-based control interface

## License

[Specify your license here]

## Contributors

[Add contributor information]

## Acknowledgments

- Ultralytics for SAM2 implementation
- IDEA Research for GroundingDINO
- Google for Gemini Vision API
- Dobot for robotic arm SDK