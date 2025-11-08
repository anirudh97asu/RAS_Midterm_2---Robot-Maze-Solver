# --- Config ---
from pydobot import Dobot
PORT = "/dev/ttyACM0"  # e.g. "COM3" on Windows or "/dev/ttyUSB0" on Linux

# "Normal" motion profile (not fast, not slow)
NORMAL_VELOCITY = 120.0     # mm/s
NORMAL_ACCELERATION = 120.0 # mm/s^2

Z_WORK    = 30.0


def connect_dobot(port: str = PORT, verbose: bool = False):
    """Return a connected pydobot2 Dobot instance."""
    device = Dobot(port=port, verbose=verbose)
    return device

def run_xy_path(dobot, robot_points, z: float, r: float):
    """
    Move along each (x, y) at constant z and r.
    Returns only after the robot notifies completion for each move.
    """
    # Set a normal speed/accel using the driver's API
    dobot.speed(NORMAL_VELOCITY, NORMAL_ACCELERATION)

    # Execute path; wait=True blocks until each command is executed
    for x, y in robot_points:
        dobot.move_to(x=float(x), y=float(y), z=float(z), r=float(r), wait=True)

# --- Example ---
# bot = connect_dobot()  # uses PORT
# print(robot_points[0], robot_points[-1])
# run_xy_path(bot, robot_points, z=25.0, r=0.0)
