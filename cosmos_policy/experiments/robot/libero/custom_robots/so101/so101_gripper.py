"""SO-101's single-jaw gripper as a real robosuite GripperModel.

The jaw (moving_jaw_so101_v1, joint "gripper") is physically part of the SO-101 arm's own
kinematic chain in the original hardware/URDF, but robosuite only gives a robot a dedicated
open/close action dimension for joints that live in a separate GripperModel merged onto the
arm's eef body (see manipulator.py's grip_action -- it scales gripper_action into
gripper.actuators' ctrlrange, entirely separate from the arm's OSC_POSE-controlled joints).
So gripper.xml pulls the jaw body/joint/actuator out of robot.xml into their own file, and
this class wraps it the same way PandaGripper wraps panda_gripper.xml.

Unlike Panda's two mirrored fingers, SO-101 has one jaw closing against a fixed surface
that's still part of the arm body (robot.xml's "gripper" body geoms) -- so there's a single
actuator and format_action is a plain passthrough (grip_action's bias/weight rescaling
already maps the [-1, 1] input into the jaw's real ctrlrange).
"""

import os

import numpy as np
from robosuite.models.grippers.gripper_model import GripperModel

_SO101_DIR = os.path.dirname(os.path.abspath(__file__))


class SO101Gripper(GripperModel):
    """SO-101's integrated single-jaw gripper."""

    def __init__(self, idn=0):
        super().__init__(os.path.join(_SO101_DIR, "gripper.xml"), idn=idn)

    def format_action(self, action):
        assert len(action) == self.dof
        return action

    @property
    def init_qpos(self):
        # Half-open, matching the jaw's previous default when it was baked into robot.xml.
        return np.array([0.5])

    @property
    def speed(self):
        return 0.02

    @property
    def dof(self):
        return 1

    @property
    def _important_geoms(self):
        # SO-101 has one moving jaw closing against a fixed surface that's part of the arm
        # body (not this gripper model), so there's no real "left/right finger" pair to
        # report here -- left_finger points at the actual jaw, right_finger is left empty
        # rather than pointing at an unrelated arm geom.
        return {
            "left_finger": ["moving_jaw_collision"],
            "right_finger": [],
            "left_fingerpad": ["moving_jaw_collision"],
            "right_fingerpad": [],
        }


# GRIPPER_MAPPING (robosuite.models.grippers) is a hand-maintained dict, same situation as
# ROBOT_CLASS_MAPPING in so101_robot.py -- gripper_factory looks up gripper classes there,
# not through any auto-registration mechanism.
from robosuite.models.grippers import GRIPPER_MAPPING  # noqa: E402

GRIPPER_MAPPING["SO101Gripper"] = SO101Gripper
