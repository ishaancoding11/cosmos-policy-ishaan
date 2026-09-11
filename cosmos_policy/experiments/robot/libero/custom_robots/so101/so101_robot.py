"""Registers the SO-101 arm (LeRobot SO-ARM101) as a robosuite robot, for use in place
of the default Franka Panda in LIBERO bddl scenes.

Just importing this module is enough to register the `SO101` class: robosuite's
`RobotModelMeta` metaclass auto-registers every `ManipulatorModel` subclass by its
class name the moment the class is defined (mirrors how `@register_object` works for
LIBERO objects, except here it's automatic rather than an explicit decorator).

SO-101 is a 5-DOF hobbyist arm. Its single-jaw gripper is physically part of the same
kinematic chain in the original hardware/URDF, but is split out into its own gripper.xml /
`SO101Gripper` (see so101_gripper.py) so it gets a real robosuite GripperModel and a
dedicated open/close action dimension, the same way Panda's two-finger gripper does --
`_eef_name` points at SO-101's own "gripper" body (where `SO101Gripper` merges on) instead
of the default "right_hand".

Note: SO-101 has only 5 arm joints, versus Panda's 7. It is kinematically underactuated for
full 6-DOF Cartesian pose control (OSC_POSE) -- some end-effector orientations reachable by
Panda are simply not reachable here, regardless of controller tuning. This is expected and
is not a bug.
"""

import os

import numpy as np
from robosuite.models.robots.manipulators.manipulator_model import ManipulatorModel

import cosmos_policy.experiments.robot.libero.custom_robots.so101.so101_gripper  # noqa: F401

_SO101_DIR = os.path.dirname(os.path.abspath(__file__))


class SO101(ManipulatorModel):
    """SO-101 low-cost 5-DOF arm (LeRobot SO-ARM101) with an integrated single-jaw gripper."""

    def __init__(self, idn=0):
        super().__init__(os.path.join(_SO101_DIR, "robot.xml"), idn=idn)

    @property
    def default_mount(self):
        # NullMount is keyed by None (not its class name string) in robosuite's
        # MOUNT_MAPPING dict.
        return None

    @property
    def default_gripper(self):
        return "SO101Gripper"

    @property
    def default_controller_config(self):
        # Placeholder -- LIBERO's env wrapper always loads its own OSC_POSE config
        # regardless of this value, so this only matters for raw robosuite usage.
        return "default_panda"

    @property
    def init_qpos(self):
        # 5 arm joints near their neutral/middle position. The gripper's own init_qpos
        # (SO101Gripper.init_qpos, half-open) is applied separately by single_arm.py.
        return np.array([0.0, 0.0, 0.0, 0.0, 0.0])

    @property
    def base_xpos_offset(self):
        # "empty" is what LIBERO's floor domain (Libero_Floor_Manipulation, e.g. libero_object
        # tasks) actually uses -- a fixed offset, not scaled by table/workspace size. Panda's
        # value (-0.6) put the base ~0.5-0.65m from libero_object's soup/basket, well outside
        # SO-101's real ~0.3m reach (_horizontal_radius below), so nothing was ever reachable.
        # -0.15 was picked by sweeping candidates against a Jacobian IK solve for the soup and
        # basket positions in libero_object task 0 and keeping the one with the largest margin
        # on both sides (converged to <2mm error from -0.25 through -0.10).
        # "bins"/"table" are untouched (copied from Panda) since no floor-domain SO-101 task
        # exercises them yet -- would need the same empirical check before trusting them.
        return {
            "bins": (-0.5, -0.1, 0),
            "empty": (-0.15, 0, 0),
            "table": lambda table_length: (-0.16 - table_length / 2, 0, 0),
        }

    @property
    def top_offset(self):
        return np.array((0, 0, 1.0))

    @property
    def _horizontal_radius(self):
        return 0.3

    @property
    def _eef_name(self):
        return "gripper"

    @property
    def arm_type(self):
        return "single"


class OnTheGroundSO101(SO101):
    """Identical to SO101 -- LIBERO's floor-domain problem classes (e.g.
    libero_floor_manipulation.py) automatically rewrite whatever `robots=[...]` name
    was requested by prefixing it with "OnTheGround" (mirroring LIBERO's own
    OnTheGroundPanda), so this name has to exist for `robots=["SO101"]` to resolve
    inside a LIBERO_Floor_Manipulation bddl scene. Both variants already use
    default_mount=None (no pedestal), which is what "on the ground" means here.
    """


# ROBOT_CLASS_MAPPING (robosuite.robots) is a hand-maintained dict, not populated by
# RobotModelMeta's auto-registration -- environments look up a robot's wrapper class
# (SingleArm/Bimanual) there, so an unlisted robot name fails _check_robot_configuration
# with a KeyError even though RobotModelMeta already registered the model class itself.
from robosuite.robots import ROBOT_CLASS_MAPPING, SingleArm  # noqa: E402

ROBOT_CLASS_MAPPING["SO101"] = SingleArm
ROBOT_CLASS_MAPPING["OnTheGroundSO101"] = SingleArm
