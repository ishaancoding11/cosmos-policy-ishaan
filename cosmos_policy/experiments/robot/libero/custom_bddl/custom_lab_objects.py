"""Registers simple primitive-geometry lab equipment objects (beaker, test tube, pipette)
with LIBERO's object registry, so they can be referenced by category name (e.g. `- beaker`)
in the `:objects` block of a bddl file.

Importing this module is sufficient to register the objects: the `@register_object`
decorator inserts each class into `libero.libero.envs.base_object.OBJECTS_DICT` keyed by
the snake_case of the class name (`Beaker` -> "beaker", `TestTube` -> "test_tube",
`Pipette` -> "pipette").
"""

import os
import re

from robosuite.models.objects import MujocoXMLObject

from libero.libero.envs.base_object import register_object

_ASSETS_DIR = os.path.dirname(os.path.abspath(__file__))


class LabEquipmentObject(MujocoXMLObject):
    """Base class for the simple cylinder-primitive lab equipment assets in this directory."""

    def __init__(self, name, xml_name, joints=[dict(type="free", damping="0.0005")]):
        super().__init__(
            os.path.join(_ASSETS_DIR, f"{xml_name}.xml"),
            name=name,
            joints=joints,
            obj_type="all",
            duplicate_collision_geoms=False,
        )
        self.category_name = "_".join(re.sub(r"([A-Z0-9])", r" \1", self.__class__.__name__).split()).lower()
        self.rotation = (0, 0)
        self.rotation_axis = "x"
        self.object_properties = {"vis_site_names": {}}


@register_object
class Beaker(LabEquipmentObject):
    def __init__(self, name="beaker"):
        super().__init__(name, xml_name="beaker")


@register_object
class TestTube(LabEquipmentObject):
    def __init__(self, name="test_tube"):
        super().__init__(name, xml_name="test_tube")


@register_object
class Pipette(LabEquipmentObject):
    def __init__(self, name="pipette"):
        super().__init__(name, xml_name="pipette")
