"""XML helpers for world files."""

import xml.etree.ElementTree as ET

import pytest

from robotlab.simulation.gazebo.sdf import (
    add_inertial,
    box_inertia,
    fill,
    joined,
    pose_text,
)


def test_fill_adds_one_child_per_entry_in_order():
    parent = ET.Element("image")
    fill(parent, dict(width=640, height=480, format="R8G8B8"))
    assert [(c.tag, c.text) for c in parent] == [
        ("width", "640"),
        ("height", "480"),
        ("format", "R8G8B8"),
    ]


def test_vectors_and_poses_as_text():
    assert joined([1, 2.5, 3]) == "1 2.5 3"
    assert pose_text((1, 0.123456789, 0)) == "1 0.123457 0"


def test_box_inertia():
    # 12 kg box of 1 × 2 × 3 m: Ixx = 2² + 3², and so on.
    assert box_inertia(12.0, (1, 2, 3)) == pytest.approx([13.0, 10.0, 5.0])


def test_centre_of_mass_is_written_only_when_given():
    link = ET.Element("link")
    add_inertial(link, 2.0, (1, 2, 3))
    assert link.find("inertial/pose") is None
    assert link.findtext("inertial/inertia/izz") == "3"
    link = ET.Element("link")
    add_inertial(link, 2.0, (1, 2, 3), centre_m=(0.1, 0, 0))
    assert link.findtext("inertial/pose") == "0.1 0 0 0 0 0"
