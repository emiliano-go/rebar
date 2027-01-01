"""Tests for deterministic 3D mesh topology & physics verification."""
from __future__ import annotations

from organ.graph.mesh_physics import (
    check_manifold_watertight,
    check_overhangs,
    check_stability,
    verify_mesh_physics,
)
from organ.graph.turn_graph import TurnGraph

UNIT_CUBE_VERTICES = [
    (0.0, 0.0, 0.0),
    (1.0, 0.0, 0.0),
    (1.0, 1.0, 0.0),
    (0.0, 1.0, 0.0),
    (0.0, 0.0, 1.0),
    (1.0, 0.0, 1.0),
    (1.0, 1.0, 1.0),
    (0.0, 1.0, 1.0),
]

UNIT_CUBE_FACES = [
    # Bottom (z=0, outward normal -z)
    (0, 3, 2),
    (0, 2, 1),
    # Top (z=1, outward normal +z)
    (4, 5, 6),
    (4, 6, 7),
    # Front (y=0, outward normal -y)
    (0, 1, 5),
    (0, 5, 4),
    # Back (y=1, outward normal +y)
    (3, 7, 6),
    (3, 6, 2),
    # Left (x=0, outward normal -x)
    (0, 4, 7),
    (0, 7, 3),
    # Right (x=1, outward normal +x)
    (1, 2, 6),
    (1, 6, 5),
]


def test_valid_closed_unit_cube_passes_all():
    g = TurnGraph()
    ok, node_ids, report = verify_mesh_physics(UNIT_CUBE_VERTICES, UNIT_CUBE_FACES, g)
    assert ok is True
    assert report["manifold"]["ok"] is True
    assert report["manifold"]["watertight"] is True
    assert report["overhangs"]["ok"] is True
    assert report["overhangs"]["violations"] == []
    assert report["stability"]["ok"] is True
    cx, cy, cz = report["stability"]["center_of_mass"]
    assert abs(cx - 0.5) < 1e-6
    assert abs(cy - 0.5) < 1e-6
    assert abs(cz - 0.5) < 1e-6

    assert len(node_ids) == 1
    node = g.nodes()[node_ids[0]]
    assert node["kind"] == "evidence"
    assert node["data"]["status"] == "done"


def test_open_cube_fails_watertight():
    open_faces = UNIT_CUBE_FACES[:-2]  # remove right face
    m = check_manifold_watertight(open_faces)
    assert m["ok"] is False
    assert m["watertight"] is False
    assert len(m["boundary_edges"]) == 4

    g = TurnGraph()
    ok, node_ids, _ = verify_mesh_physics(UNIT_CUBE_VERTICES, open_faces, g)
    assert ok is False
    errors = [g.nodes()[nid]["data"]["error"] for nid in node_ids]
    assert "non_manifold" in errors
    assert all(g.nodes()[nid]["kind"] == "miss" for nid in node_ids)


def test_leaning_mesh_fails_stability_and_overhang():
    # Sheared cube: base [0,1]x[0,1] at z=0, top shifted +3.0 along x at z=1
    leaning_vertices = [
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        (1.0, 1.0, 0.0),
        (0.0, 1.0, 0.0),
        (3.0, 0.0, 1.0),
        (4.0, 0.0, 1.0),
        (4.0, 1.0, 1.0),
        (3.0, 1.0, 1.0),
    ]
    stab = check_stability(leaning_vertices, UNIT_CUBE_FACES)
    assert stab["ok"] is False
    assert stab["stable"] is False
    assert stab["center_of_mass"][0] > 1.5

    ovh = check_overhangs(leaning_vertices, UNIT_CUBE_FACES, max_overhang_deg=45.0)
    assert ovh["ok"] is False
    assert ovh["violation_count"] > 0

    g = TurnGraph()
    ok, node_ids, _ = verify_mesh_physics(leaning_vertices, UNIT_CUBE_FACES, g)
    assert ok is False
    errors = {g.nodes()[nid]["data"]["error"] for nid in node_ids}
    assert "unstable_center_of_mass" in errors
    assert "overhang_violation" in errors
