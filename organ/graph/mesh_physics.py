# Proven in proofs/RebarWriter.lean
"""Deterministic 3D mesh topology & physics verification (pure Python math)."""
from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from typing import Any

from organ.graph.turn_graph import TurnGraph

Point3 = tuple[float, float, float]
Point2 = tuple[float, float]
Face3 = tuple[int, int, int]


def _sub3(a: Point3, b: Point3) -> Point3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _cross3(a: Point3, b: Point3) -> Point3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _dot3(a: Point3, b: Point3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _norm3(a: Point3) -> float:
    return math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])


def _cross2(o: Point2, a: Point2, b: Point2) -> float:
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def _convex_hull_2d(points: Sequence[Point2]) -> list[Point2]:
    """Andrew's monotone chain 2D convex hull in counter-clockwise order."""
    unique = sorted(set((float(p[0]), float(p[1])) for p in points))
    if len(unique) <= 1:
        return unique

    lower: list[Point2] = []
    for p in unique:
        while len(lower) >= 2 and _cross2(lower[-2], lower[-1], p) <= 0.0:
            lower.pop()
        lower.append(p)

    upper: list[Point2] = []
    for p in reversed(unique):
        while len(upper) >= 2 and _cross2(upper[-2], upper[-1], p) <= 0.0:
            upper.pop()
        upper.append(p)

    return lower[:-1] + upper[:-1]


def _point_in_hull_2d(point: Point2, hull: Sequence[Point2], eps: float = 1e-9) -> bool:
    """Check whether a 2D point lies inside or on the boundary of a CCW convex hull."""
    n = len(hull)
    if n == 0:
        return False
    if n == 1:
        dx = point[0] - hull[0][0]
        dy = point[1] - hull[0][1]
        return (dx * dx + dy * dy) <= eps * eps
    if n == 2:
        a, b = hull[0], hull[1]
        if abs(_cross2(a, b, point)) > eps:
            return False
        min_x, max_x = min(a[0], b[0]) - eps, max(a[0], b[0]) + eps
        min_y, max_y = min(a[1], b[1]) - eps, max(a[1], b[1]) + eps
        return min_x <= point[0] <= max_x and min_y <= point[1] <= max_y

    for i in range(n):
        a = hull[i]
        b = hull[(i + 1) % n]
        if _cross2(a, b, point) < -eps:
            return False
    return True


def check_manifold_watertight(faces: Sequence[Face3]) -> dict[str, Any]:
    """Check that every undirected edge is shared by exactly 2 faces with opposite winding."""
    if not faces:
        return {
            "ok": False,
            "watertight": False,
            "manifold": False,
            "face_count": 0,
            "edge_count": 0,
            "boundary_edges": [],
            "non_manifold_edges": [],
            "winding_mismatch_edges": [],
            "degenerate_faces": [],
        }

    undirected_dirs: dict[tuple[int, int], list[tuple[int, int]]] = defaultdict(list)
    degenerate_faces: list[int] = []

    for idx, face in enumerate(faces):
        a, b, c = int(face[0]), int(face[1]), int(face[2])
        if a == b or b == c or c == a:
            degenerate_faces.append(idx)
            continue
        for u, v in ((a, b), (b, c), (c, a)):
            key = (u, v) if u < v else (v, u)
            undirected_dirs[key].append((u, v))

    boundary_edges: list[list[int]] = []
    non_manifold_edges: list[list[int]] = []
    winding_mismatch_edges: list[list[int]] = []

    for (lo, hi), dirs in undirected_dirs.items():
        count = len(dirs)
        if count == 1:
            boundary_edges.append([lo, hi])
        elif count > 2:
            non_manifold_edges.append([lo, hi])
        else:
            if dirs[0] == dirs[1]:
                winding_mismatch_edges.append([lo, hi])

    manifold = not degenerate_faces and not non_manifold_edges and not winding_mismatch_edges
    watertight = manifold and not boundary_edges
    return {
        "ok": watertight,
        "watertight": watertight,
        "manifold": manifold,
        "face_count": len(faces),
        "edge_count": len(undirected_dirs),
        "boundary_edges": boundary_edges,
        "non_manifold_edges": non_manifold_edges,
        "winding_mismatch_edges": winding_mismatch_edges,
        "degenerate_faces": degenerate_faces,
    }


def check_overhangs(
    vertices: Sequence[Point3],
    faces: Sequence[Face3],
    *,
    max_overhang_deg: float = 45.0,
) -> dict[str, Any]:
    """Compute face normals and flag downward-facing faces exceeding max_overhang_deg above z=min_z."""
    if not vertices or not faces:
        return {
            "ok": True,
            "max_overhang_deg": float(max_overhang_deg),
            "min_z": 0.0,
            "violation_count": 0,
            "violations": [],
        }

    min_z = min(float(v[2]) for v in vertices)
    plate_z = min_z + 1e-6
    violations: list[dict[str, Any]] = []

    for idx, (i0, i1, i2) in enumerate(faces):
        v0 = vertices[i0]
        v1 = vertices[i1]
        v2 = vertices[i2]
        if max(v0[2], v1[2], v2[2]) <= plate_z:
            continue

        normal = _cross3(_sub3(v1, v0), _sub3(v2, v0))
        length = _norm3(normal)
        if length <= 1e-12:
            continue

        nz_unit = normal[2] / length
        if nz_unit < -1e-9:
            sin_val = max(-1.0, min(1.0, -nz_unit))
            overhang_deg = math.degrees(math.asin(sin_val))
            if overhang_deg > max_overhang_deg + 1e-9:
                centroid_z = (v0[2] + v1[2] + v2[2]) / 3.0
                violations.append(
                    {
                        "face_index": idx,
                        "overhang_deg": round(overhang_deg, 4),
                        "centroid_z": round(centroid_z, 6),
                    }
                )

    return {
        "ok": len(violations) == 0,
        "max_overhang_deg": float(max_overhang_deg),
        "min_z": min_z,
        "violation_count": len(violations),
        "violations": violations,
    }


def check_stability(
    vertices: Sequence[Point3],
    faces: Sequence[Face3],
) -> dict[str, Any]:
    """Compute center of mass (cx, cy, cz) and check whether (cx, cy) lies within base support hull."""
    if not vertices:
        return {
            "ok": False,
            "stable": False,
            "center_of_mass": [0.0, 0.0, 0.0],
            "min_z": 0.0,
            "base_point_count": 0,
            "support_hull": [],
        }

    total_vol = 0.0
    wx = wy = wz = 0.0
    total_area = 0.0
    ax = ay = az = 0.0

    for i0, i1, i2 in faces:
        v0 = vertices[i0]
        v1 = vertices[i1]
        v2 = vertices[i2]

        signed_vol = _dot3(v0, _cross3(v1, v2)) / 6.0
        total_vol += signed_vol
        wx += signed_vol * (v0[0] + v1[0] + v2[0]) / 4.0
        wy += signed_vol * (v0[1] + v1[1] + v2[1]) / 4.0
        wz += signed_vol * (v0[2] + v1[2] + v2[2]) / 4.0

        area = 0.5 * _norm3(_cross3(_sub3(v1, v0), _sub3(v2, v0)))
        total_area += area
        ax += area * (v0[0] + v1[0] + v2[0]) / 3.0
        ay += area * (v0[1] + v1[1] + v2[1]) / 3.0
        az += area * (v0[2] + v1[2] + v2[2]) / 3.0

    if abs(total_vol) > 1e-12:
        cx, cy, cz = wx / total_vol, wy / total_vol, wz / total_vol
    elif total_area > 1e-12:
        cx, cy, cz = ax / total_area, ay / total_area, az / total_area
    else:
        n_verts = float(len(vertices))
        cx = sum(v[0] for v in vertices) / n_verts
        cy = sum(v[1] for v in vertices) / n_verts
        cz = sum(v[2] for v in vertices) / n_verts

    min_z = min(float(v[2]) for v in vertices)
    base_points: list[Point2] = [(float(v[0]), float(v[1])) for v in vertices if v[2] <= min_z + 1e-3]
    hull = _convex_hull_2d(base_points)
    stable = _point_in_hull_2d((cx, cy), hull)

    return {
        "ok": stable,
        "stable": stable,
        "center_of_mass": [cx, cy, cz],
        "min_z": min_z,
        "base_point_count": len(base_points),
        "support_hull": [[p[0], p[1]] for p in hull],
    }


def verify_mesh_physics(
    vertices: Sequence[Point3],
    faces: Sequence[Face3],
    graph: TurnGraph,
    *,
    max_overhang_deg: float = 45.0,
    for_: str = "",
    move: str = "mesh_physics",
) -> tuple[bool, list[str], dict[str, Any]]:
    """Run topology, overhang, and stability checks and commit miss/evidence nodes to TurnGraph."""
    manifold = check_manifold_watertight(faces)
    overhangs = check_overhangs(vertices, faces, max_overhang_deg=max_overhang_deg)
    stability = check_stability(vertices, faces)

    report: dict[str, Any] = {
        "manifold": manifold,
        "overhangs": overhangs,
        "stability": stability,
    }
    node_ids: list[str] = []

    if not manifold["ok"]:
        node_ids.append(
            graph.add(
                "miss",
                {"status": "error", "error": "non_manifold", "details": manifold},
                move=move,
                for_=for_,
            )
        )
    if not overhangs["ok"]:
        node_ids.append(
            graph.add(
                "miss",
                {"status": "error", "error": "overhang_violation", "details": overhangs},
                move=move,
                for_=for_,
            )
        )
    if not stability["ok"]:
        node_ids.append(
            graph.add(
                "miss",
                {"status": "error", "error": "unstable_center_of_mass", "details": stability},
                move=move,
                for_=for_,
            )
        )

    if node_ids:
        return False, node_ids, report

    ev_id = graph.add(
        "evidence",
        {"status": "done", "tool": "mesh_physics", "report": report},
        move=move,
        for_=for_,
    )
    node_ids.append(ev_id)
    return True, node_ids, report
