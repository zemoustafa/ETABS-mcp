"""Deterministic section mapper for matching CAD dimensions to ETABS sections.

Helper module imported by `cad_import.py` — does NOT expose MCP tools directly
and does not need to be registered in `server.py`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any


def _dim_close(a: float, b: float, tol: float) -> bool:
    return math.isclose(a, b, abs_tol=tol)


def _match_column_section(
    width: float,
    depth: float,
    available_columns: list[dict[str, Any]],
    tol: float,
) -> dict[str, Any] | None:
    """Match a column (width, depth) against available ETABS rectangular sections.

    Checks both (width, depth) and rotated (depth, width) orientations.
    Each item in `available_columns` should have: {"name": str, "width": float, "depth": float}.
    """
    if width <= 0 or depth <= 0:
        return None
    for sec in available_columns:
        sw = float(sec.get("width", 0.0) or 0.0)
        sd = float(sec.get("depth", 0.0) or 0.0)
        if (_dim_close(width, sw, tol) and _dim_close(depth, sd, tol)) or (
            _dim_close(width, sd, tol) and _dim_close(depth, sw, tol)
        ):
            return sec
    return None


def _match_thickness_section(
    thickness: float | None,
    available_areas: list[dict[str, Any]],
    tol: float,
) -> dict[str, Any] | None:
    """Match a wall or slab thickness against available ETABS area sections.

    Each item in `available_areas` should have: {"name": str, "thickness": float}.
    """
    if thickness is None or thickness <= 0:
        return None
    for sec in available_areas:
        st = float(sec.get("thickness", 0.0) or 0.0)
        if _dim_close(thickness, st, tol):
            return sec
    return None


def map_floor_sections(
    columns: list[dict[str, Any]],
    walls: list[dict[str, Any]],
    slabs: list[dict[str, Any]],
    available_sections: dict[str, list[dict[str, Any]]] | None = None,
    *,
    tolerance: float = 0.02,
    default_column_prop: str = "Default",
    default_wall_prop: str = "Default",
    default_slab_prop: str = "Default",
) -> dict[str, Any]:
    """Map extracted floor elements to ETABS section names within `tolerance`.

    Args:
        columns: Prepared column dicts (expects `width`, `depth`).
        walls: Prepared wall centerline dicts (expects `thickness`).
        slabs: Prepared slab dicts (optional `thickness`).
        available_sections: Optional dict with keys `"columns"`, `"walls"`, `"slabs"`:
            - columns: `[{"name": "C700x180", "width": 0.7, "depth": 0.18}, ...]`
            - walls:   `[{"name": "W200", "thickness": 0.2}, ...]`
            - slabs:   `[{"name": "S200", "thickness": 0.2}, ...]`
        tolerance: Matching tolerance in the same length units as the inputs (default `0.02` m).
        default_column_prop: Fallback section name when no column match is found.
        default_wall_prop: Fallback section name when no wall match is found.
        default_slab_prop: Fallback section name when no slab match is found.

    Returns:
        Dict containing:
        - `mapped_counts`: number of matched vs fallback elements per category
        - `assignments`: per-element resolved section name (`column_props`, `wall_props`, `slab_props`)
        - `unmapped_sections`: compact deduplicated list of unmatched sizes for Claude
    """
    catalog = available_sections or {}
    col_catalog = catalog.get("columns", [])
    wall_catalog = catalog.get("walls", [])
    slab_catalog = catalog.get("slabs", [])

    column_props: list[str] = []
    wall_props: list[str] = []
    slab_props: list[str] = []

    unmapped_cols: dict[tuple[float, float], int] = {}
    unmapped_walls: dict[float, int] = {}
    unmapped_slabs: dict[float | None, int] = {}

    col_matched = 0
    for col in columns:
        w = round(float(col.get("width", 0.0) or 0.0), 4)
        d = round(float(col.get("depth", 0.0) or 0.0), 4)
        hit = _match_column_section(w, d, col_catalog, tolerance)
        if hit:
            column_props.append(str(hit["name"]))
            col_matched += 1
        else:
            column_props.append(default_column_prop)
            key = (max(w, d), min(w, d))
            unmapped_cols[key] = unmapped_cols.get(key, 0) + 1

    wall_matched = 0
    for wall in walls:
        t_raw = wall.get("thickness")
        t = round(float(t_raw), 4) if t_raw is not None else None
        hit = _match_thickness_section(t, wall_catalog, tolerance)
        if hit:
            wall_props.append(str(hit["name"]))
            wall_matched += 1
        else:
            wall_props.append(default_wall_prop)
            if t is not None:
                unmapped_walls[t] = unmapped_walls.get(t, 0) + 1

    slab_matched = 0
    for slab in slabs:
        t_raw = slab.get("thickness")
        t = round(float(t_raw), 4) if t_raw is not None else None
        hit = _match_thickness_section(t, slab_catalog, tolerance)
        if hit:
            slab_props.append(str(hit["name"]))
            slab_matched += 1
        else:
            slab_props.append(default_slab_prop)
            unmapped_slabs[t] = unmapped_slabs.get(t, 0) + 1

    unmapped_sections = {
        "columns": [
            {"width": k[0], "depth": k[1], "count": count}
            for k, count in sorted(unmapped_cols.items())
        ],
        "walls": [
            {"thickness": k, "count": count}
            for k, count in sorted(unmapped_walls.items())
        ],
        "slabs": [
            {"thickness": k, "count": count}
            for k, count in unmapped_slabs.items()
        ],
    }

    return {
        "tolerance": tolerance,
        "mapped_counts": {
            "columns": {"matched": col_matched, "unmatched": len(columns) - col_matched},
            "walls": {"matched": wall_matched, "unmatched": len(walls) - wall_matched},
            "slabs": {"matched": slab_matched, "unmatched": len(slabs) - slab_matched},
        },
        "assignments": {
            "column_props": column_props,
            "wall_props": wall_props,
            "slab_props": slab_props,
        },
        "unmapped_sections": unmapped_sections,
    }


def write_mapping_report(report_data: dict[str, Any], report_path: str | Path) -> str:
    """Write the full dry-run / section-mapping report to disk so MCP output stays small."""
    path = Path(report_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report_data, indent=2, default=str), encoding="utf-8")
    return str(path)
