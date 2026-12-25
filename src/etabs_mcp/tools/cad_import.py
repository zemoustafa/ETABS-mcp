"""
CAD Import tools — extract DXF floor geometry and/or import pre-extracted JSON into ETABS.

Tools:
  - etabs_import_floor_json
  - etabs_import_dxf_floor
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from mcp.server.fastmcp import FastMCP

from etabs_mcp.tools.section_mapper import map_floor_sections, write_mapping_report
from etabs_mcp.com_ret import unpack_ret
from etabs_mcp.etabs_connection import get_connection
from etabs_mcp.helpers import (
    UNITS,
    check_ret,
    error_response,
    success_response,
    to_com_array,
)

try:
    import ezdxf
    from ezdxf.path import make_path
except ImportError:  # pragma: no cover - optional DXF dependency
    ezdxf = None
    make_path = None

# Map DXF unit codes ($INSUNITS) to meters; 4 = mm (common for metric/AU plans).
INSUNITS_TO_METERS: dict[int, float] = {
    1: 0.0254,   # inches
    2: 0.3048,   # feet
    4: 0.001,    # millimeters
    5: 0.01,     # centimeters
    6: 1.0,      # meters
}

DEFAULT_LAYERS = {
    "columns": {"S-COLS", "A-COLS", "COLS", "COLUMN"},
    "walls": {"S-WALL", "A-WALL", "WALLS", "WALL"},
    "slabs": {"S-SLAB", "A-SLAB", "A-FLOR", "SLABS", "SLAB"},
}


def _get_unit_scale_to_meters(doc: Any) -> float:
    code = int(doc.header.get("$INSUNITS", 4) or 4)
    return INSUNITS_TO_METERS.get(code, 0.001)


def _iter_modelspace_geometry(msp: Any):
    """Yield (entity, effective_layer) expanding INSERT blocks into virtual entities."""
    for entity in msp:
        etype = entity.dxftype()
        if etype == "INSERT":
            parent_layer = entity.dxf.layer
            for v_ent in entity.virtual_entities():
                v_layer = parent_layer if v_ent.dxf.layer == "0" else v_ent.dxf.layer
                yield v_ent, v_layer
        else:
            yield entity, entity.dxf.layer


def _sample_points_2d(entity: Any, distance: float = 50.0) -> list[tuple[float, float]]:
    """Flatten curves/polylines/hatches into 2D vertices in entity/virtual coordinates."""
    etype = entity.dxftype()
    if etype == "LINE":
        s, e = entity.dxf.start, entity.dxf.end
        return [(float(s.x), float(s.y)), (float(e.x), float(e.y))]

    if etype == "LWPOLYLINE":
        pts = [(float(x), float(y)) for x, y, *_ in entity.get_points()]
        if entity.closed and len(pts) > 1 and pts[0] != pts[-1]:
            pts.append(pts[0])
        return pts

    if make_path is None:
        return []

    try:
        path = make_path(entity)
        vertices = list(path.flattening(distance=distance))
        return [(float(v.x), float(v.y)) for v in vertices]
    except Exception:
        return []


def _polygon_area_and_centroid(pts: list[tuple[float, float]]) -> tuple[float, tuple[float, float]]:
    """Shoelace signed area and centroid for a 2D ring."""
    if len(pts) < 3:
        return 0.0, (0.0, 0.0)
    ring = pts if pts[0] == pts[-1] else pts + [pts[0]]
    area2 = 0.0
    cx6 = 0.0
    cy6 = 0.0
    for (x1, y1), (x2, y2) in zip(ring[:-1], ring[1:]):
        cross = x1 * y2 - x2 * y1
        area2 += cross
        cx6 += (x1 + x2) * cross
        cy6 += (y1 + y2) * cross
    if abs(area2) < 1e-9:
        xs = [p[0] for p in ring[:-1]]
        ys = [p[1] for p in ring[:-1]]
        return 0.0, (sum(xs) / len(xs), sum(ys) / len(ys))
    area = 0.5 * area2
    return area, (cx6 / (3.0 * area2), cy6 / (3.0 * area2))


def _oriented_box_metrics(pts: list[tuple[float, float]]) -> dict[str, float]:
    """Axis-aligned bbox plus PCA-based width/length/angle estimate for columns."""
    ring = pts[:-1] if len(pts) > 1 and pts[0] == pts[-1] else pts
    xs = [p[0] for p in ring]
    ys = [p[1] for p in ring]
    bbox_w = max(xs) - min(xs)
    bbox_d = max(ys) - min(ys)

    if len(ring) < 3:
        return {"bbox_width": bbox_w, "bbox_depth": bbox_d, "width": bbox_w, "depth": bbox_d, "angle_deg": 0.0}

    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    angle = 0.5 * math.atan2(2.0 * sxy, sxx - syy)

    cos_a, sin_a = math.cos(-angle), math.sin(-angle)
    rot_x = [cos_a * (x - mx) - sin_a * (y - my) for x, y in zip(xs, ys)]
    rot_y = [sin_a * (x - mx) + cos_a * (y - my) for x, y in zip(xs, ys)]
    w = max(rot_x) - min(rot_x)
    d = max(rot_y) - min(rot_y)

    return {
        "bbox_width": round(bbox_w, 4),
        "bbox_depth": round(bbox_d, 4),
        "width": round(max(w, d), 4),
        "depth": round(min(w, d), 4),
        "angle_deg": round(math.degrees(angle), 2),
    }


def _polyline_length(pts: list[tuple[float, float]]) -> float:
    return sum(
        math.hypot(x2 - x1, y2 - y1)
        for (x1, y1), (x2, y2) in zip(pts[:-1], pts[1:])
    )


def extract_dxf_elements(
    dxf_path: Path,
    layers: dict[str, set[str]] | None = None,
    output_units: str = "m",
) -> dict[str, Any]:
    """Extract columns, walls, and slabs from a DXF file into the floor JSON schema."""
    if ezdxf is None:
        raise ImportError(
            "ezdxf is not installed. Install it with `pip install ezdxf` (or the CAD optional extra)."
        )

    layer_map = layers or DEFAULT_LAYERS
    doc = ezdxf.readfile(str(dxf_path))
    msp = doc.modelspace()

    to_meters = _get_unit_scale_to_meters(doc)
    scale = to_meters * 1000.0 if output_units == "mm" else to_meters

    columns: list[dict[str, Any]] = []
    walls: list[dict[str, Any]] = []
    slabs: list[dict[str, Any]] = []

    for entity, layer in _iter_modelspace_geometry(msp):
        etype = entity.dxftype()
        if etype not in {"LINE", "LWPOLYLINE", "POLYLINE", "HATCH", "CIRCLE", "ARC", "SPLINE"}:
            continue

        raw_pts = _sample_points_2d(entity)
        if len(raw_pts) < 2:
            continue
        pts = [(round(x * scale, 4), round(y * scale, 4)) for x, y in raw_pts]

        if layer in layer_map["columns"]:
            area, (cx, cy) = _polygon_area_and_centroid(pts)
            metrics = _oriented_box_metrics(pts)
            columns.append({
                "layer": layer,
                "entity_type": etype,
                "centroid": [round(cx, 4), round(cy, 4)],
                "area": round(abs(area), 4),
                **metrics,
            })

        elif layer in layer_map["walls"]:
            length = _polyline_length(pts)
            area, (cx, cy) = _polygon_area_and_centroid(pts)
            is_closed = len(pts) >= 4 and pts[0] == pts[-1] and abs(area) > 1e-6
            thickness = round(abs(area) / length, 4) if (is_closed and length > 1e-6) else None
            walls.append({
                "layer": layer,
                "entity_type": etype,
                "centroid": [round(cx, 4), round(cy, 4)],
                "length": round(length, 4),
                "thickness_est": thickness,
                "is_closed_loop": is_closed,
                "points": pts,
            })

        elif layer in layer_map["slabs"]:
            area, (cx, cy) = _polygon_area_and_centroid(pts)
            if len(pts) >= 3:
                slabs.append({
                    "layer": layer,
                    "entity_type": etype,
                    "centroid": [round(cx, 4), round(cy, 4)],
                    "area": round(abs(area), 4),
                    "perimeter": round(_polyline_length(pts if pts[0] == pts[-1] else pts + [pts[0]]), 4),
                    "points": pts,
                })

    return {
        "source": str(dxf_path),
        "units": output_units,
        "counts": {"columns": len(columns), "walls": len(walls), "slabs": len(slabs)},
        "columns": columns,
        "walls": walls,
        "slabs": slabs,
    }


def _wall_centerline_from_loop(points: list[list[float]]) -> dict[str, Any] | None:
    """Estimate a wall centerline segment (start, end, length, thickness) from a closed 2D loop.

    Handles axis-aligned and general rectangular wall outlines by pairing the
    two opposite short edges (thickness) and averaging their midpoints.
    """
    if not points or len(points) < 4:
        return None

    pts = [tuple(map(float, p[:2])) for p in points]
    if len(pts) >= 2 and math.isclose(pts[0][0], pts[-1][0], abs_tol=1e-6) and math.isclose(pts[0][1], pts[-1][1], abs_tol=1e-6):
        pts = pts[:-1]

    if len(pts) < 4:
        return None

    edges: list[tuple[tuple[float, float], tuple[float, float], float]] = []
    n = len(pts)
    for i in range(n):
        p1 = pts[i]
        p2 = pts[(i + 1) % n]
        length = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
        if length > 1e-9:
            edges.append((p1, p2, length))

    if len(edges) < 4:
        return None

    edges_sorted = sorted(edges, key=lambda e: e[2])
    e1, e2 = edges_sorted[0], edges_sorted[1]
    thickness = round((e1[2] + e2[2]) / 2.0, 4)

    m1 = ((e1[0][0] + e1[1][0]) / 2.0, (e1[0][1] + e1[1][1]) / 2.0)
    m2 = ((e2[0][0] + e2[1][0]) / 2.0, (e2[0][1] + e2[1][1]) / 2.0)
    cl_length = math.hypot(m2[0] - m1[0], m2[1] - m1[1])

    return {
        "start": [round(m1[0], 4), round(m1[1], 4)],
        "end": [round(m2[0], 4), round(m2[1], 4)],
        "length": round(cl_length, 4),
        "thickness": thickness,
    }


def _snap_wall_endpoints(
    walls: list[dict[str, Any]],
    tolerance: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Snap nearby wall centerline endpoints within `tolerance` to a shared node."""
    if tolerance <= 0.0 or not walls:
        return walls, []

    anchors: list[list[float]] = []
    snaps: list[dict[str, Any]] = []

    def _find_or_add(pt: list[float], wall_idx: int, end_name: str) -> list[float]:
        for anchor in anchors:
            dist = math.hypot(pt[0] - anchor[0], pt[1] - anchor[1])
            if 0.0 < dist <= tolerance:
                snaps.append({
                    "wall_index": wall_idx,
                    "end": end_name,
                    "from": pt,
                    "to": list(anchor),
                    "distance": round(dist, 4),
                })
                return list(anchor)
            if dist == 0.0:
                return list(anchor)
        anchors.append(list(pt))
        return list(pt)

    snapped_walls: list[dict[str, Any]] = []
    for idx, w in enumerate(walls):
        new_w = dict(w)
        new_w["start"] = _find_or_add(w["start"], idx, "start")
        new_w["end"] = _find_or_add(w["end"], idx, "end")
        new_w["length"] = round(
            math.hypot(new_w["end"][0] - new_w["start"][0], new_w["end"][1] - new_w["start"][1]),
            4,
        )
        snapped_walls.append(new_w)

    return snapped_walls, snaps


def _strip_closing_point(points: list[list[float]]) -> list[tuple[float, float]]:
    """Convert a 2D point list to tuples and remove a duplicate closing vertex."""
    pts = [(float(p[0]), float(p[1])) for p in points if len(p) >= 2]
    while (
        len(pts) >= 2
        and math.isclose(pts[0][0], pts[-1][0], abs_tol=1e-6)
        and math.isclose(pts[0][1], pts[-1][1], abs_tol=1e-6)
    ):
        pts.pop()
    return pts


def _extract_name_from_ret(ret: Any, fallback: str = "") -> str:
    """Return the created object's name from an ETABS ``AddByCoord`` result.

    ETABS returns ByRef outputs first and the int return code last, so the name
    is the last output: ``[name, code]`` for frames and
    ``[xs, ys, zs, name, code]`` for areas.
    """
    outputs, _ = unpack_ret(ret)
    return str(outputs[-1]) if outputs else fallback


def _import_payload_to_etabs(
    payload: dict[str, Any],
    source_label: str,
    z_bottom: float = 0.0,
    z_top: float = 3.0,
    slab_prop: str = "Default",
    wall_prop: str = "Default",
    column_prop: str = "Default",
    snap_tolerance: float = 0.025,
    pier_aspect_warning: float = 3.0,
    expected_units: str = "m",
    set_etabs_units: bool = False,
    etabs_unit_system: str = "kN_m_C",
    dry_run: bool = True,
    csys: str = "Global",
    available_sections: dict[str, list[dict[str, Any]]] | None = None,
    section_match_tolerance: float = 0.02,
    report_path: str = "",
) -> str:
    """Shared validation, section mapping, snapping, dry-run, and ETABS COM import pipeline."""
    file_units = str(payload.get("units", expected_units)).strip()
    warnings: list[str] = []

    if file_units != expected_units:
        warnings.append(
            f"Unit mismatch: payload reports '{file_units}', expected '{expected_units}'."
        )
    if z_top <= z_bottom:
        return error_response(
            f"z_top ({z_top}) must be greater than z_bottom ({z_bottom})."
        )

    # 1. Prepare columns
    prepared_columns: list[dict[str, Any]] = []
    for idx, col in enumerate(payload.get("columns", [])):
        centroid = col.get("centroid")
        if not centroid or len(centroid) < 2:
            warnings.append(f"Column[{idx}] skipped: missing centroid.")
            continue
        width = float(col.get("width", 0.0) or 0.0)
        depth = float(col.get("depth", 0.0) or 0.0)
        angle_deg = float(col.get("angle_deg", 0.0) or 0.0)

        if width > 0 and depth > 0:
            aspect = max(width, depth) / min(width, depth)
            if aspect > pier_aspect_warning:
                warnings.append(
                    f"Column[{idx}] at ({centroid[0]}, {centroid[1]}) has "
                    f"aspect ratio {aspect:.2f} ({width}x{depth} {file_units}) — "
                    f"consider modeling as a wall pier."
                )

        prepared_columns.append({
            "x": float(centroid[0]),
            "y": float(centroid[1]),
            "z_bottom": z_bottom,
            "z_top": z_top,
            "width": width,
            "depth": depth,
            "angle_deg": angle_deg,
        })

    # 2. Prepare wall centerlines and snap nearby joints
    raw_walls: list[dict[str, Any]] = []
    for idx, wall in enumerate(payload.get("walls", [])):
        pts = wall.get("points", [])
        cl = _wall_centerline_from_loop(pts)
        if cl is None:
            warnings.append(f"Wall[{idx}] skipped: could not derive centerline.")
            continue
        raw_walls.append(cl)

    prepared_walls, snap_events = _snap_wall_endpoints(raw_walls, snap_tolerance)
    if snap_events:
        warnings.append(
            f"Snapped {len(snap_events)} wall endpoint(s) within tolerance {snap_tolerance} {file_units}."
        )

    # 3. Prepare slabs (preserve optional thickness for section matching)
    prepared_slabs: list[dict[str, Any]] = []
    for idx, slab in enumerate(payload.get("slabs", [])):
        pts = _strip_closing_point(slab.get("points", []))
        if len(pts) < 3:
            warnings.append(f"Slab[{idx}] skipped: fewer than 3 unique boundary points.")
            continue
        prepared_slabs.append({
            "points": [[x, y] for x, y in pts],
            "z": z_top,
            "area": slab.get("area"),
            "thickness": slab.get("thickness"),
        })

    # 4. Deterministic section mapping
    mapping = map_floor_sections(
        columns=prepared_columns,
        walls=prepared_walls,
        slabs=prepared_slabs,
        available_sections=available_sections,
        tolerance=section_match_tolerance,
        default_column_prop=column_prop,
        default_wall_prop=wall_prop,
        default_slab_prop=slab_prop,
    )
    assignments = mapping["assignments"]

    plan_summary: dict[str, Any] = {
        "source": source_label,
        "units": file_units,
        "z_bottom": z_bottom,
        "z_top": z_top,
        "counts": {
            "columns": len(prepared_columns),
            "walls": len(prepared_walls),
            "slabs": len(prepared_slabs),
        },
        "mapped_counts": mapping["mapped_counts"],
        "unmapped_sections": mapping["unmapped_sections"],
        "snap_count": len(snap_events),
        "warnings": warnings,
        "dry_run": dry_run,
    }

    if dry_run:
        full_report = {
            **plan_summary,
            "snap_events": snap_events,
            "assignments": assignments,
            "preview": {
                "columns": prepared_columns,
                "walls": prepared_walls,
                "slabs": [
                    {
                        "num_points": len(s["points"]),
                        "z": s["z"],
                        "area": s["area"],
                        "thickness": s["thickness"],
                    }
                    for s in prepared_slabs
                ],
            },
        }
        target_report = report_path or str(Path(source_label).with_suffix(".dry_run_report.json"))
        saved_report = write_mapping_report(full_report, target_report)
        plan_summary["report_path"] = saved_report
        return success_response(
            plan_summary,
            message=(
                f"Dry run complete: {len(prepared_columns)} column(s), "
                f"{len(prepared_walls)} wall(s), {len(prepared_slabs)} slab(s) ready. "
                f"Full report saved to {saved_report}."
            ),
        )

    # 5. Write geometry to ETABS via COM using resolved section names
    conn = get_connection()
    conn.ensure_connected()
    sm = conn.sap_model

    if set_etabs_units:
        unit_code = UNITS.get(etabs_unit_system)
        if unit_code is None:
            return error_response(
                f"Unknown ETABS unit system '{etabs_unit_system}'.",
                suggestion=f"Use one of: {', '.join(UNITS.keys())}.",
            )
        ret = sm.SetPresentUnits(unit_code)
        check_ret(unpack_ret(ret)[1], "SetPresentUnits")

    created: dict[str, list[str]] = {"columns": [], "walls": [], "slabs": []}

    for col, col_section in zip(prepared_columns, assignments["column_props"]):
        ret = sm.FrameObj.AddByCoord(
            col["x"], col["y"], col["z_bottom"],
            col["x"], col["y"], col["z_top"],
            "", col_section, "", csys,
        )
        check_ret(unpack_ret(ret)[1], "FrameObj.AddByCoord")
        created["columns"].append(_extract_name_from_ret(ret))

    for wall, wall_section in zip(prepared_walls, assignments["wall_props"]):
        x1, y1 = wall["start"]
        x2, y2 = wall["end"]
        xs = to_com_array([x1, x2, x2, x1], "double")
        ys = to_com_array([y1, y2, y2, y1], "double")
        zs = to_com_array([z_bottom, z_bottom, z_top, z_top], "double")
        ret = sm.AreaObj.AddByCoord(4, xs, ys, zs, "", wall_section, "", csys)
        check_ret(unpack_ret(ret)[1], "AreaObj.AddByCoord")
        created["walls"].append(_extract_name_from_ret(ret))

    for slab, slab_section in zip(prepared_slabs, assignments["slab_props"]):
        pts = slab["points"]
        n = len(pts)
        xs = to_com_array([p[0] for p in pts], "double")
        ys = to_com_array([p[1] for p in pts], "double")
        zs = to_com_array([slab["z"]] * n, "double")
        ret = sm.AreaObj.AddByCoord(n, xs, ys, zs, "", slab_section, "", csys)
        check_ret(unpack_ret(ret)[1], "AreaObj.AddByCoord")
        created["slabs"].append(_extract_name_from_ret(ret))

    plan_summary["created"] = created
    return success_response(
        plan_summary,
        message=(
            f"Imported {len(created['columns'])} column(s), "
            f"{len(created['walls'])} wall(s), and {len(created['slabs'])} slab(s) into ETABS."
        ),
    )


def register(mcp: FastMCP) -> None:
    """Register CAD import tools on the MCP server."""

    @mcp.tool(
        annotations={
            "readOnlyHint": False,
            "destructiveHint": False,
            "idempotentHint": False,
            "openWorldHint": False,
        },
    )
    def etabs_import_floor_json(
        json_path: str,
        z_bottom: float = 0.0,
        z_top: float = 3.0,
        slab_prop: str = "Default",
        wall_prop: str = "Default",
        column_prop: str = "Default",
        snap_tolerance: float = 0.025,
        pier_aspect_warning: float = 3.0,
        expected_units: str = "m",
        set_etabs_units: bool = False,
        etabs_unit_system: str = "kN_m_C",
        dry_run: bool = True,
        csys: str = "Global",
    ) -> str:
        """Import extracted DXF/DWG floor geometry JSON (columns, walls, slabs) into ETABS."""
        try:
            path = Path(json_path)
            if not path.exists():
                return error_response(
                    f"JSON file not found: {json_path}",
                    suggestion="Verify the file path and run again.",
                )
            payload = json.loads(path.read_text(encoding="utf-8"))
            return _import_payload_to_etabs(
                payload=payload,
                source_label=str(path),
                z_bottom=z_bottom,
                z_top=z_top,
                slab_prop=slab_prop,
                wall_prop=wall_prop,
                column_prop=column_prop,
                snap_tolerance=snap_tolerance,
                pier_aspect_warning=pier_aspect_warning,
                expected_units=expected_units,
                set_etabs_units=set_etabs_units,
                etabs_unit_system=etabs_unit_system,
                dry_run=dry_run,
                csys=csys,
            )
        except Exception as exc:
            return error_response(str(exc))

    @mcp.tool(
        annotations={
            "readOnlyHint": False,
            "destructiveHint": False,
            "idempotentHint": False,
            "openWorldHint": False,
        },
    )
    def etabs_import_dxf_floor(
        dxf_path: str,
        output_units: str = "m",
        z_bottom: float = 0.0,
        z_top: float = 3.0,
        slab_prop: str = "Default",
        wall_prop: str = "Default",
        column_prop: str = "Default",
        snap_tolerance: float = 0.025,
        pier_aspect_warning: float = 3.0,
        set_etabs_units: bool = False,
        etabs_unit_system: str = "kN_m_C",
        dry_run: bool = True,
        csys: str = "Global",
        column_layers: list[str] | None = None,
        wall_layers: list[str] | None = None,
        slab_layers: list[str] | None = None,
        save_extracted_json_path: str = "",
    ) -> str:
        """Extract columns, walls, and slabs from a DXF file using ezdxf and import into ETABS.

        Defaults to `dry_run=True` so geometry, centerline snapping, and pier/wall
        warnings can be reviewed before writing to ETABS.
        """
        try:
            path = Path(dxf_path)
            if not path.exists():
                return error_response(
                    f"DXF file not found: {dxf_path}",
                    suggestion="Verify the DXF file path and run again.",
                )
            if output_units not in {"m", "mm"}:
                return error_response(
                    f"Unsupported output_units '{output_units}'.",
                    suggestion="Use 'm' or 'mm'.",
                )

            layer_map = {
                "columns": set(column_layers) if column_layers else DEFAULT_LAYERS["columns"],
                "walls": set(wall_layers) if wall_layers else DEFAULT_LAYERS["walls"],
                "slabs": set(slab_layers) if slab_layers else DEFAULT_LAYERS["slabs"],
            }

            payload = extract_dxf_elements(path, layers=layer_map, output_units=output_units)

            if save_extracted_json_path:
                out_path = Path(save_extracted_json_path)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

            return _import_payload_to_etabs(
                payload=payload,
                source_label=str(path),
                z_bottom=z_bottom,
                z_top=z_top,
                slab_prop=slab_prop,
                wall_prop=wall_prop,
                column_prop=column_prop,
                snap_tolerance=snap_tolerance,
                pier_aspect_warning=pier_aspect_warning,
                expected_units=output_units,
                set_etabs_units=set_etabs_units,
                etabs_unit_system=etabs_unit_system,
                dry_run=dry_run,
                csys=csys,
            )
        except Exception as exc:
            return error_response(str(exc))