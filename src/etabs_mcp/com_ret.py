"""Helpers for unpacking ETABS COM API return values."""

from __future__ import annotations

from typing import Any


def unpack_ret(ret: Any) -> tuple[list[Any], Any]:
    """Split an ETABS API return into ``(outputs, return_code)``.

    The ETABS COM API hands back every ByRef output argument first and the
    integer return code LAST, for example::

        FrameObj.AddByCoord   -> [name, code]
        AreaObj.AddByCoord    -> [xs, ys, zs, name, code]
        PointObj.GetNameList  -> [count, names, code]
        FrameObj.GetPoints    -> [point_i, point_j, code]

    The COM bridge can return a list or a tuple (a call with no outputs
    returns a bare int), so every shape is handled here instead of testing
    ``isinstance(ret, tuple)`` at each call site.
    """
    if isinstance(ret, (list, tuple)):
        if len(ret) == 0:
            raise ValueError("Empty return from ETABS API call.")
        return list(ret[:-1]), ret[-1]
    return [], ret
