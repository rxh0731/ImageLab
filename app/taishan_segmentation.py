"""泰山金刚经专用分字算法，补回边界附近被投影分割漏掉的笔画。"""

import cv2
import numpy as np

from .baseline_v1 import segmentation as _base


CharacterRegion = _base.CharacterRegion
SEGMENTATION_VERSION = _base.SEGMENTATION_VERSION + 2


def _pad_recovered_edges(binary, boxes, index, original, padding):
    """沿补笔移动过的框边留白，遇到邻框或墨迹即停止。"""
    box = boxes[index]
    height, width = binary.shape
    for side, edge in enumerate(box):
        if edge == original[side]:
            continue
        axis = side % 2
        across = 1 - axis
        leading = side < 2
        limit = max(0, edge - padding) if leading else min((width, height)[axis], edge + padding)
        for other_index, other in enumerate(boxes):
            if other_index == index or not _base._overlap(
                box[across], box[across + 2], other[across], other[across + 2]
            ):
                continue
            if leading and other[axis] < edge:
                limit = max(limit, min(edge, other[axis + 2]))
            elif not leading and other[axis + 2] > edge:
                limit = min(limit, max(edge, other[axis]))
        if limit == edge:
            continue
        start, stop = sorted((edge, limit))
        x0, y0, x1, y1 = box
        strip = binary[y0:y1, start:stop] if axis == 0 else binary[start:stop, x0:x1]
        occupied = np.flatnonzero(np.any(strip, axis=axis))
        if occupied.size:
            limit = start + int(occupied[-1] + 1 if leading else occupied[0])
        box[side] = limit


def _expand_boundary_strokes(binary: np.ndarray, regions: list[CharacterRegion], reading_order: str):
    """将与现有字框同轴且距离很近的完整笔画归回原字。"""
    if not regions:
        return regions
    count, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if count <= 1:
        return regions
    areas = stats[:, cv2.CC_STAT_AREA]
    minimum_area = max(12, int(binary.size * 0.00000005))
    glyph_size = float(np.median([max(region.width, region.height) for region in regions]))
    search = max(8, int(round(glyph_size * 0.32)))
    original_boxes = [[region.x, region.y, region.x + region.width, region.y + region.height]
                      for region in regions]
    boxes = np.array(original_boxes, dtype=np.int64)
    x0, y0, x1, y1 = boxes.T
    vertical = reading_order == "vertical_rl"
    ambiguity = max(3, search * 0.12)

    # 按原连通域顺序更新字框，每次只批量计算当前笔画的归属距离。
    for component in np.flatnonzero(areas[1:] >= minimum_area) + 1:
        if vertical:
            start, end, near_start, near_end = x0, x1, y0, y1
        else:
            start, end, near_start, near_end = y0, y1, x0, x1
        left, top, width, height, _ = map(int, stats[component, :5])
        right, bottom = left + width, top + height
        if vertical:
            lo, hi, span, side_lo, side_hi = left, right, width, top, bottom
        else:
            lo, hi, span, side_lo, side_hi = top, bottom, height, left, right
        overlap = np.maximum(0, np.minimum(end, hi) - np.maximum(start, lo))
        gap = np.maximum(0, np.maximum(near_start - side_hi, side_lo - near_end))
        distance = gap + np.abs((lo + hi) / 2 - (start + end) / 2) * 0.35
        candidates = np.where((overlap >= np.minimum(span, end - start) * 0.12)
                              & (distance <= search), distance, np.inf)
        owner = int(candidates.argmin())
        best = candidates[owner]
        if not np.isfinite(best) or np.count_nonzero(candidates < best + ambiguity) > 1:
            continue
        boxes[owner] = [min(x0[owner], left), min(y0[owner], top),
                        max(x1[owner], right), max(y1[owner], bottom)]

    boxes = boxes.tolist()
    padding = max(2, round(glyph_size * 0.05))
    for index, region in enumerate(regions):
        if region.boundary_mode == "rectangle" and boxes[index] != original_boxes[index]:
            _pad_recovered_edges(binary, boxes, index, original_boxes[index], padding)
        left, top, right, bottom = boxes[index]
        region.x = left
        region.y = top
        region.width = right - left
        region.height = bottom - top
    return regions


def segment_characters(alpha: np.ndarray, reading_order: str = "vertical_rl", **params):
    """使用基础分字后补回泰山字形边界附近的独立笔画。"""
    binary = (np.asarray(alpha) > 0).astype(np.uint8)
    regions = _base._segment_binary(binary, reading_order, **{
        key: params[key] for key in ("projection_gap_scale", "fragment_gap_scale", "minimum_ink_scale")
        if key in params
    })
    return _expand_boundary_strokes(binary, regions, reading_order)


def __getattr__(name):
    return getattr(_base, name)
