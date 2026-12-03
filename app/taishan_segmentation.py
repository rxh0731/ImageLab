"""泰山金刚经专用分字算法，补回边界附近被投影分割漏掉的笔画。"""

import cv2
import numpy as np

from .baseline_v1 import segmentation as _base


CharacterRegion = _base.CharacterRegion
SEGMENTATION_VERSION = _base.SEGMENTATION_VERSION + 1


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
    boxes = [[region.x, region.y, region.x + region.width, region.y + region.height]
             for region in regions]

    for component in range(1, count):
        if areas[component] < minimum_area:
            continue
        left, top, width, height, _ = map(int, stats[component, :5])
        right, bottom = left + width, top + height
        center_x, center_y = (left + right) / 2, (top + bottom) / 2
        candidates = []
        for index, (x0, y0, x1, y1) in enumerate(boxes):
            gap_x = max(x0 - right, left - x1, 0)
            gap_y = max(y0 - bottom, top - y1, 0)
            overlap_x = max(0, min(x1, right) - max(x0, left))
            overlap_y = max(0, min(y1, bottom) - max(y0, top))
            if reading_order == "vertical_rl":
                aligned = overlap_x >= min(width, x1 - x0) * 0.12
                distance = gap_y + abs(center_x - (x0 + x1) / 2) * 0.35
            else:
                aligned = overlap_y >= min(height, y1 - y0) * 0.12
                distance = gap_x + abs(center_y - (y0 + y1) / 2) * 0.35
            if aligned and distance <= search:
                candidates.append((distance, index))
        if not candidates:
            continue
        candidates.sort()
        _, owner = candidates[0]
        if len(candidates) > 1 and candidates[1][0] < candidates[0][0] + max(3, search * 0.12):
            continue
        box = boxes[owner]
        boxes[owner] = [min(box[0], left), min(box[1], top),
                        max(box[2], right), max(box[3], bottom)]

    for region, (left, top, right, bottom) in zip(regions, boxes):
        region.x = left
        region.y = top
        region.width = right - left
        region.height = bottom - top
    return regions


def segment_characters(alpha: np.ndarray, reading_order: str = "vertical_rl", **params):
    """使用基础分字后补回泰山字形边界附近的独立笔画。"""
    binary = (np.asarray(alpha) > 0).astype(np.uint8)
    regions = _base.segment_characters(binary, reading_order, **{
        key: params[key] for key in ("projection_gap_scale", "fragment_gap_scale", "minimum_ink_scale")
        if key in params
    })
    return _expand_boundary_strokes(binary, regions, reading_order)


def __getattr__(name):
    return getattr(_base, name)
