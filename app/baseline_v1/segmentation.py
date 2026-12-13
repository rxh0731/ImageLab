"""从去背景后的透明页中自动提取单字区域。"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import hashlib
from pathlib import Path
import re
import uuid
import zlib

import cv2
import numpy as np
from PIL import Image
from PIL import ImageChops, ImageDraw

from .exporting import export_image, normalize_format
from .character_cache import CLEANUP_CACHE, CleanupDecision
from ..polygon_spacing import fit_with_spacing


@dataclass
class CharacterRegion:
    """用原图坐标表示的裁切区域。"""

    x: int
    y: int
    width: int
    height: int
    label: str = "未识别"
    status: str = "待校对"
    recognition_score: float = 0.0
    uid: str = field(default_factory=lambda: uuid.uuid4().hex)
    manually_reviewed: bool = False
    needs_review: bool = False
    boundary_mode: str = "rectangle"
    polygon: list | None = None
    boundary_edited: bool = False

    @property
    def area(self) -> int:
        return self.width * self.height

    def expanded(self, margin: int, width: int, height: int) -> "CharacterRegion":
        margin = max(0, int(margin))
        x = max(0, self.x - margin)
        y = max(0, self.y - margin)
        right = min(width, self.x + self.width + margin)
        bottom = min(height, self.y + self.height + margin)
        return replace(self, x=x, y=y, width=right - x, height=bottom - y)


def _union_find(size: int):
    parent = list(range(size))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left: int, right: int) -> None:
        left, right = find(left), find(right)
        if left != right:
            parent[right] = left

    return parent, find, union


def _overlap(first_start: int, first_end: int, second_start: int, second_end: int) -> int:
    return max(0, min(first_end, second_end) - max(first_start, second_start))


def _projection_runs(profile: np.ndarray, minimum_length: int,
                     close_size: int | None = None, gap_scale: float = 1.0) -> list[tuple[int, int]]:
    """根据明显墨迹带分组，忽略孤立杂点。"""
    if profile.size == 0 or int(profile.max()) <= 0:
        return []
    threshold = max(12, int(profile.max() * 0.04))
    active = (profile >= threshold).astype(np.uint8)
    close_size = (max(3, int(round(profile.size * 0.006)) | 1)
                  if close_size is None else max(3, int(close_size) | 1))
    close_size = max(1, int(round(close_size * gap_scale)) | 1)
    active = cv2.morphologyEx(active.reshape(1, -1), cv2.MORPH_CLOSE,
                              np.ones((1, close_size), np.uint8)).reshape(-1)
    positions = np.flatnonzero(active)
    runs: list[tuple[int, int]] = []
    if len(positions):
        start = previous = int(positions[0])
        for position in positions[1:]:
            position = int(position)
            if position > previous + 1:
                if previous + 1 - start >= minimum_length:
                    runs.append((start, previous + 1))
                start = position
            previous = position
        if previous + 1 - start >= minimum_length:
            runs.append((start, previous + 1))
    # 一个字的上下笔画可能断开。
    # 分隔距离较小时，先合并同一墨迹带中的断笔，再估计局部布局。
    # 较宽的行间空白仍用于分隔真正的文字行。
    if len(runs) > 1:
        typical_length = float(np.median([end - start for start, end in runs]))
        # 只连接同字断笔之间的短间隙。
        # 按整段长度设定比例时，长图中的间隙上限可能超过相邻列之间的空白。
        # 例如「字帖003」曾将四列合并为一列。
        # 连接距离最多取最小有效墨迹带长度的一半，为相邻字形留出布局分隔。
        join_gap = max(4, int(round(typical_length * 0.30)))
        join_gap = min(join_gap, max(10, int(round(minimum_length * 0.50))))
        join_gap = int(round(join_gap * gap_scale))
        merged: list[tuple[int, int]] = [runs[0]]
        for start, end in runs[1:]:
            previous_start, previous_end = merged[-1]
            if start - previous_end <= join_gap:
                merged[-1] = (previous_start, max(previous_end, end))
            else:
                merged.append((start, end))
        runs = merged
    return runs


def is_long_page(width: int, height: int, reading_order: str) -> bool:
    along, across = (width, height) if reading_order == "horizontal_lr" else (height, width)
    return across > 0 and along >= 8000 and along >= across * 2.2


def _ink_projection(mask: np.ndarray, axis: int) -> np.ndarray:
    """对八位墨迹掩膜计算精确整数投影。"""
    if mask.shape[axis] > np.iinfo(np.int32).max // 255:
        return mask.sum(axis=axis)
    return cv2.reduce(mask, axis, cv2.REDUCE_SUM, dtype=cv2.CV_32S).reshape(-1)


def _segment_long_page(binary: np.ndarray, reading_order: str, projection_gap_scale: float,
                       fragment_gap_scale: float, minimum_ink_scale: float) -> list[CharacterRegion] | None:
    """
    按局部列宽与字形尺度分割竖长扫描页。
    常规投影闭运算依据全页轴长，可能抹掉超长页面的逐字间隙。
    此路径限制掩膜尺寸，并由实测列宽推导投影参数。
    """
    height, width = binary.shape
    vertical = reading_order != "horizontal_lr"
    if not is_long_page(width, height, reading_order):
        return None

    scale = int(np.ceil(max(height, width) / 6000))
    reduced_width = max(1, int(round(width / scale)))
    reduced_height = max(1, int(round(height / scale)))
    reduced = cv2.resize(binary, (reduced_width, reduced_height),
                         interpolation=cv2.INTER_AREA)
    reduced *= 255

    primary_profile = _ink_projection(reduced, 0 if vertical else 1)
    primary_length = primary_profile.size
    primary_runs = _projection_runs(
        primary_profile,
        max(8, int(primary_length * 0.012)),
        close_size=max(3, int(primary_length * 0.003) | 1),
        gap_scale=projection_gap_scale,
    )
    primary_runs = [run for run in primary_runs if run[1] - run[0] >= 4]
    if len(primary_runs) < 2:
        return None

    typical_width = float(np.median([end - start for start, end in primary_runs]))
    if typical_width < 8:
        return None
    cell_groups = []
    for index, (start, end) in enumerate(primary_runs):
        before = primary_runs[index - 1][1] if index else 0
        after = primary_runs[index + 1][0] if index + 1 < len(primary_runs) else primary_length
        cell_start = (before + start) // 2
        cell_end = (end + after) // 2
        if vertical:
            crop = reduced[:, cell_start:cell_end]
        else:
            crop = reduced[cell_start:cell_end, :]
        secondary_profile = _ink_projection(crop, 1 if vertical else 0)
        glyph_scale = max(8.0, typical_width)
        secondary_runs = _projection_runs(
            secondary_profile,
            max(6, int(round(glyph_scale * 0.09))),
            close_size=max(3, int(round(glyph_scale * 0.10)) | 1),
            gap_scale=projection_gap_scale,
        )
        secondary_runs = _merge_glyph_fragments(secondary_runs, glyph_scale, max_span_factor=1.9,
                                                gap_scale=fragment_gap_scale)
        if not secondary_runs or len(secondary_runs) > 512:
            return None
        column_cells = []
        along_length = secondary_profile.size
        for i, (second_start, second_end) in enumerate(secondary_runs):
            previous_end = secondary_runs[i - 1][1] if i else 0
            next_start = secondary_runs[i + 1][0] if i + 1 < len(secondary_runs) else along_length
            lower = (previous_end + second_start) // 2 if i else 0
            upper = (second_end + next_start) // 2 if i + 1 < len(secondary_runs) else along_length
            if vertical:
                ink = reduced[second_start:second_end, cell_start:cell_end]
            else:
                ink = reduced[cell_start:cell_end, second_start:second_end]
            ys, xs = np.where(ink > 0)
            if len(xs) < max(1, round(12 * minimum_ink_scale)):
                continue
            local_padding = max(2, int(round(glyph_scale * 0.05)))
            if vertical:
                left = max(cell_start, cell_start + int(xs.min()) - local_padding)
                right = min(cell_end, cell_start + int(xs.max()) + 1 + local_padding)
                top = max(lower, int(ys.min()) + second_start - local_padding)
                bottom = min(upper, int(ys.max()) + 1 + second_start + local_padding)
            else:
                left = max(lower, int(xs.min()) + second_start - local_padding)
                right = min(upper, int(xs.max()) + 1 + second_start + local_padding)
                top = max(cell_start, cell_start + int(ys.min()) - local_padding)
                bottom = min(cell_end, cell_start + int(ys.max()) + 1 + local_padding)
            if right - left >= 4 and bottom - top >= 4:
                cell = (left, top, right, bottom)
                column_cells.append(cell)
        if column_cells:
            cell_groups.append(column_cells)

    if not cell_groups:
        return None

    def region_from_cell(cell):
        left, top, right, bottom = cell
        x0, y0 = round(left * width / reduced_width), round(top * height / reduced_height)
        x1, y1 = round(right * width / reduced_width), round(bottom * height / reduced_height)
        return CharacterRegion(x0, y0, x1 - x0, y1 - y0)

    ordered_groups = list(reversed(cell_groups)) if vertical else cell_groups
    regions = [region_from_cell(cell)
               for group in ordered_groups
               for cell in sorted(group, key=lambda item: item[1 if vertical else 0])]
    _repair_long_page_crossings(binary, regions, scale)
    return regions


def _merge_glyph_fragments(runs: list[tuple[int, int]],
                           glyph_size: float,
                           max_span_factor: float = 1.35,
                           gap_scale: float = 1.0) -> list[tuple[int, int]]:
    """
    用另一轴估算字形尺度，合并较短的偏旁。
    单列扫描的页长无法作为断笔间距的依据。
    只在常见单字跨度内合并隔着短间隙的短笔画段，保持相邻完整字分离。
    """
    if len(runs) < 2 or glyph_size <= 0:
        return runs
    merged = [runs[0]]
    for start, end in runs[1:]:
        previous_start, previous_end = merged[-1]
        short_fragment = min(previous_end - previous_start, end - start) <= glyph_size * 0.55
        if (short_fragment and start - previous_end <= glyph_size * 0.22 * gap_scale
                and end - previous_start <= glyph_size * max_span_factor):
            merged[-1] = (previous_start, end)
        else:
            merged.append((start, end))
    return merged


def _polygon_mask(size: tuple[int, int], polygons, offset: tuple[int, int]) -> Image.Image:
    mask = Image.new("L", size, 0)
    draw = ImageDraw.Draw(mask)
    x0, y0 = offset
    for polygon in polygons:
        draw.polygon([(int(x - x0), int(y - y0)) for x, y in polygon], fill=255)
    return mask


def _fit_separating_polygon(target: np.ndarray, foreign: np.ndarray, clearances=(3, 1, 0)) -> list[tuple[int, int]] | None:
    """
    邻字笔画侵入矩形时，在边缘切出凹口。
    各扫描线以本字墨迹限制切入距离。
    邻字连通域通常从一侧切除，也可分配到多侧。
    简化边界后用与实际裁切一致的光栅化方法验证。
    """
    height, width = target.shape
    if not np.any(target) or not np.any(foreign) or min(height, width) < 3:
        return None

    yy, xx = np.nonzero(foreign)
    # 上、下两边按横坐标扫描，左、右两边按纵坐标扫描。
    lines = (xx, yy, xx, yy)
    distances = (yy + 1, width - xx, height - yy, xx + 1)
    capacities = (
        np.where(target.any(axis=0), target.argmax(axis=0), height),
        np.where(target.any(axis=1), target[:, ::-1].argmax(axis=1), width),
        np.where(target.any(axis=0), target[::-1].argmax(axis=0), height),
        np.where(target.any(axis=1), target.argmax(axis=1), width),
    )
    _, components = cv2.connectedComponents(foreign.astype(np.uint8), connectivity=8)
    labels = components[yy, xx]
    component_pixels = [np.flatnonzero(labels == label) for label in np.unique(labels)]
    for clearance in clearances:
        # 留一个空白像素时，边界要越过墨迹一个像素。
        limits = [np.maximum(0, capacity - clearance) for capacity in capacities]
        feasible = np.stack([distance + clearance <= limit[line]
                             for distance, line, limit in zip(distances, lines, limits)])
        if not np.all(feasible.any(axis=0)):
            continue
        depths = [np.zeros_like(capacity) for capacity in capacities]
        for pixels in component_pixels:
            # 同一侵入连通域优先从一条边绕开。
            # 有多个可选方向时，优先选切入较浅的方向。
            order = sorted(range(4), key=lambda side: (
                -np.count_nonzero(feasible[side, pixels]),
                distances[side][pixels].mean()))
            for side in order:
                selected = feasible[side, pixels]
                owned = pixels[selected]
                np.maximum.at(depths[side], lines[side][owned], distances[side][owned] + clearance)
                pixels = pixels[~selected]
                if not len(pixels):
                    break

        # 用线性斜坡衔接相邻扫描线，使边界经过侵入墨迹周围的空白。
        for depth, limit in zip(depths, limits):
            positions = np.arange(len(depth))
            forward = np.maximum.accumulate(depth + positions) - positions
            backward = np.maximum.accumulate((depth - positions)[::-1])[::-1] + positions
            depth[:] = np.minimum(np.maximum(forward, backward), limit)
        top, right, bottom, left = depths
        x = np.arange(width)[None, :]
        y = np.arange(height)[:, None]
        allowed = ((x >= left[:, None]) & (x < width - right[:, None])
                   & (y >= top) & (y < height - bottom))
        contours, _ = cv2.findContours(allowed.astype(np.uint8), cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        contour = max(contours, key=cv2.contourArea)
        tolerance = max(2., min(height, width) * .015)
        for epsilon in (tolerance, tolerance / 2, 2., 1., .5, 0.):
            points = cv2.approxPolyDP(contour, epsilon, True).reshape(-1, 2).tolist()
            if len(points) < 3:
                continue
            with _polygon_mask((width, height), [points], (0, 0)) as image_mask:
                included = np.asarray(image_mask)
                if np.all(included[target]) and not np.any(included[foreign]):
                    return [(int(px), int(py)) for px, py in points]
    return None


def _separate_region(region: CharacterRegion, labels: np.ndarray,
                     owners: np.ndarray, index: int, offset: tuple[int, int] = (0, 0)) -> None:
    x, y = region.x - offset[0], region.y - offset[1]
    area = labels[y:y + region.height, x:x + region.width]
    assigned = owners[area]
    foreign = (assigned >= 0) & (assigned != index)
    if not np.any(foreign):
        return
    region.needs_review = True
    target = assigned == index
    points = _fit_separating_polygon(target, foreign)
    if points is None:
        return
    # 已在原多边形内的未归属墨点可能是细笔或淡墨，移动边界时一并保护。
    unassigned = (area != 0) & (assigned < 0)
    if np.any(unassigned):
        height, width = area.shape
        with _polygon_mask((width, height), [points], (0, 0)) as mask:
            target |= unassigned & (np.asarray(mask) > 0)
    spaced = fit_with_spacing(labels, (x, y, area.shape[1], area.shape[0]),
                              target, _fit_separating_polygon)
    if spaced is not None:
        (x, y, region.width, region.height), points = spaced
        region.x, region.y = x + offset[0], y + offset[1]
    region.boundary_mode = "polygon"
    region.polygon = [(region.x + px, region.y + py) for px, py in points]


def _repair_long_page_crossings(binary: np.ndarray,
                                regions: list[CharacterRegion],
                                scale: int) -> None:
    """
    长页分割通常在缩小图上通过投影快速生成矩形。
    若连通笔画跨越多个字框，则局部回到全分辨率复算。
    整段笔画归入像素支持最多的字，邻字用多边形遮罩排除这段笔画。
    """
    if len(regions) < 2 or scale <= 0:
        return
    height, width = binary.shape
    reduced_width = max(1, int(round(width / scale)))
    reduced_height = max(1, int(round(height / scale)))
    reduced = cv2.resize(binary, (reduced_width, reduced_height),
                         interpolation=cv2.INTER_AREA)
    reduced = (reduced > 0).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(reduced, 8)
    if count <= 1:
        return
    min_component_area = max(16, int(binary.size * 0.00000008))

    # 统计缩小图中各连通域落在候选字框内的像素数。
    # 逐框计数可省去用 Python 遍历整页像素。
    overlaps: list[dict[int, int]] = [dict() for _ in range(count)]
    for region_index, region in enumerate(regions):
        left = max(0, int(np.floor(region.x / scale)))
        top = max(0, int(np.floor(region.y / scale)))
        right = min(reduced_width, int(np.ceil((region.x + region.width) / scale)))
        bottom = min(reduced_height, int(np.ceil((region.y + region.height) / scale)))
        if right <= left or bottom <= top:
            continue
        values = labels[top:bottom, left:right]
        ids, pixels = np.unique(values[values > 0], return_counts=True)
        for component, amount in zip(ids.tolist(), pixels.tolist()):
            overlaps[int(component)][region_index] = int(amount)

    crossing_sets: list[set[int]] = []
    for component in range(1, count):
        area = int(stats[component, cv2.CC_STAT_AREA])
        if area < 30:
            continue
        participants = [region_index for region_index, amount in overlaps[component].items()
                        if amount >= 3]
        if len(participants) < 2:
            continue
        participant_set = set(participants)
        # 合并彼此相接的跨框区域，局部裁切一次即可处理一组交错字形。
        merged = []
        for existing in crossing_sets:
            if existing & participant_set:
                participant_set |= existing
            else:
                merged.append(existing)
        merged.append(participant_set)
        crossing_sets = merged
    if not crossing_sets:
        return

    for participant_set in crossing_sets:
        indexes = sorted(participant_set)
        if len(indexes) < 2:
            continue
        margin = max(12, int(round(scale * 3)))
        left = max(0, min(regions[i].x for i in indexes) - margin)
        top = max(0, min(regions[i].y for i in indexes) - margin)
        right = min(width, max(regions[i].x + regions[i].width for i in indexes) + margin)
        bottom = min(height, max(regions[i].y + regions[i].height for i in indexes) + margin)
        local = binary[top:bottom, left:right]
        local_count, local_labels, local_stats, _ = cv2.connectedComponentsWithStats(local, 8)
        if local_count <= 1:
            continue

        # 把与局部范围相交的字框都纳入检查，因为跨框笔画可能延伸到初选范围外。
        candidates = []
        for region_index, region in enumerate(regions):
            if (_overlap(left, right, region.x, region.x + region.width)
                    and _overlap(top, bottom, region.y, region.y + region.height)):
                candidates.append(region_index)
        if len(candidates) < 2:
            continue

        owners = np.full(local_count, -1, dtype=np.int32)
        bounds: dict[int, list[int]] = {region_index: [width, height, 0, 0]
                                        for region_index in candidates}
        for component in range(1, local_count):
            area = int(local_stats[component, cv2.CC_STAT_AREA])
            if area < min_component_area:
                continue
            component_left = left + int(local_stats[component, cv2.CC_STAT_LEFT])
            component_top = top + int(local_stats[component, cv2.CC_STAT_TOP])
            component_right = component_left + int(local_stats[component, cv2.CC_STAT_WIDTH])
            component_bottom = component_top + int(local_stats[component, cv2.CC_STAT_HEIGHT])
            best_region = None
            best_amount = 0
            for region_index in candidates:
                region = regions[region_index]
                if not (_overlap(component_left, component_right, region.x,
                                 region.x + region.width)
                        and _overlap(component_top, component_bottom, region.y,
                                     region.y + region.height)):
                    continue
                crop_left = max(0, region.x - left)
                crop_top = max(0, region.y - top)
                crop_right = min(local.shape[1], region.x + region.width - left)
                crop_bottom = min(local.shape[0], region.y + region.height - top)
                if crop_right <= crop_left or crop_bottom <= crop_top:
                    continue
                amount = int(np.count_nonzero(
                    local_labels[crop_top:crop_bottom, crop_left:crop_right] == component))
                if amount > best_amount:
                    best_region, best_amount = region_index, amount
            if best_region is None or best_amount < max(4, int(round(area * 0.01))):
                continue
            owners[component] = best_region
            current = bounds[best_region]
            current[0] = min(current[0], component_left)
            current[1] = min(current[1], component_top)
            current[2] = max(current[2], component_right)
            current[3] = max(current[3], component_bottom)

        for region_index in indexes:
            region = regions[region_index]
            box = bounds[region_index]
            if box[2] > box[0] and box[3] > box[1]:
                right_edge = max(region.x + region.width, box[2])
                bottom_edge = max(region.y + region.height, box[3])
                region.x = min(region.x, box[0])
                region.y = min(region.y, box[1])
                region.width = right_edge - region.x
                region.height = bottom_edge - region.y
        for region_index in indexes:
            _separate_region(regions[region_index], local_labels, owners, region_index, (left, top))


def _layout_regions(binary: np.ndarray, reading_order: str,
                    labels: np.ndarray, stats: np.ndarray, projection_gap_scale: float,
                    fragment_gap_scale: float, minimum_ink_scale: float) -> list[CharacterRegion] | None:
    """
    先利用局部空白分组，再包围归属明确的完整墨迹。
    投影只指导分组，各列或行独立划分。
    首选方向在错落字形间没有贯通空隙时，再检查另一方向。
    """
    height, width = binary.shape
    if len(stats) <= 1:
        return []
    areas = stats[:, cv2.CC_STAT_AREA]
    min_area = max(16, int(binary.size * .00000008))
    valid = areas >= min_area
    valid[0] = False
    edge = ((stats[:, 0] == 0) | (stats[:, 1] == 0)
            | (stats[:, 0] + stats[:, 2] == width)
            | (stats[:, 1] + stats[:, 3] == height))
    valid[edge & (areas < max(512, min_area * 8))] = False
    if not np.any(valid):
        return []
    substantial = valid & (areas >= max(min_area, float(areas[valid].max()) * .08))
    glyph_size = max(8., float(np.percentile(np.maximum(stats[substantial, 2],
                                                       stats[substantial, 3]), 80)))
    primary = 0 if reading_order == "vertical_rl" else 1
    primary_profile = _ink_projection(binary, primary)
    primary_runs = _projection_runs(primary_profile, max(20, int(primary_profile.size * .025)),
                                    gap_scale=projection_gap_scale)
    if primary_runs:
        band_size = float(np.median([end - start for start, end in primary_runs]))
        # 左右偏旁分离时，整字可能远宽于单一连通域。
        # 用列宽估算纵排字尺度，用行高估算横排字尺度。
        glyph_size = max(glyph_size, min(band_size, glyph_size * 1.5))
    leaves = []

    def partition(box, depth=0):
        x0, y0, x1, y1 = box
        crop = binary[y0:y1, x0:x1]
        ink_count = int(primary_profile.sum(dtype=np.int64)) if depth == 0 else cv2.countNonZero(crop)
        if ink_count < round(max(500, int(binary.size * .00001)) * minimum_ink_scale):
            return
        profiles = tuple(primary_profile if depth == 0 and axis == primary else _ink_projection(crop, axis)
                         for axis in (0, 1))
        xp, yp = [np.flatnonzero(p >= max(12, int(p.max() * .04))) for p in profiles]
        # 局部分组接近正常字形尺寸时，内部空隙通常属于偏旁之间的空白。
        # 「施」「非」等笔画不相连的字应保留为一个字。
        fits_glyph = (len(xp) and len(yp) and xp[-1] - xp[0] + 1 <= glyph_size * 1.35
                      and yp[-1] - yp[0] + 1 <= glyph_size * 1.35)
        if depth < 10 and len(leaves) < 4096:
            for axis in (primary, 1 - primary):
                if fits_glyph and axis == primary:
                    continue
                profile = profiles[axis]
                other = profiles[1 - axis]
                occupied = np.flatnonzero(other)
                cross_size = occupied[-1] - occupied[0] + 1 if len(occupied) else 0
                # 用较大的笔画连通域限制另一轴参考尺寸，避免把长列当作字高。
                cross_size = min(cross_size, glyph_size * 1.5)
                if axis != primary:
                    # 沿阅读方向使用全页普通字的尺度抑制宽高偏差，防止宽扁字并入下一字，或细长字漏掉离散的顶部偏旁。
                    cross_size = min(max(cross_size, glyph_size * .9), glyph_size * 1.1)
                runs = _projection_runs(profile, max(20, int(profile.size * .025)),
                                        gap_scale=projection_gap_scale)
                runs = _merge_glyph_fragments(runs, cross_size, gap_scale=fragment_gap_scale)
                if not 2 <= len(runs) <= 128:
                    continue
                # 相邻投影区的空隙中点用于定位候选字，越界连通域之后会完整分配给一个字。
                cuts = [0] + [(a[1] + b[0]) // 2 for a, b in zip(runs, runs[1:])] + [len(profile)]
                spans = list(zip(cuts, cuts[1:]))
                if axis == 0 and reading_order == "vertical_rl":
                    spans.reverse()
                for lo, hi in spans:
                    child = (x0 + lo, y0, x0 + hi, y1) if axis == 0 else (x0, y0 + lo, x1, y0 + hi)
                    partition(child, depth + 1)
                return
        leaves.append(box)

    partition((0, 0, width, height))
    if not leaves:
        return None
    if len(leaves) == 1:
        ys, xs = np.nonzero(binary)
        if max(xs.max() - xs.min() + 1, ys.max() - ys.min() + 1) > glyph_size * 1.65:
            # 排布散乱且两轴都缺少明显空隙时，改用有范围限制的连通域分组，避免生成整页大小的字框。
            return None
    owner = np.full(len(stats), -1, dtype=np.int32)
    best = np.zeros(len(stats), dtype=np.int32)
    second = np.zeros(len(stats), dtype=np.int32)
    for index, (x0, y0, x1, y1) in enumerate(leaves):
        votes = np.bincount(labels[y0:y1, x0:x1].ravel(), minlength=len(stats))
        wins = votes > best
        second = np.where(wins, best, np.maximum(second, votes))
        owner[wins] = index
        best[wins] = votes[wins]
    boxes = []
    ambiguous = []
    kept_members = []
    for index in range(len(leaves)):
        members = np.flatnonzero((owner == index) & valid)
        if not len(members) or int(areas[members].sum()) < round(500 * minimum_ink_scale):
            continue
        main = members[areas[members] >= max(min_area, float(areas[members].max()) * .005)]
        core = stats[main]
        left, top = core[:, :2].min(axis=0)
        right = (core[:, 0] + core[:, 2]).max()
        bottom = (core[:, 1] + core[:, 3]).max()
        # 避免远处细小杂点把边界扩大到整个分组框。
        # 纳入邻近的离散笔画时保留完整连通域。
        candidates = stats[members]
        dx = np.maximum(np.maximum(left - candidates[:, 0] - candidates[:, 2],
                                   candidates[:, 0] - right), 0)
        dy = np.maximum(np.maximum(top - candidates[:, 1] - candidates[:, 3],
                                   candidates[:, 1] - bottom), 0)
        kept = members[(areas[members] >= max(min_area, float(areas[members].max()) * .005))
                       | (np.hypot(dx, dy) <= max(4, glyph_size * .08))]
        ink = stats[kept]
        boxes.append([int(ink[:, 0].min()), int(ink[:, 1].min()),
                      int((ink[:, 0] + ink[:, 2]).max()), int((ink[:, 1] + ink[:, 3]).max())])
        ambiguous.append(bool(np.any(second[kept] >= np.maximum(500, areas[kept] * .25))))
        kept_members.append(kept)
    padding = max(3, int(round(glyph_size * .025)))
    padded_boxes = [(max(0, left - padding), max(0, top - padding),
                    min(width, right + padding), min(height, bottom + padding))
                   for left, top, right, bottom in boxes]
    component_owners = np.full(len(stats), -1, dtype=np.int32)
    for index, members in enumerate(kept_members):
        component_owners[members] = index
    regions = []
    for index, (left, top, right, bottom) in enumerate(boxes):
        x0, y0 = max(0, left - padding), max(0, top - padding)
        x1, y1 = min(width, right + padding), min(height, bottom + padding)
        for other, (ol, ot, or_, ob) in enumerate(boxes):
            if other == index:
                continue
            if _overlap(y0, y1, ot, ob):
                if or_ <= left:
                    x0 = max(x0, (or_ + left) // 2)
                elif ol >= right:
                    x1 = min(x1, (right + ol) // 2)
            if _overlap(x0, x1, ol, or_):
                if ob <= top:
                    y0 = max(y0, (ob + top) // 2)
                elif ot >= bottom:
                    y1 = min(y1, (bottom + ot) // 2)
            # 交错或接触的字形用直边矩形可能无法安全分开。
            # 保留墨迹并提示人工核对。
            if _overlap(left, right, ol, or_) and _overlap(top, bottom, ot, ob):
                ambiguous[index] = True
        # 核心连通域虽不重叠，留白仍可能使矩形混入邻字笔画。
        # 这时尝试改用多边形。
        for other, (pol, pot, por, pob) in enumerate(padded_boxes):
            if other == index:
                continue
            if _overlap(x0, x1, pol, por) and _overlap(y0, y1, pot, pob):
                ambiguous[index] = True
        region = CharacterRegion(x0, y0, x1 - x0, y1 - y0, needs_review=ambiguous[index])
        if ambiguous[index]:
            _separate_region(region, labels, component_owners, index)
        regions.append(region)
    return regions or None


def segment_characters(alpha: np.ndarray, reading_order: str = "vertical_rl", *,
                       projection_gap_scale: float = 1.0, fragment_gap_scale: float = 1.0,
                       minimum_ink_scale: float = 1.0) -> list[CharacterRegion]:
    """
    从二值透明掩膜中提取保守字框。
    合并沿同一轴相邻的连通域，保留同字的离散点和断笔。
    分组只决定裁切边界。
    """
    mask = np.asarray(alpha)
    if mask.ndim != 2:
        raise ValueError("文字掩膜必须是单通道图像")
    return _segment_binary((mask > 0).astype(np.uint8), reading_order, projection_gap_scale,
                           fragment_gap_scale, minimum_ink_scale)


def _segment_binary(binary: np.ndarray, reading_order: str, projection_gap_scale: float = 1.0,
                    fragment_gap_scale: float = 1.0, minimum_ink_scale: float = 1.0):
    """使用已二值化的掩膜分组，供两套分字算法共用。"""
    height, width = binary.shape
    adaptive = _segment_long_page(binary, reading_order, projection_gap_scale,
                                  fragment_gap_scale, minimum_ink_scale)
    if adaptive is not None:
        return adaptive
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
    layout = _layout_regions(binary, reading_order, labels, stats, projection_gap_scale,
                             fragment_gap_scale, minimum_ink_scale)
    if layout is not None:
        return layout
    components: list[tuple[int, int, int, int, int]] = []
    page_area = height * width
    # 去背景后仍可能残留一到四像素的透明度杂点。
    # 面积足够且靠近笔画的离散点仍可与字形合并。
    min_area = max(16, int(page_area * 0.00000008))
    for index in range(1, count):
        x, y, w, h, area = map(int, stats[index, :5])
        if area < min_area:
            continue
        if (x == 0 or y == 0 or x + w == width or y + h == height) and area < max(512, min_area * 8):
            continue
        components.append((x, y, w, h, area))
    if not components:
        return []
    median_size = float(np.median([max(w, h) for _, _, w, h, _ in components]))
    # 局部布局路径先依空白合并离散笔画。
    # 回退的连通域分组需要避免误合并相邻完整字。
    gap = round(max(4, int(round(median_size * 0.22))) * fragment_gap_scale)
    parent, find, raw_union = _union_find(len(components))
    group_boxes = [[x, y, x + w, y + h] for x, y, w, h, _ in components]

    def union(left, right):
        left, right = find(left), find(right)
        a, b = group_boxes[left], group_boxes[right]
        merged = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
        # 仅凭短间隙无法区分偏旁和相邻字。
        # 限制分组合并后的总跨度，避免连锁扩张。
        if (merged[2] - merged[0] > max(median_size * 1.4, a[2] - a[0], b[2] - b[0])
                or merged[3] - merged[1] > max(median_size * 1.4, a[3] - a[1], b[3] - b[1])):
            return
        raw_union(left, right)
        group_boxes[find(left)] = merged
    median_area = float(np.median([item[4] for item in components]))
    # 常规分组之前，先把点、钩及短偏旁等离散小笔画归给附近的完整笔画。
    # 相近尺寸的相邻字形独立保留。
    small_limit = median_area * 0.35
    large_indexes = [index for index, item in enumerate(components)
                     if item[4] >= median_area * 0.75]
    for index, (x1, y1, w1, h1, area1) in enumerate(components):
        if area1 >= small_limit or not large_indexes:
            continue
        best = None
        best_distance = float("inf")
        for candidate in large_indexes:
            if candidate == index:
                continue
            x2, y2, w2, h2, _ = components[candidate]
            horizontal_overlap = _overlap(x1, x1 + w1, x2, x2 + w2)
            vertical_overlap = _overlap(y1, y1 + h1, y2, y2 + h2)
            horizontal_gap = max(x1 - (x2 + w2), x2 - (x1 + w1), 0)
            vertical_gap = max(y1 - (y2 + h2), y2 - (y1 + h1), 0)
            aligned = ((horizontal_overlap >= min(w1, w2) * 0.08 and
                        vertical_gap <= median_size * 0.55 * fragment_gap_scale) or
                       (vertical_overlap >= min(h1, h2) * 0.08 and
                        horizontal_gap <= median_size * 0.55 * fragment_gap_scale))
            if aligned:
                distance = horizontal_gap + vertical_gap
                if distance < best_distance:
                    best, best_distance = candidate, distance
        if best is not None:
            union(index, best)
    for left, (x1, y1, w1, h1, _) in enumerate(components):
        for right in range(left + 1, len(components)):
            x2, y2, w2, h2, _ = components[right]
            horizontal_overlap = _overlap(x1, x1 + w1, x2, x2 + w2)
            vertical_overlap = _overlap(y1, y1 + h1, y2, y2 + h2)
            horizontal_gap = max(x1 - (x2 + w2), x2 - (x1 + w1), 0)
            vertical_gap = max(y1 - (y2 + h2), y2 - (y1 + h1), 0)
            aligned_vertical = horizontal_overlap >= min(w1, w2) * 0.14 and vertical_gap <= gap
            aligned_horizontal = vertical_overlap >= min(h1, h2) * 0.14 and horizontal_gap <= gap
            if aligned_vertical or aligned_horizontal:
                union(left, right)
    groups: dict[int, list[tuple[int, int, int, int, int]]] = {}
    for index, component in enumerate(components):
        groups.setdefault(find(index), []).append(component)
    regions: list[CharacterRegion] = []
    for group in groups.values():
        # 过小的连通域组视为纸面残点。
        # 同字的离散点先与主笔画合并，再检查总面积。
        if sum(item[4] for item in group) < round(500 * minimum_ink_scale):
            continue
        x = min(item[0] for item in group)
        y = min(item[1] for item in group)
        right = max(item[0] + item[2] for item in group)
        bottom = max(item[1] + item[3] for item in group)
        # 连通域回退路径缺少规则网格间隙，因此保留更宽的保守余量。
        safety = max(8, int(round(median_size * 0.07)))
        regions.append(CharacterRegion(max(0, x - safety), max(0, y - safety),
                                       min(width, right + safety) - max(0, x - safety),
                                       min(height, bottom + safety) - max(0, y - safety)))
    if reading_order == "horizontal_lr":
        regions.sort(key=lambda item: (item.y, item.x))
    else:
        # 古籍竖排通常按列从右到左阅读。
        # 先按横向中心分列，再确定列内顺序。
        column_tolerance = max(8, int(round(median_size * 0.65)))
        columns: list[list[CharacterRegion]] = []
        for region in sorted(regions, key=lambda item: (-item.x, item.y)):
            center = region.x + region.width / 2
            column = next((column for column in columns
                           if abs(center - (column[0].x + column[0].width / 2)) <= column_tolerance), None)
            if column is None:
                columns.append([region])
            else:
                column.append(region)
        columns.sort(key=lambda column: -sum(item.x + item.width / 2 for item in column) / len(column))
        regions = [item for column in columns for item in sorted(column, key=lambda item: item.y)]
    return regions


def recognize_regions(image: Image.Image, regions: list[CharacterRegion], min_score: float = 0.50,
                      progress_callback=None) -> bool:
    """
    使用固定的 PP-OCRv6 模型识别，结果通过置信度检查后自动确认。
    识别失败交给桌面任务报告。
    变换仅施加于临时识别裁切图。
    """
    from .ocr import get_recognizer, is_single_cjk, prepare_character, MODEL_NAME

    if not regions:
        return True

    def progress(value, message):
        if progress_callback:
            progress_callback(value, message)

    engine = get_recognizer(lambda value, message: progress(int(value * 0.18), message))

    def run_pass(indices, mode, start, span):
        found = {}
        for offset in range(0, len(indices), engine.batch_size):
            selected = indices[offset:offset + engine.batch_size]
            images, owners = [], []
            for index in selected:
                candidate = prepare_character(image, regions[index], mode)
                if candidate is not None:
                    images.append(candidate)
                    owners.append(index)
            if images:
                predictions = engine.recognize(images)
                if len(predictions) != len(owners):
                    raise RuntimeError("文字识别引擎返回的结果数量不正确")
                found.update(zip(owners, predictions))
            done = min(offset + engine.batch_size, len(indices))
            progress(start + int(span * done / max(1, len(indices))),
                     f"{MODEL_NAME}：{'识别' if mode == 'square' else '复核'} {done}/{len(indices)} 个文字")
        return found

    best = run_pass(list(range(len(regions))), "square", 18, 48)
    # 只对低置信结果用相同模型重试。
    # 保留原字框四周的空白有助于识别离散或较细的笔画。
    pending = [i for i in range(len(regions))
               if not is_single_cjk(best.get(i, ("", 0.0))[0]) or best.get(i, ("", 0.0))[1] < 0.90]
    for mode, start in (("cell", 66), ("tight", 82)):
        alternatives = run_pass(pending, mode, start, 16)
        for index, (text, score) in alternatives.items():
            old_text, old_score = best.get(index, ("", 0.0))
            # 置信度只略有差异时，保留首选字形，避免误换成生僻字或异体字。
            if is_single_cjk(text) and (not is_single_cjk(old_text)
                    or text == old_text and score > old_score or score > old_score + 0.04):
                best[index] = (text, score)

    for index, region in enumerate(regions):
        text, score = best.get(index, ("", 0.0))
        if is_single_cjk(text) and np.isfinite(score) and score >= min_score:
            # 字典原生支持繁体字与异体字，保留歧义字形的原识别结果。
            region.label = text
            region.recognition_score = score
            region.status = "已确认"
    progress(100, f"{MODEL_NAME}：文字识别完成")
    return True


def crop_character(image: Image.Image, region: CharacterRegion, margin: int = 8) -> Image.Image:
    """裁切单字，并保留源图颜色和透明度。"""
    expanded = region.expanded(margin, image.width, image.height)
    crop = image.crop((expanded.x, expanded.y,
                      expanded.x + expanded.width, expanded.y + expanded.height))
    if crop.mode != "RGBA":
        converted = crop.convert("RGBA")
        crop.close()
        crop = converted
    if region.boundary_mode == "polygon" and region.polygon:
        polygons = region.polygon
        if isinstance(polygons[0][0], (int, float)):
            polygons = [polygons]
        with (_polygon_mask(crop.size, polygons, (expanded.x, expanded.y)) as mask,
              crop.getchannel("A") as source_alpha,
              ImageChops.multiply(source_alpha, mask) as alpha):
            crop.putalpha(alpha)
    elif margin and region.needs_review:
        # 交错边界尚未解决时，留白只扩展透明区域。
        with crop.getchannel("A") as source_alpha:
            box = (region.x - expanded.x, region.y - expanded.y,
                   region.x + region.width - expanded.x, region.y + region.height - expanded.y)
            with source_alpha.crop(box) as inside, Image.new("L", crop.size) as alpha:
                alpha.paste(inside, box[:2])
                crop.putalpha(alpha)
    return crop


def safe_label(label: str, fallback: str = "未识别") -> str:
    label = str(label).strip() or fallback
    label = re.sub(r'[\\/:*?"<>|\r\n]+', "_", label)
    return label[:80] or fallback


CHARACTER_CROP_VERSION = 5
# 需要重新生成候选字框时递增分割版本。
# 边界格式变化时，旧校对记录的文字可能仍有效，因此分割版本独立于像素缓存版本。
SEGMENTATION_VERSION = 7


def effective_character_image(image: Image.Image) -> tuple[Image.Image, bool]:
    """
    在分析、预览和导出之间复用精确去杂结果。
    缓存键包含每个 RGBA 像素、尺寸和算法版本。
    缓存只保存压缩的透明通道数据。
    """
    rgba = image.convert("RGBA")
    key = (CHARACTER_CROP_VERSION, rgba.size, hashlib.sha256(rgba.tobytes()).digest())
    entry = CLEANUP_CACHE.get(key)
    if entry is not None:
        if entry.alpha is not None:
            with Image.frombytes("L", rgba.size, zlib.decompress(entry.alpha)) as alpha:
                rgba.putalpha(alpha)
            # 透明度变化时原流程会新建图像，缓存命中时复现该图像的元数据和像素。
            rgba.info.clear()
        return rgba, entry.uncertain
    try:
        with rgba.getchannel("A") as alpha:
            original_alpha = alpha.tobytes()
        result, uncertain = _analyze_character_image(rgba)
        with result.getchannel("A") as alpha:
            cleaned_alpha = alpha.tobytes()
        compressed = zlib.compress(cleaned_alpha, 1) if cleaned_alpha != original_alpha else None
        CLEANUP_CACHE.put(key, CleanupDecision(compressed, uncertain))
        return result, uncertain
    except BaseException:
        rgba.close()
        raise


def _analyze_character_image(rgba: Image.Image) -> tuple[Image.Image, bool]:
    """
    只清除能够确定的远处杂点。
    以较大的连通域组成参考字形，并按实际笔画距离、笔宽与字形尺寸估算判定范围。
    支持多偏旁、浅色和离散笔画。
    归属不明的远端组件保留并提示复核。
    """
    arr = np.asarray(rgba)
    alpha = arr[:, :, 3]
    if not np.any(alpha) or np.all(alpha == 255):
        return rgba, False
    gray = cv2.cvtColor(arr[:, :, :3], cv2.COLOR_RGB2GRAY)
    appearance = (255 - gray.astype(np.float32)) * (alpha.astype(np.float32) / 255)
    count, labels, stats, _ = cv2.connectedComponentsWithStats((alpha > 0).astype(np.uint8), 8)
    mass = np.bincount(labels.ravel(), weights=appearance.ravel(), minlength=count)
    mass[0] = 0
    dominant = int(np.argmax(mass))
    if dominant == 0 or mass[dominant] <= 0:
        return rgba, True
    areas = stats[:, cv2.CC_STAT_AREA]
    maxima = np.zeros(count, dtype=np.float32)
    np.maximum.at(maxima, labels.ravel(), appearance.ravel())
    reference = float(np.percentile(appearance[labels == dominant], 75))
    mean = mass / np.maximum(areas, 1)
    # 所有有实质大小的部件都参与建立参考组，包括独立偏旁和浅色点。
    # 这些阈值仅用于选取参考组。
    seeds = ((areas >= max(4, areas[dominant] * .004))
             & (mass >= mass[dominant] * .002)
             & ((mean >= max(1, reference * .12)) | (maxima >= max(2, reference * .4))))
    seeds[dominant] = True
    seeds[0] = False
    core = seeds[labels]
    core_area = int(areas[seeds].sum())
    core_stats = stats[seeds]
    left, top = core_stats[:, 0].min(), core_stats[:, 1].min()
    right = (core_stats[:, 0] + core_stats[:, 2]).max()
    bottom = (core_stats[:, 1] + core_stats[:, 3]).max()
    # 在掩膜外围补背景，确保笔画紧贴裁切边界时仍能计算到背景的距离。
    inside = cv2.distanceTransform(np.pad(core.astype(np.uint8), 1), cv2.DIST_L2, 3)[1:-1, 1:-1]
    stroke_width = max(1.0, 2 * float(np.percentile(inside[core], 75)))
    protection = max(2.0, stroke_width, max(right - left, bottom - top) * .06)
    del inside
    distance = cv2.distanceTransform((~core).astype(np.uint8), cv2.DIST_L2, 3)
    nearest = np.full(count, np.inf, dtype=np.float32)
    np.minimum.at(nearest, labels.ravel(), distance.ravel())
    del distance
    # 只把极小孤立区域归为深色杂点。
    # 较大的远端标记即使扩大裁切范围也保留。
    tiny_area = min(core_area * .0005, stroke_width * stroke_width * .03)
    tiny_ink = core_area * max(64.0, reference) * .00025
    tiny_extent = max(1.0, stroke_width * .35)
    keep = seeds.copy()
    uncertain = False
    for component in range(1, count):
        if keep[component]:
            continue
        # 优先检查距离，靠近笔画的杂点、浅边和离散像素均保留。
        if nearest[component] <= protection:
            keep[component] = True
            continue
        x, y, w, h, area = stats[component]
        peripheral = x + w <= left or x >= right or y + h <= top or y >= bottom
        invisible = maxima[component] < min(6.0, max(1.0, reference * .035))
        microscopic = (area <= tiny_area and mass[component] <= tiny_ink
                       and max(w, h) <= tiny_extent)
        # 字形内部的孤立区域可能是离散笔画，只自动删除远离字形且位于外围的杂点。
        remove = peripheral and (invisible or microscopic)
        keep[component] = not remove
        uncertain |= not remove
    keep_pixels = keep[labels]
    if np.any((alpha > 0) & ~keep_pixels):
        cleaned = arr.copy()
        cleaned[~keep_pixels, 3] = 0
        rgba.close()
        rgba = Image.fromarray(cleaned)
    return rgba, uncertain


def trim_character_transparency(image: Image.Image, margin_percent: float = 10.0,
                               extra_margin: int = 0, *, review_callback=None) -> Image.Image:
    """
    裁去外围透明区并添加等比例留白。
    计算透明度边界前保守去除远处杂点，保留字内透明孔洞。
    按宽高分别计算边距，并加到新透明画布上。
    """
    rgba, uncertain = effective_character_image(image)
    if review_callback:
        review_callback(uncertain)
    alpha = rgba.getchannel("A")
    bbox = alpha.getbbox()
    if bbox is None:
        alpha.close()
        return rgba
    cropped = rgba.crop(bbox)
    rgba.close()
    alpha.close()
    margin_percent = max(0.0, min(100.0, float(margin_percent)))
    extra_margin = max(0, int(extra_margin))
    margin_x = max(0, int(np.ceil(cropped.width * margin_percent / 100.0))) + extra_margin
    margin_y = max(0, int(np.ceil(cropped.height * margin_percent / 100.0))) + extra_margin
    if margin_x == 0 and margin_y == 0:
        return cropped
    result = Image.new("RGBA", (cropped.width + 2 * margin_x,
                                 cropped.height + 2 * margin_y), (0, 0, 0, 0))
    # 直接复制 RGBA 数据，同时保留透明度与原有墨色。
    result.paste(cropped, (margin_x, margin_y))
    cropped.close()
    return result


def export_character_regions(
    image: Image.Image,
    regions: list[CharacterRegion],
    destination: Path,
    source_stem: str,
    output_format: str = "tif",
    margin: int = 8,
    margin_percent: float | None = None,
    dpi: tuple[float, float] = (300, 300),
    white_background: bool = False,
    include_pending: bool = True,
    progress_callback=None,
    source_dpi: tuple[float, float] | None = None,
    use_output_dpi: bool = False,
) -> list[Path]:
    """将已校对的字形直接导出到所选目录。"""
    fmt = normalize_format(output_format)
    destination.mkdir(parents=True, exist_ok=True)
    output: list[Path] = []
    selected = [(index, region) for index, region in enumerate(regions, 1)
                if include_pending or region.status == "已确认"]
    total = max(1, len(selected))
    for done, (index, region) in enumerate(selected, 1):
        label = safe_label(region.label)
        path = destination / f"{label}-{source_stem}-{index:03d}.{fmt}"
        if margin_percent is None:
            # 兼容仍使用像素留白参数的调用方。
            # 界面显式传入百分比，使用裁切透明区后再留白的流程。
            trimmed = crop_character(image, region, margin)
        else:
            crop = crop_character(image, region, 0)
            trimmed = trim_character_transparency(crop, margin_percent, margin)
            crop.close()
        try:
            if use_output_dpi and source_dpi is not None:
                size = (max(1, round(trimmed.width * dpi[0] / source_dpi[0])),
                        max(1, round(trimmed.height * dpi[1] / source_dpi[1])))
                if size != trimmed.size:
                    resized = trimmed.resize(size, Image.Resampling.LANCZOS)
                    trimmed.close()
                    trimmed = resized
            export_image(trimmed, path, fmt, white_background, dpi)
        finally:
            trimmed.close()
        output.append(path)
        if progress_callback:
            progress_callback(int(done * 100 / total), f"正在导出第 {done}/{total} 个文字")
    return output
