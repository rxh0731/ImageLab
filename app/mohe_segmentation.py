"""摩诃般若密排扫描分字：沿列寻找字间缝隙，支持错落排布。"""
from math import ceil

import cv2
import numpy as np
from PIL import Image

from .baseline_v1.segmentation import (CharacterRegion, _fit_separating_polygon, crop_character as _crop,
                                       effective_character_image, recognize_regions, segment_characters as _fallback,
                                       trim_character_transparency)


SEGMENTATION_VERSION = 23


def crop_character(image, region, margin=8):
    """裁切时只在确定的字框外加透明留白，避免带入密排邻字。"""
    crop = _crop(image, region, 0)
    if margin <= 0:
        return crop
    expanded = region.expanded(margin, image.width, image.height)
    try:
        result = Image.new("RGBA", (expanded.width, expanded.height))
        result.paste(crop, (region.x - expanded.x, region.y - expanded.y))
        return result
    finally:
        crop.close()


def _pitch(profile, minimum=6, maximum=180):
    """利用投影重复周期估算字距，拒绝缺少规律的页面。"""
    occupied = np.flatnonzero(profile > profile.max(initial=0) * .08)
    if occupied.size < 30:
        return None
    first, last = int(occupied[0]), int(occupied[-1]) + 1
    values = profile[first:last].astype(np.float64)
    values -= values.mean()
    energy = np.dot(values, values)
    if not energy:
        return None
    max_lag = min(len(values) // 4, maximum)
    if max_lag < minimum:
        return None
    size = 1 << (2 * len(values) - 1).bit_length()
    transformed = np.fft.rfft(values, size)
    correlation = np.fft.irfft(abs(transformed) ** 2, size)[:max_lag+2] / energy
    peaks = [i for i in range(minimum, max_lag + 1)
             if correlation[i] >= correlation[i - 1] and correlation[i] > correlation[i + 1]]
    best = max((correlation[i] for i in peaks), default=0.)
    if best < .23:
        return None
    i = next(i for i in peaks if correlation[i] >= max(.23, best * .78))
    left, mid, right = correlation[i - 1:i + 2]
    lag = i + .5 * (left - right) / (left - 2 * mid + right)
    return float(lag), first, last


def _centers(profile, estimate):
    """估计投影的公共字间相位，得到覆盖正文的预期分隔位置。"""
    pitch, first, last = estimate
    lo, hi = first + pitch, last - pitch
    phase = np.arange(max(8, round(pitch * 2))) * pitch / max(8, round(pitch * 2))
    probes = first + phase[:, None] + pitch * np.arange(max(3, ceil((last - first) / pitch)))
    # 优先找持续低墨的缝，而不是撞上一个偏旁内部很窄的空隙。
    smooth = cv2.GaussianBlur(profile.astype(np.float64)[None, :], (0, 1), pitch * .075)[0]
    samples = np.interp(probes, np.arange(len(profile)), smooth)
    valid = (probes >= lo) & (probes <= hi)
    scores = (samples * valid).sum(axis=1) / np.maximum(1, valid.sum(axis=1))
    origin = first + phase[np.argmin(scores)]
    limits = origin + pitch * np.arange(-2, ceil((last - origin) / pitch) + 3)
    return limits[(limits > first - pitch * 1.15) & (limits < last + pitch * 1.15)]


def _cuts(profile, centers, pitch, freedom):
    """在格距约束下寻找墨量最少的边界，避免整列相邻字被连成一框。"""
    radius = max(1, round(pitch * freedom))
    smooth = (np.roll(profile, 1) + 2. * profile + np.roll(profile, -1)) * .25
    penalty = max(1., np.percentile(profile, 90)) * .09
    result = []
    for center in centers:
        at = round(center)
        if not 0 < at < len(profile):
            result.append(min(len(profile), max(0, at)))
            continue
        candidates = np.arange(max(1, at - radius), min(len(profile), at + radius + 1))
        score = smooth[candidates] + penalty * ((candidates - center) / radius) ** 2
        result.append(int(candidates[np.argmin(score)]))
    return sorted(set(result))


def _column_seam(ink, cut, radius):
    """沿纵向寻找避墨路径，每一段只能小步偏移，防止绕进邻字中心。"""
    height, width = ink.shape
    left, right = max(0, cut - radius), min(width, cut + radius)
    if not 0 < left < right < width:
        return np.full(height, cut, dtype=np.float32)
    step = 4
    nodes = np.arange(0, height, step)
    band = ink[:, left - 1:right + 1].astype(np.float32)
    # 穿过两侧都有墨的位置代价最高，沿笔画外沿移动的代价较小。
    cost = np.add.reduceat(4 * band[:, :-1] * band[:, 1:] + 1.5 * (band[:, :-1] + band[:, 1:]),
                           nodes, axis=0)
    cost += .45 * ((np.arange(left, right + 1) - cut) / radius) ** 2
    parents = np.zeros(cost.shape, dtype=np.int8)
    previous = cost[0]
    extended = np.full(cost.shape[1] + 4, np.inf)
    neighbors = np.lib.stride_tricks.sliding_window_view(extended, 5)
    movement = np.array([.60, .16, 0., .16, .60])
    columns = np.arange(cost.shape[1])
    for row in range(1, len(cost)):
        extended[2:-2] = previous
        choices = neighbors + movement
        indices = choices.argmin(axis=1)
        parents[row] = indices - 2
        previous = cost[row] + choices[columns, indices]
    path = np.empty(len(cost), dtype=np.int32)
    index = previous.argmin()
    for row in range(len(cost) - 1, -1, -1):
        path[row] = index + left
        index += int(parents[row, index])
    return np.interp(np.arange(height), nodes, path).astype(np.float32)


def _keep_connected_strokes(ink, centers, proposed, radius):
    """按原图连通笔画限定分隔线，降低两侧字形互相截断笔锋的风险。"""
    count, labels = cv2.connectedComponents(ink.astype(np.uint8), connectivity=8)
    rows, columns = np.nonzero(labels)
    if not len(rows):
        return proposed
    components = labels[rows, columns]
    on_left = columns < centers[rows]
    left_votes = np.bincount(components[on_left], minlength=count)
    right_votes = np.bincount(components[~on_left], minlength=count)
    total = left_votes + right_votes
    # 只有归属足够明确的连通笔画才整段移回原字，避免把粘连的两个字判给同一边。
    to_left = (left_votes > 0) & (left_votes >= total * .84)
    to_right = (right_votes > 0) & (right_votes >= total * .84)
    left = to_left[components]
    right = to_right[components]
    lower = np.maximum(1, centers - radius)
    upper = np.minimum(ink.shape[1] - 1, centers + radius)
    np.maximum.at(lower, rows[left], columns[left] + 1)
    np.minimum.at(upper, rows[right], columns[right])
    feasible = lower <= upper
    # 窄缝只要求两边墨点各归其位；有空隙时再离墨点多留一像素。
    inset = upper - lower >= 2
    path = np.clip(proposed, lower + inset, upper - inset)
    return np.where(feasible, path, proposed)


def _refine_column_seam(mask, seam, radius):
    """在原图分辨率把切线从笔锋移到附近的字间空隙。"""
    height, width = mask.shape
    centers = np.rint(seam).astype(np.int32)
    if radius < 1 or width < 3 or not np.any((centers > 0) & (centers < width)):
        return centers
    rows = np.arange(height)
    safe_centers = centers.clip(1, width - 1)
    collision = ((mask[rows, safe_centers - 1] != 0) | (mask[rows, safe_centers] != 0))
    if not collision.any():
        return centers
    active = cv2.dilate(collision.astype(np.uint8)[:, None],
                        np.ones((radius * 2 + 1, 1), dtype=np.uint8)).reshape(-1) > 0
    offsets = np.arange(-radius, radius + 1)
    refined = centers.copy()
    for start, end in zip(np.flatnonzero(active & ~np.r_[False, active[:-1]]),
                          np.flatnonzero(active & ~np.r_[active[1:], False])):
        selected_rows = np.arange(start, end + 1)
        candidates = np.clip(centers[selected_rows, None] + offsets, 1, width - 1)
        cost = np.zeros(candidates.shape, dtype=np.float32)
        for dy in range(-2, 3):
            nearby_rows = np.clip(selected_rows + dy, 0, height - 1)
            for dx in range(-2, 3):
                cost += mask[nearby_rows[:, None], np.clip(candidates + dx, 0, width - 1)] != 0
        cost += np.abs(offsets)[None, :] * .12
        chosen = offsets[cost.argmin(axis=1)]
        # 中值平滑避免切线沿单个噪点来回折返，同时保留真实的斜向转折。
        padded = np.pad(chosen, (2, 2), mode="edge")
        smooth = np.median(np.lib.stride_tricks.sliding_window_view(padded, 5), axis=1)
        proposed = np.clip(centers[selected_rows] + smooth.astype(np.int32), 1, width - 1)
        # 局部窗口向两侧和上下留出足够范围，确保连通域包含笔身，归属由笔身决定。
        top, bottom = max(0, start - radius), min(height, end + radius + 1)
        left = max(0, int(centers[top:bottom].min()) - 3 * radius)
        right = min(width, int(centers[top:bottom].max()) + 3 * radius + 1)
        local = mask[top:bottom, left:right] != 0
        local_guess = centers[top:bottom].copy() - left
        local_guess[start - top:end - top + 1] = proposed - left
        path = _keep_connected_strokes(local, centers[top:bottom] - left, local_guess, radius)
        refined[selected_rows] = path[start - top:end - top + 1] + left
    return refined


def _character_cuts(column, pitch, freedom):
    """沿当前列联合寻找字间线，允许字距变化，不绑定全页行位。"""
    profile = column.sum(axis=1)
    occupied = np.flatnonzero(profile)
    if not occupied.size:
        return []
    clearance = max(2, round(pitch * .09))
    first = max(0, int(occupied[0]) - clearance)
    last = min(len(profile), int(occupied[-1]) + 1 + clearance)
    if last - first <= pitch * .86:
        return [first, last]

    # 给中部经过实心笔画的切线更高代价，并优先取空隙中间，避免与笔锋贴边。
    typical_ink = max(1., np.percentile(profile[occupied], 75))
    cross = np.count_nonzero(column[1:] & column[:-1], axis=1)
    edges = np.pad((profile[1:] + profile[:-1]) * .5, 1)
    near = cv2.GaussianBlur(edges[None, :], (0, 1), max(.8, pitch * .035))[0]
    cut_cost = (np.pad(cross, 1) * 3.5 + edges * .85 + near * 1.2) / typical_ink + .12
    # 字距是软约束。整体选一组连续切线，避免先误切一个偏旁后使上下字都偏位。
    radius = max(.36, freedom + .18)
    distances = np.arange(max(2, round(pitch * (1 - radius))), round(pitch * 1.58) + 1)
    spacing = 3.2 * (distances / pitch - 1) ** 2
    rows = np.arange(len(profile))
    next_ink = np.minimum.accumulate(np.where(profile, rows, len(profile))[::-1])[::-1]
    previous_ink = np.maximum.accumulate(np.where(profile, rows, -1))
    scores = np.full(last + 1, np.inf)
    previous = np.full(last + 1, first, dtype=np.int32)
    scores[first] = 0.
    for end in range(first + 1, last + 1):
        count = min(len(distances), end - first - distances[0] + 1)
        if count > 0:
            lengths = distances[:count]
            starts = end - lengths
            penalties = spacing[:count]
            # 列首、列尾可能是较矮的字，允许额外的空白距离由端点承担。
            if end == last or starts[-1] == first:
                at_edge = (starts == first) | (end == last)
                penalties = np.where(at_edge & (lengths < pitch), penalties * .35, penalties)
            # 一框墨迹明显高于典型字距时，提高代价，避免把下一字的起笔带进来。
            span = (previous_ink[end - 1] - next_ink[starts] + 1) / pitch
            alternatives = scores[starts] + penalties + 2.4 * np.maximum(0., span - .94)
            best = int(alternatives.argmin())
            scores[end] = alternatives[best] + (cut_cost[end] if end < last else 0.)
            previous[end] = starts[best]
        if end - first < distances[0] and end < last and profile[first:end].any():
            scores[end] = cut_cost[end] + .65
        if end == last:
            tail = np.arange(max(first, last - distances[0] + 1), last)
            if tail.size:
                best = tail[scores[tail].argmin()]
                if scores[best] + .65 < scores[end]:
                    previous[end] = best

    cuts = [last]
    while cuts[-1] > first:
        cuts.append(int(previous[cuts[-1]]))
    return cuts[::-1]


def _row_seam(mask, cut, left, right, radius, left_edge, right_edge):
    """先检查直线能否通过，确有上下笔画交错时才寻找折线。"""
    if radius < 2 or not 1 <= cut < len(mask):
        return cut
    x = np.arange(left, right)
    start, stop = max(0, cut - radius - 1), min(len(mask), cut + radius + 1)
    ink = ((mask[start:stop, left:right] > 0)
           & (x >= left_edge[start:stop, None]) & (x < right_edge[start:stop, None]))
    at = cut - start
    cross = np.count_nonzero(ink[at - 1] & ink[at])
    if not cross:
        return cut
    path = np.rint(_column_seam(ink.T, at, radius)).astype(np.int32)
    if np.count_nonzero(ink[path - 1, x - left] & ink[path, x - left]) >= cross:
        return cut
    return path + start


def _cell_region(mask, top, bottom, left_edge, right_edge, padding, *, row_left=0, top_edge=None,
                 bottom_edge=None, separation_clearance=3):
    """框定格内墨迹；与邻字交错时以折线隔开，不额外处理墨色。"""
    left = int(left_edge.min())
    right = int(right_edge.max())
    cell = mask[top:bottom, left:right]
    if not cell.size:
        return None
    columns = np.arange(left, right)
    inside = (columns >= left_edge[:, None]) & (columns < right_edge[:, None])
    if top_edge is not None:
        offset = slice(left - row_left, right - row_left)
        upper = top_edge if np.isscalar(top_edge) else top_edge[offset]
        lower = bottom_edge if np.isscalar(bottom_edge) else bottom_edge[offset]
        rows = np.arange(top, bottom)[:, None]
        inside &= (rows >= upper) & (rows < lower)
    x, y, w, h = cv2.boundingRect(cv2.bitwise_and(cell, cell, mask=inside.view(np.uint8)))
    if not w or not h:
        return None
    x0, y0 = max(0, x - padding), max(0, y - padding)
    x1, y1 = min(cell.shape[1], x + w + padding), min(cell.shape[0], y + h + padding)
    region = CharacterRegion(left + x0, top + y0, x1 - x0, y1 - y0)
    ink = cell[y0:y1, x0:x1] != 0
    allowed = inside[y0:y1, x0:x1]
    foreign = ink & ~allowed
    if foreign.any():
        # 取切线围成的区域边缘，保留笔画间正常的留白。
        clearances = tuple(range(max(3, separation_clearance), 2, -2)) + (3, 1, 0)
        points = _fit_separating_polygon(ink & allowed, foreign, clearances)
        if points:
            region.polygon = [[region.x + x, region.y + y] for x, y in points]
        else:
            contours, _ = cv2.findContours(allowed.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            polygons = [(contour.reshape(-1, 2) + [region.x, region.y]).tolist() for contour in contours]
            region.polygon = polygons[0] if len(polygons) == 1 else polygons
        region.boundary_mode = "polygon"
    return region


def segment_characters(alpha, reading_order="vertical_rl", *, projection_gap_scale=1.,
                       fragment_gap_scale=1., minimum_ink_scale=1.):
    """按样图实际字距分割正文，裁切边界仍使用原像素坐标。"""
    mask = np.asarray(alpha)
    if mask.ndim != 2:
        raise ValueError("文字掩膜必须是单通道图像。")
    if not mask.size or not np.any(mask):
        return []
    # 统一用纵向路径找字间缝，横排时交换两轴后计算。
    horizontal = reading_order == "horizontal_lr"
    if horizontal:
        mask = mask.T
    height, width = mask.shape
    stride = max(1, ceil(max(width, height) / 4800))
    step_x, step_y = ceil(width / stride), ceil(height / stride)
    if stride == 1:
        ink = mask > 0
    else:
        # 支持透明度图，也支持调用者直接传入布尔或零一掩膜。
        source = mask if mask.dtype == np.uint8 else np.asarray(mask != 0, dtype=np.uint8) * 255
        if source.max() <= 1:
            source = source * 255
        ink = cv2.resize(source, (step_x, step_y), interpolation=cv2.INTER_AREA) > 16
    x_profile, y_profile = ink.sum(axis=0), ink.sum(axis=1)
    x_pitch = _pitch(x_profile)
    if not x_pitch:
        return _fallback(mask.T if horizontal else mask, reading_order, projection_gap_scale=projection_gap_scale,
                         fragment_gap_scale=fragment_gap_scale, minimum_ink_scale=minimum_ink_scale)
    freedom = min(.36, max(.12, .26 * projection_gap_scale))
    x_cuts = _cuts(x_profile, _centers(x_profile, x_pitch), x_pitch[0], freedom)
    sx, sy = width / step_x, height / step_y
    # 限制估计范围，防止把偏旁间隔或跨两个字的周期当作单字间距。
    estimate = x_pitch[0] * sx / sy
    y_pitch = _pitch(y_profile, max(6, ceil(estimate * .65)), round(estimate * 1.45))
    page_pitch = y_pitch[0] if y_pitch else estimate
    seam_radius = max(2, round(x_pitch[0] * min(.24, freedom * .90)))
    seams = [_column_seam(ink, cut, seam_radius) for cut in x_cuts]
    y_source = (np.arange(height) + .5) / sy - .5
    full_seams = [np.rint(np.interp(y_source, np.arange(step_y), seam) * sx).astype(np.int32).clip(0, width)
                  for seam in seams]
    if stride > 1:
        radius = max(2, min(10, round(seam_radius * sx * .45)))
        full_seams = [_refine_column_seam(mask, seam, radius) for seam in full_seams]
    small_x = np.arange(step_x)
    character_pitch = min(x_pitch[0] * sx, page_pitch * sy)
    pad = max(2, round(character_pitch * .12 * fragment_gap_scale))
    separation_clearance = max(3, round(character_pitch * .045 * fragment_gap_scale))
    regions = []
    columns = range(len(x_cuts) - 1)
    for c in columns if horizontal else reversed(columns):
        left_seam, right_seam = np.rint(seams[c]).astype(int), np.rint(seams[c + 1]).astype(int)
        xl, xr = left_seam.min(), right_seam.max()
        column = ink[:, xl:xr] & (small_x[xl:xr] >= left_seam[:, None]) & (small_x[xl:xr] < right_seam[:, None])
        profile = column.sum(axis=1)
        local_pitch = _pitch(profile, max(6, ceil(page_pitch * .80)), round(page_pitch * 1.20))
        pitch = local_pitch[0] if local_pitch else page_pitch
        minimum_ink = max(5, round(x_pitch[0] * pitch * .006 * minimum_ink_scale))
        y_cuts = _character_cuts(column, pitch, freedom)
        column_ink = np.r_[0, np.cumsum(profile)]
        left_edge, right_edge = full_seams[c:c + 2]
        left, right = int(left_edge.min()), int(right_edge.max())
        cuts = [round(y * sy) for y in y_cuts]
        paths = cuts.copy()
        for index in range(1, len(cuts) - 1):
            cut = cuts[index]
            radius = min(round(pitch * sy * .14), (cut - cuts[index - 1]) // 3, (cuts[index + 1] - cut) // 3)
            paths[index] = _row_seam(mask, cut, left, right, radius, left_edge, right_edge)
        for index, (yt, yb) in enumerate(zip(y_cuts, y_cuts[1:])):
            if column_ink[yb] - column_ink[yt] >= minimum_ink:
                upper, lower = paths[index:index + 2]
                top, bottom = int(np.min(upper)), int(np.max(lower))
                region = _cell_region(mask, top, bottom, left_edge[top:bottom], right_edge[top:bottom],
                                      pad, row_left=left, top_edge=upper, bottom_edge=lower,
                                      separation_clearance=separation_clearance)
                if region is not None:
                    regions.append(region)
    if horizontal:
        for region in regions:
            region.x, region.y = region.y, region.x
            region.width, region.height = region.height, region.width
            if region.polygon:
                if isinstance(region.polygon[0][0], list):
                    region.polygon = [[[y, x] for x, y in polygon] for polygon in region.polygon]
                else:
                    region.polygon = [[y, x] for x, y in region.polygon]
    return regions
