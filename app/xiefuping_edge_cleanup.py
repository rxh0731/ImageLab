"""谢福平手书的边缘清理修正版，保留旧版抠图流程。"""
from functools import partial

import cv2
import numpy as np

from .processing import process_image as _process_image
from .xiefuping_cleanup import remove_distant_specks

SUPPORTS_RESULT_SINK = True


def _remove_edge_strip_lines(page, cross_scale, along_scale):
    """仅检查窄边带；以内侧笔画支撑和多段细线证据保护贴边文字。"""
    length, width = page.shape
    band = min(round(32 * cross_scale), round(width * .015))
    if band < 4 or length < 128 * along_scale:
        return
    strip = page[:, :band]
    _, labels, stats, _ = cv2.connectedComponentsWithStats(strip, connectivity=8)
    x, y, w, h, area = stats.T
    thin = max(2, min(round(20 * cross_scale), band - 2))
    # 接触边带内沿的连通域可能延伸到文字主体，始终保留。
    candidates = (w <= thin) & (x + w < band)
    candidates[0] = False
    anchors = (candidates & (x <= max(1, round(8 * cross_scale)))
               & (h >= max(128 * along_scale, length * .03)) & (h >= w * 16))
    indices = np.flatnonzero(anchors)
    if not len(indices):
        return
    span = int(np.max(y[indices] + h[indices]) - np.min(y[indices]))
    # 单个孤立的细长笔画不足以判为杂线；需要连续长线或多段沿边分布的证据。
    repeated = (len(indices) >= 2 and np.sum(h[indices]) >= length * .12 and span >= length * .20)
    if not repeated and np.max(h[indices]) < length * .90:
        return

    gap = max(2, round(96 * along_scale))
    groups = []
    end = -gap - 1
    for index in sorted(np.flatnonzero(candidates), key=lambda value: y[value]):
        start, stop = int(y[index]), int(y[index] + h[index])
        if not groups or start > end + gap:
            groups.append([])
        groups[-1].append(index)
        end = max(end, stop)

    support_area = max(4, round(16 * cross_scale * along_scale))
    protected = ~candidates & (area >= support_area)
    protected[0] = False
    clearance = max(2, round(96 * cross_scale))
    removed = np.zeros(len(stats), dtype=bool)
    for group in groups:
        if not np.any(anchors[group]):
            continue
        start = max(0, int(np.min(y[group])) - gap)
        stop = min(length, int(np.max(y[group] + h[group])) + gap)
        # 邻近真实笔画提供保护，零星几个噪点不能反过来保护整条杂线。
        nearby_ink = np.count_nonzero(page[start:stop, band:band + clearance])
        if np.any(protected[labels[start:stop]]) or nearby_ink >= support_area:
            continue
        removed[group] = True
    strip[removed[labels]] = 0


def remove_edge_lines(mask, dpi):
    """按原始分辨率清理四周孤立细线，不裁边、不改变文字像素。"""
    scale_x, scale_y = (min(2.0, max(.25, value / 600)) for value in dpi)
    # 翻转与转置均为视图，连通域分析只分配窄边带大小的数组。
    for page, cross, along in ((mask, scale_x, scale_y), (mask[:, ::-1], scale_x, scale_y),
                               (mask.T, scale_y, scale_x), (mask[::-1].T, scale_y, scale_x)):
        _remove_edge_strip_lines(page, cross, along)


def clean_mask(mask, dpi):
    """先清除明确的边缘杂线，再沿用原版远端散点清理。"""
    remove_edge_lines(mask, dpi)
    remove_distant_specks(mask, dpi)


process_image = partial(_process_image, mask_filter=clean_mask)
