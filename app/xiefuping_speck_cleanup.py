"""谢福平手书的边缘与散点清理，保留旧版算法供已有字库使用。"""
from functools import partial
from math import ceil

import cv2
import numpy as np

from .processing import process_image as _process_image
from .xiefuping_edge_cleanup import remove_edge_lines

SUPPORTS_RESULT_SINK = True


def remove_distant_specks(mask, dpi):
    """分级清除远离笔画的散点，微小散点按实际像素间距判断。"""
    if not mask.size or not np.any(mask):
        return
    scale_x, scale_y = (min(2.0, max(.25, value / 600)) for value in dpi)
    height, width = mask.shape
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    widths, heights, areas = stats[:, 2:5].T
    candidates = ((areas <= round(256 * scale_x * scale_y))
                  & (widths <= round(28 * scale_x)) & (heights <= round(28 * scale_y)))
    candidates[0] = False
    protected = ~candidates
    protected[0] = False
    if not np.any(protected):
        return

    removed = np.zeros(len(stats), dtype=bool)
    distance_x, distance_y = round(96 * scale_x), round(96 * scale_y)
    # 普通散点沿用旧版的大保护范围；小散点之间不能相互保护。
    for index in np.flatnonzero(candidates):
        x, y, w, h, _ = stats[index]
        nearby = labels[max(0, y - distance_y):min(height, y + h + distance_y),
                        max(0, x - distance_x):min(width, x + w + distance_x)]
        removed[index] = not np.any(protected[nearby])

    micro = ((areas <= max(1, round(24 * scale_x * scale_y)))
             & (widths <= max(1, round(16 * scale_x)))
             & (heights <= max(1, round(16 * scale_y))))
    micro[0] = False
    support = ~micro & ~removed
    support[0] = False
    # 只对极小的独立连通域缩小保护范围，不腐蚀轮廓、不清除连在笔画上的像素。
    clearance = max(1., 24 * max(scale_x, scale_y))
    margin = ceil(clearance)
    for index in np.flatnonzero(micro & ~removed):
        x, y, w, h, _ = stats[index]
        nearby = labels[max(0, y - margin):min(height, y + h + margin),
                        max(0, x - margin):min(width, x + w + margin)]
        ink = support[nearby]
        if not np.any(ink):
            removed[index] = True
            continue
        # 使用局部精确距离，避免矩形邻域角落的远处笔画误保护散点。
        distances = cv2.distanceTransform((~ink).astype(np.uint8),
                                         cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        removed[index] = np.min(distances[nearby == index]) > clearance

    # 只改动被判为散点的像素，保留其他笔画的透明度与抗锯齿。
    for index in np.flatnonzero(removed):
        x, y, w, h, _ = stats[index]
        region = np.s_[y:y + h, x:x + w]
        mask[region][labels[region] == index] = 0


def clean_mask(mask, dpi):
    """保留边缘杂线修复，再清除与文字分离的微小散点。"""
    remove_edge_lines(mask, dpi)
    remove_distant_specks(mask, dpi)


process_image = partial(_process_image, mask_filter=clean_mask)
