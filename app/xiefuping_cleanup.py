"""谢福平手书的抠图流程，附加外围散点清理。"""
from functools import partial

import cv2
import numpy as np

from .processing import process_image as _process_image

SUPPORTS_RESULT_SINK = True


def remove_distant_specks(mask: np.ndarray, dpi: tuple[float, float]) -> None:
    """仅清除尺寸很小且远离其他有效墨迹的连通域。"""
    scale_x, scale_y = (min(2.0, max(.25, value / 600)) for value in dpi)
    area_limit = round(256 * scale_x * scale_y)
    width_limit = round(28 * scale_x)
    height_limit = round(28 * scale_y)
    distance_x = round(96 * scale_x)
    distance_y = round(96 * scale_y)
    height, width = mask.shape

    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    widths, heights, areas = stats[:, 2:5].T
    candidates = (areas <= area_limit) & (widths <= width_limit) & (heights <= height_limit)
    candidates[0] = False
    protected = ~candidates
    protected[0] = False
    if not np.any(protected):
        return

    for index in np.flatnonzero(candidates):
        x, y, w, h, _ = stats[index]
        nearby = labels[max(0, y - distance_y):min(height, y + h + distance_y),
                        max(0, x - distance_x):min(width, x + w + distance_x)]
        # 成簇的小杂点之间不互相提供笔画支撑。
        if not np.any(protected[nearby]):
            region = np.s_[y:y + h, x:x + w]
            pixels = mask[region]
            pixels[labels[region] == index] = 0


process_image = partial(_process_image, mask_filter=remove_distant_specks)
