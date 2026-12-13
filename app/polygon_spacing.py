"""为自动生成的分字多边形保留笔画周围的空白。"""

import cv2
import numpy as np


def fit_with_spacing(labels, box, target, fit_polygon):
    """在原框附近寻找留白，扩框时只允许纳入背景像素。"""
    x, y, width, height = box
    padding = max(2, round(max(width, height) * 0.05))
    ink_x, ink_y, ink_width, ink_height = cv2.boundingRect(target.astype(np.uint8))
    if not ink_width or not ink_height:
        return None

    # 只有笔画接近矩形外边时才扩大搜索范围。
    left = max(0, min(x, x + ink_x - padding))
    top = max(0, min(y, y + ink_y - padding))
    right = min(labels.shape[1], max(x + width, x + ink_x + ink_width + padding))
    bottom = min(labels.shape[0], max(y + height, y + ink_y + ink_height + padding))
    local = labels[top:bottom, left:right]
    own = np.zeros(local.shape, dtype=bool)
    own[y - top:y - top + height, x - left:x - left + width] = target
    foreign = (local != 0) & ~own
    to_ink = cv2.distanceTransform((~own).astype(np.uint8), cv2.DIST_L2, 5)
    to_neighbor = cv2.distanceTransform((~foreign).astype(np.uint8), cv2.DIST_L2, 5)
    # 本字和邻字都留出缓冲，交错处最多延伸到两边墨迹之间的中线。
    nearer_to_ink = to_ink < to_neighbor
    nearer_to_neighbor = to_neighbor < to_ink
    distances = dict.fromkeys((padding, max(1, padding // 2), max(1, padding // 4), 1))
    for distance in distances:
        protected = own | ((to_ink <= distance) & nearer_to_ink)
        excluded = foreign | ((to_neighbor <= distance) & nearer_to_neighbor)
        points = fit_polygon(protected, excluded)
        if points:
            return (left, top, right - left, bottom - top), points
    return None
