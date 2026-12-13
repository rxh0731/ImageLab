from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import warnings

import numpy as np
import cv2
from PIL import Image, ImageOps
from .exporting import export_image, output_path


@dataclass(frozen=True)
class ProcessingPreset:
    background_radius: int
    contrast: float
    threshold_bias: int
    denoise_radius: float


PRESETS = {
    "rubbing": ProcessingPreset(31, 1.28, 5, 0.65),
    "book": ProcessingPreset(41, 1.18, 3, 0.8),
    "manuscript": ProcessingPreset(25, 1.10, -2, 0.35),
    "other": ProcessingPreset(31, 1.15, 0, 0.55),
}


def _percentile(values: np.ndarray, percentile: float) -> float:
    """估算分位数，避免多次遍历超大图像。"""
    flat = np.asarray(values).reshape(-1)
    max_samples = 4_000_000
    if flat.size > max_samples:
        flat = flat[::int(np.ceil(flat.size / max_samples))]
    return float(np.percentile(flat, percentile))


def _normalize(gray: Image.Image) -> Image.Image:
    arr = np.asarray(gray, dtype=np.uint8)
    low, high = _percentile(arr, 1), _percentile(arr, 99)
    if high <= low:
        return gray.convert("L")
    out = cv2.convertScaleAbs(arr, alpha=255.0 / (high - low), beta=-low * 255.0 / (high - low))
    return Image.fromarray(out, mode="L")


def _repair_stroke_density(ink: np.ndarray, kernel_size: int = 9, fast: bool = False) -> np.ndarray:
    """修复笔画中的小孔洞，同时保留文字本身的内部空白。"""
    # 原始阈值可能在实心墨迹里留下细小的背景色断口。
    # 使用一次 9×9 的闭运算接合断口，同时保留较大的字内空白。
    kernel_size = max(3, int(kernel_size) | 1)
    closed = cv2.morphologyEx(
        ink,
        cv2.MORPH_CLOSE,
        np.ones((kernel_size, kernel_size), dtype=np.uint8),
        iterations=1,
    )
    # 在数百万像素的掩膜上构建轮廓层级远比闭运算耗时。
    # 大图随后会从原图重建笔画，此处使用快速闭运算即可。
    if fast:
        return closed
    contours, hierarchy = cv2.findContours(closed, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return closed
    for index, contour in enumerate(contours):
        parent = int(hierarchy[0][index][3])
        if parent < 0:
            continue
        hole_area = cv2.contourArea(contour)
        parent_area = max(1.0, cv2.contourArea(contours[parent]))
        # 填充笔画内部的微小纹理缺口。
        # 「口」等字的内部空白保持镂空。
        if hole_area <= min(1500.0, max(64.0, parent_area * 0.08)):
            cv2.drawContours(closed, [contour], -1, 255, thickness=cv2.FILLED)
    return closed


def _clean_ink_mask(mask_arr: np.ndarray, width: int, height: int, mode: str, fast_repair: bool = False) -> np.ndarray:
    """去除孤立椒盐纹理，同时保留真实笔画。"""
    if mode == "conservative":
        # 保守模式沿用原有全分辨率修补流程，以保护浅细笔画。
        ink = np.where(mask_arr < 128, 255, 0).astype(np.uint8)
        return _repair_stroke_density(ink)
    # 限制大图掩膜的分析尺寸，再将保留掩膜投影回原始像素网格。
    # 输出保持原分辨率。
    analysis_scale = min(1.0, 3200.0 / max(width, height))
    if analysis_scale < 1.0:
        analysis_size = (max(1, int(width * analysis_scale)), max(1, int(height * analysis_scale)))
        # 先缩放仅含两种亮度的掩膜，再做阈值处理，避免额外分配整页二值数组。
        reduced = cv2.resize(mask_arr, analysis_size, interpolation=cv2.INTER_AREA)
        ink = np.where(reduced < 128, 255, 0).astype(np.uint8)
        ink = np.where(ink > 96, 255, 0).astype(np.uint8)
    else:
        ink = np.where(mask_arr < 128, 255, 0).astype(np.uint8)
    if fast_repair:
        # 大页紧接着使用源图通道重建。
        # 此处只做小范围开闭运算去除孤立噪声，省去常规页的距离变换和连通域分析。
        kernel = np.ones((3, 3), dtype=np.uint8)
        ink = cv2.morphologyEx(ink, cv2.MORPH_OPEN, kernel)
        return cv2.morphologyEx(ink, cv2.MORPH_CLOSE, kernel)
    if mode == "balanced":
        # 背景纹理可能通过细线与字形相连，仅凭面积很难分离。
        # 以笔画的粗实核心为保留依据，细小噪点没有足够厚度形成核心，有实质核心的离散点仍可保留原像素。
        distance = cv2.distanceTransform((ink > 0).astype(np.uint8), cv2.DIST_L2, 5)
        positive = distance[distance > 0]
        if positive.size:
            core_width = float(np.clip(_percentile(positive, 50), 3.0, 12.0))
        else:
            core_width = 3.0
        core = np.where(distance >= core_width, 255, 0).astype(np.uint8)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(core, connectivity=8)
        min_core_area = max(12, int(core.shape[0] * core.shape[1] * 0.0000002))
        keep_table = np.where(stats[:, cv2.CC_STAT_AREA] >= min_core_area, np.uint8(255), np.uint8(0))
        keep_table[0] = 0
        keep = keep_table[labels]
        # 超大图在 3200 像素分析档下可能把有效笔画缩成单像素线。
        # 厚度筛选会去掉绝大多数内容时，保留连通候选以免输出近乎空白。
        ink_area = int(np.count_nonzero(ink))
        keep_area = int(np.count_nonzero(keep))
        if ink_area and keep_area < ink_area * 0.25:
            count, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
            min_candidate_area = max(20, int(ink.shape[0] * ink.shape[1] * 0.0000002))
            areas = stats[:, cv2.CC_STAT_AREA]
            lengths = np.maximum(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT])
            eligible = (areas >= min_candidate_area) | ((lengths >= 20) & (areas >= max(3, min_candidate_area // 4)))
            keep_table = np.where(eligible, np.uint8(255), np.uint8(0))
            keep_table[0] = 0
            keep = keep_table[labels]
        if analysis_scale < 1.0:
            keep = _repair_stroke_density(keep, max(3, int(round(9 * analysis_scale)) | 1), fast=fast_repair)
            keep = cv2.resize(keep, (width, height), interpolation=cv2.INTER_NEAREST)
            return keep
        return _repair_stroke_density(keep, fast=fast_repair)
    # 强力模式可在保守选取笔画核心后，再做轻度中值去杂。
    if mode == "strong":
        ink = cv2.medianBlur(ink, 3)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    min_area = max(8, int(width * height * (0.00000010 if mode == "balanced" else 0.00000055)))
    areas = stats[:, cv2.CC_STAT_AREA]
    lengths = np.maximum(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT])
    # 一次映射所有连通域标签，避免为每个连通域遍历整幅掩膜。
    eligible = (areas >= min_area) | ((lengths >= 20) & (areas >= max(3, min_area // 4)))
    keep_table = np.where(eligible, np.uint8(255), np.uint8(0))
    keep_table[0] = 0
    keep = keep_table[labels]
    if analysis_scale < 1.0:
        keep = _repair_stroke_density(keep, max(3, int(round(9 * analysis_scale)) | 1), fast=fast_repair)
        keep = cv2.resize(keep, (width, height), interpolation=cv2.INTER_NEAREST)
        return keep
    return _repair_stroke_density(keep, fast=fast_repair)


def _stroke_edge_band(ink_mask: np.ndarray, enhanced_arr: np.ndarray, threshold: int, mode: str) -> np.ndarray:
    """保留有效笔画紧邻的抗锯齿像素。"""
    if mode == "conservative":
        return ink_mask
    # 白底清理须避开抗锯齿边缘。
    # 笔画重建已经纳入原有浅色边缘，平衡模式在此保留精确边界，避免把紧邻文字的深色纸纹重新纳入。
    radius = 0 if mode == "balanced" else 1
    if radius == 0:
        return ink_mask
    kernel_size = radius * 2 + 1
    kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
    band = cv2.dilate(ink_mask, kernel, iterations=1)
    edge_limit = min(235, max(threshold + (64 if mode == "balanced" else 56), 190))
    edge_pixels = enhanced_arr <= edge_limit
    return np.where((ink_mask > 0) | ((band > 0) & edge_pixels), 255, 0).astype(np.uint8)


def _remove_white_long_page_background(mask: np.ndarray, source_gray: np.ndarray) -> np.ndarray:
    """
    清除白底超长页笔画孔隙内重新出现的近白背景。
    原有背景修正可能把白色内孔误判为笔画并在重建时保留。
    仅当页边足够白时执行这一步。
    """
    height, width = source_gray.shape
    if max(height, width) < 8000 or max(height, width) < min(height, width) * 2.2:
        return mask
    border = np.concatenate((source_gray[0, ::16], source_gray[-1, ::16],
                             source_gray[::16, 0], source_gray[::16, -1]))
    if border.size == 0 or float(np.percentile(border, 50)) < 245:
        return mask
    # 保留低于白底阈值的抗锯齿墨迹。
    # 字形内部的纯白和近白背景都设为透明。
    return np.where((mask > 0) & (source_gray < 245), 255, 0).astype(np.uint8)


def _restore_enclosed_ink_texture(
    ink: np.ndarray,
    source_ink_pixels: np.ndarray,
    max_hole_area: int = 64,
) -> np.ndarray:
    """
    仅在限制尺寸的分析掩膜上修补小型封闭缺口。
    要求缺口被笔画包围且其源色与墨迹相符，保留较大的字内空白及纸色针孔。
    """
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        (ink == 0).astype(np.uint8), connectivity=8,
    )
    if count <= 1:
        return ink
    areas = stats[:, cv2.CC_STAT_AREA]
    ink_counts = np.bincount(labels[source_ink_pixels], minlength=count)
    restore = (areas <= max_hole_area) & (ink_counts == areas)
    restore[0] = False
    # 触及页边的连通区域属于外部背景。
    border_labels = np.unique(np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1])))
    restore[border_labels] = False
    if np.any(restore):
        ink[restore[labels]] = 255
    return ink


def _restore_supported_ink_texture(
    ink: np.ndarray,
    source_ink_pixels: np.ndarray,
) -> np.ndarray:
    """
    在至少四个轴向中的两个轴向上寻找相对的墨迹支撑，距离限于 31 个分析像素，并检查源色足够深。
    棕色墨迹的缺口也可能与外部相通，因此同时检查非封闭缺口。
    支撑信息只来自修补前的掩膜。
    """
    span = 31
    diagonal = np.eye(span, dtype=np.uint8)
    kernels = (
        np.ones((1, span), dtype=np.uint8),
        np.ones((span, 1), dtype=np.uint8),
        diagonal,
        np.fliplr(diagonal).copy(),
    )
    votes = np.zeros(ink.shape, dtype=np.uint8)
    for kernel in kernels:
        bracketed = cv2.morphologyEx(
            ink, cv2.MORPH_CLOSE, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0,
        )
        votes += bracketed > 0
    # 即使两侧有墨迹夹持，也排除细小孤立纸纹。
    texture = np.where((ink > 0) | source_ink_pixels, 255, 0).astype(np.uint8)
    texture = cv2.morphologyEx(texture, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    count, labels = cv2.connectedComponents(texture, connectivity=8)
    supported = np.zeros(count, dtype=bool)
    supported[np.unique(labels[ink > 0])] = True
    supported[0] = False
    restore = source_ink_pixels & supported[labels] & (votes >= 2)
    ink[restore] = 255
    return ink


def _restore_source_strokes(
    ink_mask: np.ndarray,
    source_gray: np.ndarray,
    source_rgb: np.ndarray | None = None,
) -> np.ndarray:
    """
    利用未经背景修正的原图恢复深色笔画。
    去除原图候选中的细纸纹、连接窄断口，再筛选面积适中的连通区域。
    橙棕色拓片优先用绿色通道区分黑墨和纸纹，以免把相接的纹理一起补回。
    """
    height, width = source_gray.shape
    work_scale = min(1.0, 3200.0 / max(height, width))
    work_size = (width, height)
    work_gray = source_gray
    work_rgb = source_rgb
    if work_scale < 1.0:
        work_size = (
            max(1, int(round(width * work_scale))),
            max(1, int(round(height * work_scale))),
        )
        work_gray = cv2.resize(source_gray, work_size, interpolation=cv2.INTER_AREA)
        if source_rgb is not None:
            work_rgb = cv2.resize(source_rgb, work_size, interpolation=cv2.INTER_AREA)

    if work_rgb is not None and work_rgb.shape[:2] == work_gray.shape:
        rgb = np.asarray(work_rgb, dtype=np.uint8)
        # 分别提取三个通道并使用字节级 SIMD 求极值，减少 NumPy 在百万级 RGB 数据上的跨步归约。
        red_channel, green_channel, blue_channel = cv2.split(rgb)
        chroma = cv2.subtract(
            cv2.max(cv2.max(red_channel, green_channel), blue_channel),
            cv2.min(cv2.min(red_channel, green_channel), blue_channel),
        )
        paper = work_gray >= _percentile(work_gray, 55)
        chromatic_paper = bool(_percentile(chroma[paper], 50) >= 28) if np.any(paper) else False
    else:
        rgb = None
        chromatic_paper = False

    candidate_color_mask: np.ndarray | None = None
    if chromatic_paper and rgb is not None:
        # 绿色通道低值聚类对应深色墨迹。
        # 放宽旧有的低分位数限制以纳入有纹理的浅色墨点，再从墨迹和纸纹的颜色估计色度上限，避免把「聞」等字缝中的深橙色纹理当成墨迹。
        ink_channel = green_channel
        threshold = int(np.clip(_percentile(ink_channel, 18), 70, 135))
        dark_reference_limit = max(60.0, min(110.0, _percentile(work_gray, 10)))
        dark_reference = work_gray <= dark_reference_limit
        dark_chroma = chroma[dark_reference]
        paper_chroma = chroma[paper]
        dark_limit = (_percentile(dark_chroma, 99.5) + 8.0) if dark_chroma.size else 64.0
        paper_limit = (_percentile(paper_chroma, 25.0) - 15.0) if paper_chroma.size else 80.0
        chroma_limit = int(np.clip(min(100.0, dark_limit, paper_limit), 48.0, 80.0))
        candidate_color_mask = (ink_channel <= threshold) & (chroma <= chroma_limit)
        candidates = np.where(candidate_color_mask, 255, 0).astype(np.uint8)
    else:
        _, candidates = cv2.threshold(
            work_gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU,
        )

    # 根据页尺寸调整卷积核。
    # 4605×3241 的拓片使用 5 和 15 像素的核，较小图像按比例缩小。
    page_scale = float(np.clip(min(work_gray.shape) / 3200.0, 0.55, 1.5))

    def odd_size(value: float) -> int:
        size = max(3, int(round(value * page_scale)))
        return size if size % 2 else size + 1

    open_size = odd_size(5)
    close_size = odd_size(15)
    candidates = cv2.morphologyEx(
        candidates, cv2.MORPH_OPEN, np.ones((open_size, open_size), dtype=np.uint8),
    )
    candidates = cv2.morphologyEx(
        candidates, cv2.MORPH_CLOSE, np.ones((close_size, close_size), dtype=np.uint8),
    )
    # 闭运算可能把深色纸纹连到笔画上。
    # 形态学运算后再次执行源像素颜色筛选，使修补只跨越笔画上的细小缺口。
    if candidate_color_mask is not None:
        candidates = cv2.bitwise_and(candidates, np.where(candidate_color_mask, 255, 0).astype(np.uint8))
        # 墨色很重时，绿色通道第十八分位阈值会达到 70 的下限，严格筛选可能挖掉真实墨迹。
        # 仅恢复满足墨色且明显深于纸面的封闭小孔，保持外部边缘精确。
        interior_limit = max(threshold, min(200.0, _percentile(ink_channel[paper], 10) - 20.0))
        interior_ink = (ink_channel <= interior_limit) & (chroma <= chroma_limit)
        candidates = _restore_enclosed_ink_texture(candidates, interior_ink)
        # 棕色墨迹需具备局部笔画支撑和相对纸面的明显色差。
        # 红色通道用于排除绿色通道较低的橙色纸纹，包括字形开口内的纸纹。
        texture_red_limit = min(200.0, _percentile(red_channel[paper], 5) - 24.0)
        textured_ink = ((ink_channel <= interior_limit)
                        & (red_channel <= texture_red_limit)
                        & (chroma <= min(112, chroma_limit + 32)))
        candidates = _restore_supported_ink_texture(candidates, textured_ink)

    # 大图经开闭运算后，结合深墨通道限制即可筛选候选，省去对数百万像素建立连通域统计表。
    if work_scale < 0.5:
        supported = candidates
    else:
        count, labels, stats, _ = cv2.connectedComponentsWithStats(candidates, connectivity=8)
        work_height, work_width = work_gray.shape
        min_area = max(16, int(work_height * work_width * 0.00000020))
        areas = stats[:, cv2.CC_STAT_AREA]
        lengths = np.maximum(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT])
        eligible = (areas >= min_area) | (
            (lengths >= max(20, int(round(20 * page_scale)))) & (areas >= max(4, min_area // 4))
        )
        keep_table = np.where(eligible, np.uint8(255), np.uint8(0))
        keep_table[0] = 0
        supported = keep_table[labels]
    if work_scale < 1.0:
        supported = cv2.resize(supported, (width, height), interpolation=cv2.INTER_NEAREST)
    return cv2.bitwise_or(ink_mask, supported)


def _refine_faint_stroke_edges(
    ink_mask: np.ndarray,
    source_rgb: np.ndarray,
    source_gray: np.ndarray | None = None,
) -> np.ndarray:
    """
    分块恢复有原图依据的笔画纹理和边缘，保留已有墨迹与源色。
    从腐蚀后的墨迹和邻近背景估计颜色，使用固定搜索带与原掩膜连接作约束。
    仅在原连通域凸包内对浅墨纹理做有限的凹口修补。
    """
    height, width = ink_mask.shape
    radius = int(np.clip(np.ceil(max(height, width) / 3200.0) * 2, 3, 12))
    halo = max(40, radius * 4)
    notch_radius = min(48, radius * 6, halo - 4)
    tile_size = 512
    band_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1,) * 2)
    paper_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 4 + 1,) * 2)
    notch_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (notch_radius * 2 + 1,) * 2)
    # 使用快照中的掩膜作为支撑信息，使结果与处理分块的先后顺序无关。
    original = ink_mask.copy()
    for top in range(0, height, tile_size):
        for left in range(0, width, tile_size):
            bottom, right = min(height, top + tile_size), min(width, left + tile_size)
            y0, y1 = max(0, top - halo), min(height, bottom + halo)
            x0, x1 = max(0, left - halo), min(width, right + halo)
            mask = original[y0:y1, x0:x1]
            if not np.any(mask):
                continue
            band = (cv2.dilate(mask, band_kernel) > 0) & (mask == 0)
            center = np.s_[top-y0:bottom-y0, left-x0:right-x0]
            if not np.any(band[center]):
                continue
            rgb = source_rgb[y0:y1, x0:x1]
            gray = (source_gray[y0:y1, x0:x1] if source_gray is not None
                    else cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
            core = cv2.erode(mask, np.ones((7, 7), np.uint8)) > 0
            if np.count_nonzero(core) < 64:
                continue
            # 浅边和含浅色颗粒的深墨需要不同颜色判断，字帖640曾因略过深色区域而出现笔画孔洞。
            core_gray = gray[core]
            ink_median = _percentile(core_gray, 50)
            ink_gray95 = _percentile(core_gray, 95)
            dark_texture = ink_gray95 - ink_median >= 35
            if ink_median < 48 and not dark_texture:
                continue
            ink_level = _percentile(core_gray, 75)
            pale_stroke = ink_median >= 48 and ink_level >= 70
            if not pale_stroke and not dark_texture:
                continue
            outer = cv2.dilate(mask, paper_kernel) > 0
            neighborhood = cv2.dilate(mask, np.ones((halo * 2 + 1,) * 2, np.uint8)) > 0
            paper = neighborhood & ~outer
            if np.count_nonzero(paper) < 128:
                continue
            paper_rgb = rgb[paper]
            paper_gray = gray[paper]
            ink_rgb = rgb[core]
            # 跳过无法可靠区分墨迹和深色背景的分块，避免用放宽的全局阈值追踪错误边缘。
            paper_level = _percentile(paper_gray, 60)
            if paper_level - ink_level < 45:
                continue
            # 旧边界可能漏掉较宽的浅色笔画边缘。
            # 估计局部纸色时应排除这部分潜在墨迹。
            paper_samples = paper_gray >= (paper_level + ink_level) * 0.5
            paper_rgb = paper_rgb[paper_samples]
            paper_gray = paper_gray[paper_samples]
            paper_floor = _percentile(paper_gray, 10)
            if paper_floor - ink_level < 35:
                continue
            red_floor = _percentile(paper_rgb[:, 0], 10)
            ink_chroma = ink_rgb.max(axis=1) - ink_rgb.min(axis=1)
            paper_chroma = paper_rgb.max(axis=1) - paper_rgb.min(axis=1)
            chromatic = _percentile(paper_chroma, 50) >= 28
            ink_chroma95 = _percentile(ink_chroma, 95)
            ink_chroma995 = _percentile(ink_chroma, 99.5)
            # 此分支处理原流程略过的深色区域。
            # 浅墨沿用其既有流程。
            neutral_texture = not pale_stroke and dark_texture and chromatic and ink_chroma995 <= 40
            if not pale_stroke and not neutral_texture:
                continue
            chroma_limit = min(115.0, ink_chroma95 + 16)
            eligible = band & (gray <= paper_floor - 25) & (rgb[:, :, 0] <= red_floor - 25)
            # 棕墨或含浅色颗粒的深墨都可能形成深凹口。
            # 要求保留的源色样本具备相符的明暗变化。
            # 中性深墨使用更严的色度限制，凸包仅限定搜索范围。
            notches = np.zeros(mask.shape, dtype=bool)
            notch_domain = None
            if neutral_texture or (ink_chroma995 - ink_chroma95 >= 8
                                   and ink_gray95 - ink_median >= 45):
                envelope = np.zeros_like(mask)
                contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                for contour in contours:
                    if cv2.contourArea(contour) >= 64:
                        cv2.drawContours(envelope, [cv2.convexHull(contour)], -1, 255, cv2.FILLED)
                # 允许检查凸包周围的窄边缘，以保护被直弦截掉的圆润笔尖。
                envelope = cv2.dilate(envelope, band_kernel)
                if neutral_texture:
                    # 宽椭圆膨胀在纹理深墨分块上代价较高，改用有界距离场完成局部搜索。
                    nearby = cv2.distanceTransform((mask == 0).astype(np.uint8), cv2.DIST_L2, 5) <= notch_radius
                else:
                    nearby = cv2.dilate(mask, notch_kernel) > 0
                notches = ((envelope > 0) & (mask == 0) & nearby)
                notch_domain = notches
                notch_chroma = (min(48.0, ink_chroma995 + 16) if neutral_texture
                                else min(115.0, ink_chroma995 + 20))
                notch_gray = min(paper_level - 20, _percentile(core_gray, 99) + 16)
                notch_pixels = (notches & (gray <= notch_gray)
                                & (rgb[:, :, 0] <= red_floor - 12))
                ny, nx = np.nonzero(notch_pixels)
                nrgb = rgb[ny, nx]
                notch_pixels[ny, nx] = (nrgb.max(axis=1) - nrgb.min(axis=1)) <= notch_chroma
                eligible |= notch_pixels
                notches = notch_pixels
            ys, xs = np.nonzero(eligible)
            if not len(xs):
                continue
            edge_rgb = rgb[ys, xs]
            keep_edge = np.ones(len(xs), dtype=bool)
            if chromatic:
                keep_edge &= (((edge_rgb.max(axis=1) - edge_rgb.min(axis=1)) <= chroma_limit)
                              | notches[ys, xs])
            # 用多种局部纸色检查潜在浅边，要求候选比相邻纸面聚类都更深。
            # 按分位数分组可防止亮白纸面主导估计。
            limits = np.percentile(paper_gray, [0, 25, 60, 100])
            edge_colors = edge_rgb.astype(np.int16)
            for lower, upper in zip(limits, limits[1:]):
                samples = paper_rgb[(paper_gray >= lower) & (paper_gray <= upper)]
                if samples.size:
                    tone = np.median(samples, axis=0).astype(np.int16)
                    difference = edge_colors - tone
                    paper_distance = np.sum(difference.astype(np.float32) ** 2, axis=1)
                    keep_edge &= paper_distance >= 28 ** 2
            eligible[ys, xs] = keep_edge
            if not np.any(eligible[center]):
                continue
            allowed = np.where((mask > 0) | eligible, 255, 0).astype(np.uint8)
            if neutral_texture:
                # 深色扫描纹可能以发丝线连到字形。
                # 新增像素须有源色证据且局部足够实，原有细笔画全部保留。
                solid = cv2.morphologyEx(allowed, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
                eligible &= solid > 0
                allowed = np.where((mask > 0) | eligible, 255, 0).astype(np.uint8)
            # 真实外缘只需单侧连接即可保留，孤立细点不能形成新的前景区域。
            count, labels = cv2.connectedComponents(allowed, connectivity=8)
            connected = np.zeros(count, dtype=bool)
            connected[np.unique(labels[mask > 0])] = True
            connected[0] = False
            restore = eligible & connected[labels]
            if notch_domain is not None and np.any(restore & notches):
                # 棕墨笔尾修复后可能围住近白的墨色高光。
                # 仅对凹口内完全封闭且不超过 32 像素的区域放行，仍按色度和亮度排除橙色纸纹和白纸。
                repaired = np.where((mask > 0) | restore, 255, 0).astype(np.uint8)
                pale = (notch_domain
                        & (gray <= min(240, _percentile(paper_gray, 90) + 12))
                        & (rgb[:, :, 0] <= min(252, _percentile(paper_rgb[:, 0], 90) + 4)))
                py, px = np.nonzero(pale)
                pale_rgb = rgb[py, px]
                pale_chroma = notch_chroma if neutral_texture else 115
                pale[py, px] = (pale_rgb.max(axis=1) - pale_rgb.min(axis=1)) <= pale_chroma
                repaired = _restore_enclosed_ink_texture(repaired, pale, max_hole_area=32)
                restore |= repaired > mask
            target = ink_mask[top:bottom, left:right]
            target[restore[center]] = 255
    return ink_mask


def process_image(
    source: Path,
    output_dir: Path,
    image_type: str,
    mode: str,
    keep_faint: bool,
    params: dict | None = None,
    preview_dir: Path | None = None,
    progress_callback=None,
    generate_preview: bool = True,
    output_format: str = "tif",
    white_background: bool = False,
    overwrite_output: bool = True,
    preview_alpha: bool = False,
    *,
    mask_filter=None,
    image_filter=None,
    result_sink=None,
    preview_composite_first: bool = False,
) -> dict:
    def progress(value: int, message: str) -> None:
        if progress_callback:
            progress_callback(value, message)

    if source.resolve() == output_path(output_dir, source.stem, output_format).resolve():
        raise ValueError("输出图片与原图路径相同，请选择其他输出目录，以免覆盖原图。")
    progress(5, "读取图片")
    preset = PRESETS.get(image_type, PRESETS["other"])
    if mode == "balanced":
        preset = ProcessingPreset(preset.background_radius, preset.contrast + 0.10, preset.threshold_bias + 2, preset.denoise_radius + 0.2)
    elif mode == "strong":
        preset = ProcessingPreset(preset.background_radius + 10, preset.contrast + 0.18, preset.threshold_bias + 5, preset.denoise_radius + 0.5)
    if params:
        preset = ProcessingPreset(
            max(3, int(params.get("background_radius", preset.background_radius))),
            max(0.5, min(2.0, float(params.get("contrast", preset.contrast)))),
            int(params.get("threshold_bias", preset.threshold_bias)),
            max(0.0, min(4.0, float(params.get("denoise_radius", preset.denoise_radius)))),
        )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", Image.DecompressionBombWarning)
        with Image.open(source) as opened:
            original_size = opened.size
            source_dpi_info = opened.info.get("dpi")
            original_rgb = opened.convert("RGB")
            original = ImageOps.grayscale(original_rgb)
    source_rgb_arr = np.asarray(original_rgb, dtype=np.uint8)
    source_gray_arr = np.asarray(original, dtype=np.uint8)
    source_cv_gray_arr = cv2.cvtColor(source_rgb_arr, cv2.COLOR_RGB2GRAY)
    source_dpi_x = 300.0
    source_dpi_y = 300.0
    if isinstance(source_dpi_info, (tuple, list)) and source_dpi_info:
        try:
            source_dpi_x = float(source_dpi_info[0])
        except (TypeError, ValueError):
            source_dpi_x = 300.0
        try:
            source_dpi_y = float(source_dpi_info[1] if len(source_dpi_info) > 1 else source_dpi_x)
        except (TypeError, ValueError):
            source_dpi_y = source_dpi_x
    elif source_dpi_info is not None:
        try:
            source_dpi_x = float(source_dpi_info)
        except (TypeError, ValueError):
            source_dpi_x = 300.0
        source_dpi_y = source_dpi_x
    if not np.isfinite(source_dpi_x) or source_dpi_x <= 0:
        source_dpi_x = 300.0
    if not np.isfinite(source_dpi_y) or source_dpi_y <= 0:
        source_dpi_y = source_dpi_x
    use_output_dpi = bool(params.get("use_output_dpi", False)) if params else False
    if use_output_dpi and params and "dpi" in params:
        output_dpi_x = max(72.0, min(2400.0, float(params["dpi"])))
        output_dpi_y = output_dpi_x
    else:
        output_dpi_x = source_dpi_x
        output_dpi_y = source_dpi_y
    progress(18, "规范化亮度")
    normalized = _normalize(original)
    norm_arr = np.asarray(normalized, dtype=np.uint8)
    height, width = norm_arr.shape
    # 先在小图上估算低频背景再放大，可显著减少全分辨率大半径模糊的开销。
    shrink = max(1, int(round(min(width, height) / 900)))
    small_size = (max(1, width // shrink), max(1, height // shrink))
    small = cv2.resize(norm_arr, small_size, interpolation=cv2.INTER_AREA)
    sigma = max(1.0, preset.background_radius / shrink)
    background_small = cv2.GaussianBlur(small, (0, 0), sigmaX=sigma, sigmaY=sigma)
    bg_arr = cv2.resize(background_small.astype(np.uint8), (width, height), interpolation=cv2.INTER_LINEAR)
    progress(42, "校正背景")
    # 除以估计的背景使不均匀的纸面或石面趋于白色。
    # 对背景估值设下限，避免深色污渍放大扫描噪声。
    bg_safe = np.maximum(bg_arr, 32).astype(np.uint8)
    corrected_arr = cv2.divide(norm_arr, bg_safe, scale=255.0, dtype=cv2.CV_8U)
    # 把最亮的背景样本维持在白色，并保留深色墨迹。
    background_level = _percentile(corrected_arr, 98.5)
    if background_level > 1:
        corrected_arr = cv2.convertScaleAbs(corrected_arr, alpha=255.0 / background_level)
    if preset.denoise_radius > 0:
        corrected_arr = cv2.GaussianBlur(corrected_arr, (0, 0), sigmaX=preset.denoise_radius, sigmaY=preset.denoise_radius)
    if mode == "strong":
        corrected_arr = cv2.medianBlur(corrected_arr, 3)
    enhanced_arr = cv2.convertScaleAbs(corrected_arr, alpha=preset.contrast, beta=128.0 * (1.0 - preset.contrast))
    progress(62, "生成文字保留掩膜")

    # 以保守阈值筛选并使用原图灰度，保护浅笔画。
    threshold = 128 + preset.threshold_bias
    mask_arr = enhanced_arr
    if keep_faint:
        threshold -= 9
    if mode == "balanced":
        # 扩大候选范围，让浅色抗锯齿边缘和离散小点仍有机会保留源像素。
        threshold += 24
    elif mode == "strong":
        threshold += 4
    if mode != "conservative" and max(width, height) > 3200:
        # 在限制尺寸的分析图上生成去杂掩膜，省去第二幅上亿像素的二值图。
        # 源图 RGB 和最终透明度保持原分辨率。
        stride = max(1, int(np.ceil(max(width, height) / 3200.0)))
        analysis_size = (
            max(1, int(np.ceil(width / stride))),
            max(1, int(np.ceil(height / stride))),
        )
        # 用跨步视图省去全幅插值。
        # 在采用此路径的大图中，笔画跨越多个源像素，在分析网格中仍有足够的采样。
        reduced_mask = enhanced_arr[::stride, ::stride]
        reduced_raw_mask = np.where(reduced_mask < threshold, 35, 255).astype(np.uint8)
        reduced_ink = _clean_ink_mask(
            reduced_raw_mask,
            analysis_size[0],
            analysis_size[1],
            mode,
            fast_repair=True,
        )
        ink_mask = cv2.resize(reduced_ink, (width, height), interpolation=cv2.INTER_NEAREST)
    else:
        raw_mask = np.where(mask_arr < threshold, 35, 255).astype(np.uint8)
        ink_mask = _clean_ink_mask(raw_mask, width, height, mode)
    progress(70, "根据原图补全笔画掩膜")
    ink_mask = _restore_source_strokes(
        ink_mask,
        source_gray_arr,
        source_rgb_arr,
    )
    progress(73, "校验笔画纹理与边缘")
    ink_mask = _refine_faint_stroke_edges(ink_mask, source_rgb_arr, source_cv_gray_arr)
    display_mask = _stroke_edge_band(ink_mask, enhanced_arr, threshold, mode)
    if max(width, height) >= 8000 and max(width, height) >= min(width, height) * 2.2:
        display_mask = _remove_white_long_page_background(display_mask, source_gray_arr)
    if mask_filter is not None:
        progress(75, "清理远离笔画的孤立杂点")
        mask_filter(display_mask, (source_dpi_x, source_dpi_y))
    # 输出为去背景图，所有保留的文字像素沿用源图 RGB。
    # 掩膜外设为全透明。
    # 二值掩膜可直接作为透明通道，省去再复制一次整图。
    source_rgba = original_rgb.convert("RGBA")
    # 沿用以往从数组导出的行为，避免源图元数据意外影响颜色解释或 TIFF 编码。
    source_rgba.info.clear()
    alpha = Image.fromarray(display_mask, mode="L")
    source_rgba.putalpha(alpha)
    alpha.close()
    transparent = source_rgba

    output_dir.mkdir(parents=True, exist_ok=True)
    stem = source.stem
    layered_path = output_path(output_dir, stem, output_format)
    preview_path = None
    progress(76, "准备透明文字图像")
    # 默认保留原始分辨率和像素尺寸。
    # 开启统一分辨率时，按设定值与原始分辨率的比例重采样。
    resize_factor_x = output_dpi_x / source_dpi_x
    resize_factor_y = output_dpi_y / source_dpi_y
    output_size = (
        max(1, int(round(original_size[0] * resize_factor_x))),
        max(1, int(round(original_size[1] * resize_factor_y))),
    )
    if output_size != original_size:
        transparent = transparent.resize(output_size, Image.Resampling.LANCZOS)
    del (original_rgb, original, source_rgb_arr, source_gray_arr, source_cv_gray_arr, source_rgba,
         normalized, norm_arr, bg_arr, bg_safe, corrected_arr, enhanced_arr, mask_arr, ink_mask, display_mask)
    if image_filter:
        image_filter(transparent)
    progress(90, "保存处理结果")
    if result_sink:
        result_sink(transparent, (round(output_dpi_x, 4), round(output_dpi_y, 4)))
    else:
        export_image(transparent, layered_path, output_format, white_background, (output_dpi_x, output_dpi_y),
                     overwrite=overwrite_output,
                     progress_callback=lambda value, message: progress(90 + int(value * .05), message))
    if generate_preview:
        progress(96, "生成预览")
        preview_root = preview_dir or (output_dir.parent / ".imagelab_previews" / output_dir.name)
        preview_root.mkdir(parents=True, exist_ok=True)
        (preview_root / f"{stem}_text-mask.png").unlink(missing_ok=True)
        preview_path = preview_root / f"{stem}_preview.png"
        if preview_composite_first and not preview_alpha:
            with Image.new("RGB", transparent.size, "white") as preview:
                with transparent.getchannel("A") as mask:
                    preview.paste(transparent, mask=mask)
                preview.thumbnail((6000, 6000), Image.Resampling.LANCZOS)
                preview.save(preview_path, format="PNG", compress_level=3)
        else:
            _save_preview(transparent, preview_path, preview_alpha)
    transparent.close()
    progress(100, "处理完成")
    return {
        "enhanced": layered_path.name,
        "layered_tif": layered_path.name,
        "transparent": layered_path.name,
        "enhanced_preview": str(preview_path or layered_path),
        "preview_path": str(preview_path or layered_path),
        "dpi": round(output_dpi_x, 4),
        "dpi_x": round(output_dpi_x, 4),
        "dpi_y": round(output_dpi_y, 4),
        "width": output_size[0],
        "height": output_size[1],
        "original_width": original_size[0],
        "original_height": original_size[1],
        "source_dpi": round(source_dpi_x, 4),
        "source_dpi_x": round(source_dpi_x, 4),
        "source_dpi_y": round(source_dpi_y, 4),
        "resample_factor": round(resize_factor_x, 6) if abs(resize_factor_x - resize_factor_y) < 1e-9 else None,
        "resample_factor_x": round(resize_factor_x, 6),
        "resample_factor_y": round(resize_factor_y, 6),
        "used_output_dpi": use_output_dpi,
        "confidence": round(min(99.0, 86.0 + (9.0 if keep_faint else 0.0)), 1),
    }


def _save_preview(transparent, preview_path, preview_alpha):
    with transparent.copy() as preview:
        preview.thumbnail((6000, 6000), Image.Resampling.LANCZOS)
        if preview_alpha:
            preview.save(preview_path, format="PNG", compress_level=3)
        else:
            with Image.new("RGB", preview.size, "white") as display:
                with preview.getchannel("A") as mask:
                    display.paste(preview, mask=mask)
                display.save(preview_path, format="PNG", compress_level=3)
