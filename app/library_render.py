
"""按固定物理尺寸渲染字形，并在检查后发布导出文件。"""
from __future__ import annotations

from dataclasses import dataclass
from math import ceil, cos, radians, sin
from pathlib import Path
import os
import re
import shutil
from tempfile import TemporaryDirectory
import time

import cv2
import numpy as np
from PIL import Image

from .exporting import export_image, normalize_format, read_text_image
from .character_project import fingerprint

TRANSFORM = {"scale": 100, "stretch_x": 100, "stretch_y": 100, "rotation": 0,
             "x": 0, "y": 0, "shear": 0, "perspective": 0}


def coordination_source(path):
    """裁掉原始单字外围的透明区域，不修改有墨色的像素。"""
    with read_text_image(path) as original:
        if path.suffix.lower() in (".jpg", ".jpeg"):
            with original.convert("L") as gray:
                with gray.point([255 if i < 245 else 0 for i in range(256)]) as alpha:
                    original.putalpha(alpha)
        bounds = original.getbbox(alpha_only=True)
        if not bounds:
            raise ValueError(f"没有可用笔画：{path.name}")
        return original.crop(bounds)


def coordination_quad(source_size, grid, margin=10, transform=None):
    """返回相对田字格中心的控制四边形，兼容已有统一记录。"""
    transform = transform or TRANSFORM
    if "quad" in transform:
        points = np.asarray(transform["quad"], dtype=np.float64)
        if points.shape != (4, 2) or not np.isfinite(points).all():
            raise ValueError("字形控制点无效。")
        return points * grid
    values = {**TRANSFORM, **transform}
    width, height = source_size
    fit = min(grid[0] / width, grid[1] / height) / (1 + margin / 50)
    hw = width * fit * values["scale"] * values["stretch_x"] / 20000
    hh = height * fit * values["scale"] * values["stretch_y"] / 20000
    points = np.array([[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]])
    points[:2, 0] *= 1 + values["perspective"] / 100
    points[2:, 0] *= 1 - values["perspective"] / 100
    points[:, 0] += points[:, 1] * values["shear"] / 100
    angle = radians(values["rotation"])
    points = points @ [[cos(angle), -sin(angle)], [sin(angle), cos(angle)]]
    points += [values["x"] * grid[0] / 100, values["y"] * grid[1] / 100]
    return points


def valid_coordination_quad(points):
    """避免透视四边形翻转、自交或收缩为线。"""
    edges = np.roll(points, -1, axis=0) - points
    following = np.roll(edges, -1, axis=0)
    turns = edges[:, 0] * following[:, 1] - edges[:, 1] * following[:, 0]
    return np.isfinite(points).all() and bool(np.all(turns > .05))


def render_coordinated_glyph(path, grid, transform, margin=10):
    """按原分辨率渲染字形，去掉非必要透明边并保持田字格中心。"""
    with coordination_source(path) as source:
        width, height = source.size
        quad = coordination_quad(source.size, grid, margin, transform)
        if not valid_coordination_quad(quad):
            raise ValueError("字形控制点相交或字形过小，无法保存。")
        corners = np.float32([[-.5, -.5], [width - .5, -.5], [width - .5, height - .5], [-.5, height - .5]])
        matrix = cv2.getPerspectiveTransform(corners, quad.astype(np.float32))
        # 双线性插值会在源边缘外半个像素仍保留笔画；先把这部分计入临时画布。
        padded = np.array([[-1, -1], [width, -1], [width, height], [-1, height]], dtype=np.float64)
        denominators = padded @ matrix[2, :2] + matrix[2, 2]
        if np.any(denominators <= 1e-6):
            # 极窄透视会让插值范围跨过消失线；只在有效字形轮廓内采样。
            support = quad
            clip_quad = True
        else:
            support = cv2.perspectiveTransform(padded[None], matrix)[0]
            clip_quad = False
        extents = np.maximum(np.abs(support).max(axis=0), np.abs(quad).max(axis=0))
        work = tuple(base + 2 * max(0, ceil(edge + 1 - base / 2)) for base, edge in zip(grid, extents))
        if work[0] * work[1] > 50_000_000 or max(work) > 32760 or max(source.size) > 32760:
            raise ValueError("变换后的画布过大，请缩小字形或移近田字格中心后再保存。")
        center = (np.asarray(work) - 1) / 2
        # 只重采样有笔画的局部，剩余大面积留白直接保留为全透明。
        first = np.maximum(0, np.floor(support.min(axis=0) + center).astype(int))
        end = np.minimum(work, np.ceil(support.max(axis=0) + center).astype(int) + 1)
        region = tuple(map(int, end - first))
        matrix[:2] += (center-first)[:, None] * matrix[2]
        rgba = np.asarray(source)
        alpha = rgba[:, :, 3].astype(np.float32) / 255
        weight = cv2.warpPerspective(alpha, matrix, region, flags=cv2.INTER_LINEAR)
        if clip_quad:
            mask = np.zeros(weight.shape, dtype=np.uint8)
            cv2.fillConvexPoly(mask, np.rint((quad+center-first)*256).astype(np.int32), 1, shift=8)
            weight *= mask
        with Image.fromarray(np.rint(weight * 255).astype(np.uint8)) as opacity:
            bounds = opacity.getbbox()
            if not bounds:
                raise ValueError(f"统一后的笔画太小：{path.name}")
            x0,y0,x1,y1 = bounds
            left,top = first + (x0,y0)
            trim_x = min(left, work[0]-first[0]-x1, (work[0]-grid[0])//2)
            trim_y = min(top, work[1]-first[1]-y1, (work[1]-grid[1])//2)
            final_size = work[0]-2*trim_x, work[1]-2*trim_y
            pixels = np.zeros((final_size[1], final_size[0], 4), dtype=np.uint8)
            patch = pixels[top-trim_y:top-trim_y+y1-y0, left-trim_x:left-trim_x+x1-x0]
            patch[:, :, 3] = np.asarray(opacity)[y0:y1, x0:x1]
        weight = weight[y0:y1, x0:x1]
        matrix[:2] -= np.array([[x0], [y0]]) * matrix[2]
        # 预乘透明度且逐通道计算，避免透明底色污染笔画，也降低大图峰值内存。
        for channel in range(3):
            color = cv2.warpPerspective(rgba[:, :, channel] * alpha, matrix, (x1-x0,y1-y0), flags=cv2.INTER_LINEAR)
            np.divide(color, weight, out=color, where=patch[:, :, 3] > 0)
            np.rint(color, out=color)
            np.clip(color, 0, 255, out=color)
            patch[:, :, channel] = np.where(patch[:, :, 3], color, 0)
        return Image.fromarray(pixels)


def render_glyph(path, canvas, grid, transform, margin=10, preview_limit=None):
    """将完整字形映射到方格内，拒绝会裁断笔画的变换。"""
    with read_text_image(path) as original:
        if path.suffix.lower() in (".jpg", ".jpeg"):
            gray = np.asarray(original.convert("L"))
            yy, xx = np.nonzero(gray < 245)
            bounds = (int(xx.min()), int(yy.min()), int(xx.max()) + 1,
                      int(yy.max()) + 1) if len(xx) else None
        else:
            bounds = original.getchannel("A").getbbox()
        if not bounds:
            raise ValueError(f"没有可用笔画：{path.name}")
        with original.crop(bounds) as cropped:
            if min(cropped.size) == 1:
                # 计算透视矩阵时，每个方向至少需要两个采样点。
                expanded = Image.new("RGBA", (max(2, cropped.width), max(2, cropped.height)))
                expanded.paste(cropped)
                pixels = np.array(expanded)
                expanded.close()
            else:
                pixels = np.array(cropped)
    height, width = pixels.shape[:2]
    fit = min(grid[0] / (width * (1 + margin / 50)),
              grid[1] / (height * (1 + margin / 50)))
    scale = transform["scale"] / 100
    half_w = (width - 1) * fit * scale * transform["stretch_x"] / 200
    half_h = (height - 1) * fit * scale * transform["stretch_y"] / 200
    target = np.array([[-half_w, -half_h], [half_w, -half_h],
                       [half_w, half_h], [-half_w, half_h]], dtype=np.float32)
    target[:2, 0] *= 1 + transform["perspective"] / 100
    target[2:, 0] *= 1 - transform["perspective"] / 100
    target[:, 0] += target[:, 1] * transform["shear"] / 100
    angle = radians(transform["rotation"])
    target = target @ np.array([[cos(angle), -sin(angle)], [sin(angle), cos(angle)]], dtype=np.float32)
    target += [(canvas[0] - 1) / 2 + transform["x"] * grid[0] / 100,
               (canvas[1] - 1) / 2 + transform["y"] * grid[1] / 100]
    if (np.any(target < -.5) or np.any(target > np.array(canvas) - .5)
            or abs(cv2.contourArea(target)) < .1):
        raise ValueError("当前变换会超出字库画布或使字形过小，请调整位置或缩放。")
    if preview_limit and max(canvas) > preview_limit:
        ratio = preview_limit / max(canvas)
        scaled = tuple(max(1, round(value * ratio)) for value in canvas)
        target = (target + .5) * (np.asarray(scaled) / np.asarray(canvas)) - .5
        target = target.astype(np.float32)
        canvas = scaled
    corners = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
    matrix = cv2.getPerspectiveTransform(corners, target)
    # 使用预乘透明度，避免透明背景中的颜色渗入笔画边缘。
    color = pixels.astype(np.float32)
    color[:, :, :3] *= color[:, :, 3:] / 255
    result = cv2.warpPerspective(color, matrix, tuple(canvas), flags=cv2.INTER_LINEAR)
    np.divide(result[:, :, :3] * 255, result[:, :, 3:], out=result[:, :, :3],
              where=result[:, :, 3:] > 0)
    return Image.fromarray(np.clip(np.rint(result), 0, 255).astype(np.uint8))


@dataclass(frozen=True)
class ExportNaming:
    """空字段组合代表沿用原文件名。"""

    fields: tuple[str, ...] = ()
    separator: str = "-"
    literal: str = ""


@dataclass(frozen=True)
class GlyphExportEntry:
    """保存清单中已确认的来源和目标。"""

    glyph: object
    relative: Path
    source: Path
    source_stamp: dict
    expected_canvas: tuple | None
    existing: dict | None


_INVALID_COMPONENT = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_RESERVED_COMPONENT = re.compile(r'(?i)^(CON|PRN|AUX|NUL|CONIN\$|CONOUT\$|COM[1-9¹²³]|LPT[1-9¹²³])(?:\.|$)')


def _export_component(text, *, fix=False):
    if fix:
        text = _INVALID_COMPONENT.sub("_", text).strip().rstrip(". ") or "未命名"
        if _RESERVED_COMPONENT.match(text):
            text = "_" + text
    if (not text or text[-1] in ". " or _INVALID_COMPONENT.search(text)
            or _RESERVED_COMPONENT.match(text) or len(text.encode("utf-16-le")) > 510):
        raise ValueError(f"文件名或目录名无效：{text or '空名称'}")
    return text


def export_relative_path(glyph, output_format, layout="flat", naming=ExportNaming()):
    """依据原图序号生成清单和实际导出共用的相对路径。"""
    page = _export_component(Path(glyph.page).stem, fix=True)
    label = _export_component(glyph.label.strip() or "未识别", fix=True)
    if naming.fields:
        fields = dict(character=label, page=page, sequence=f"{glyph.sequence:03d}" if glyph.sequence else "",
                      literal=naming.literal.strip(), empty="")
        if any(field not in fields for field in naming.fields):
            raise ValueError("文件名包含未知字段。")
        parts = [fields[field] for field in naming.fields if field != "empty"]
        if not parts or not any(parts):
            raise ValueError("请设置至少一个非空的文件名字段。")
        if _INVALID_COMPONENT.search(naming.separator) or any(_INVALID_COMPONENT.search(part) for part in parts):
            raise ValueError('指定文字和分隔符不能含有 Windows 文件名禁用字符。')
        name = f"{_export_component(naming.separator.join(part for part in parts if part))}.{output_format}"
    else:
        name = glyph.path.name
        if normalize_format(glyph.path.suffix.lstrip(".")) != normalize_format(output_format):
            name = f"{glyph.path.stem}.{output_format}"
    folder = {"flat": "", "page": page, "character": label}[layout]
    return Path(folder) / _export_component(name)


def _export_target(project, destination, relative):
    target = destination / relative
    resolved = target.resolve()
    protected = (project.original, project.initialized, project.characters, project.coordinated, project.metadata)
    if (not resolved.is_relative_to(destination) or any(resolved.is_relative_to(folder) for folder in protected)
            or target.is_symlink() or (target.exists() and not target.is_file())
            or (target.parent.exists() and not target.parent.is_dir())):
        raise ValueError(f"目标路径不可用于导出：{target}")
    return target


def plan_library_export(project, glyphs, destination, source_mode, layout, naming, report=lambda *_: None):
    """检查来源、路径和本批重名，生成只读清单。"""
    destination = Path(destination).resolve()
    if destination.exists() and not destination.is_dir():
        raise ValueError("导出目录指向现有文件。")
    spec = project.spec
    canvas = (spec["width"], spec["height"])
    entries, seen, collisions = [], {}, {}
    for index, glyph in enumerate(glyphs, 1):
        if index == 1 or index % 32 == 0:
            report(round(100 * (index - 1) / len(glyphs)), f"检查字形 {index}/{len(glyphs)}")
        source_stamp = fingerprint(glyph.path)
        if glyph.file_fingerprint and source_stamp != glyph.file_fingerprint:
            raise ValueError(f"单字图片已改变：{glyph.path.name}")
        record = project.coordinate_record(glyph) if source_mode != "extracted" else {}
        ready = project.coordinated_path(glyph, record) if record else None
        if not ready and source_mode == "coordinated":
            raise ValueError(f"统一字形不可用，请重新载入字库：{glyph.path.name}")
        relative = export_relative_path(glyph, spec["format"], layout, naming)
        key = str(relative).casefold()
        if key in seen:
            collisions.setdefault(key, [seen[key]]).append(glyph.path.name)
        else:
            seen[key] = glyph.path.name
        target = _export_target(project, destination, relative)
        if ready:
            source_stamp = record["output"]
        entries.append(GlyphExportEntry(glyph, relative, ready or glyph.path, source_stamp,
            tuple(record.get("canvas", canvas)) if ready else None, fingerprint(target) if target.is_file() else None))
    return destination, entries, collisions


def publish_library_export(project, destination, entries, conflict, report):
    """先暂存字图，再按清单发布，提交失败时恢复已替换的输出。"""
    spec = project.spec
    canvas = (spec["width"], spec["height"])
    if len({str(entry.relative).casefold() for entry in entries}) != len(entries):
        raise ValueError("同一批次包含重复的目标文件名。")
    included = [entry for entry in entries if not (entry.existing and conflict == "skip")]
    if conflict != "overwrite" and any(entry.existing for entry in included):
        raise FileExistsError("导出目录已有同名文件。")
    if not included:
        return {"count": 0, "skipped": len(entries), "folder": str(destination), "time": time.time()}
    destination.mkdir(parents=True, exist_ok=True)
    prepared = []
    with TemporaryDirectory(prefix=".导出-", dir=destination) as temp:
        stage = Path(temp)
        for index, entry in enumerate(included, 1):
            report(round(96 * (index - 1) / len(included)), f"准备 {index}/{len(included)} · {entry.relative}")
            target = _export_target(project, destination, entry.relative)
            glyph = entry.glyph
            if fingerprint(entry.source) != entry.source_stamp:
                raise ValueError(f"字形已改变，请重新预览：{glyph.path.name}")
            if entry.expected_canvas:
                image = read_text_image(entry.source)
            else:
                image = render_glyph(glyph.path, canvas, canvas, TRANSFORM, glyph.margin)
            with image:
                if entry.expected_canvas and (image.size != entry.expected_canvas or any(
                        actual < minimum or (actual - minimum) % 2 for actual, minimum in zip(image.size, canvas))
                        or not image.getbbox(alpha_only=True)):
                    raise ValueError(f"统一字形不可用：{glyph.path.name}")
                staged = stage / str(index) / entry.relative.name
                staged.parent.mkdir()
                export_image(image, staged, spec["format"], spec.get("white", False), (spec["dpi"],) * 2)
            if fingerprint(entry.source) != entry.source_stamp:
                raise ValueError(f"字形在导出期间已改变：{glyph.path.name}")
            prepared.append((entry, target, staged))
        for entry, target, staged in prepared:
            if (fingerprint(target) if target.is_file() else None) != entry.existing:
                raise ValueError(f"目标文件已改变，请重新预览：{entry.relative}")
            if entry.existing:
                shutil.copy2(target, staged.parent / ".原文件备份")
        report(98, "正在提交字库文件")
        committed = []
        try:
            for entry, target, staged in prepared:
                target = _export_target(project, destination, entry.relative)
                target.parent.mkdir(parents=True, exist_ok=True)
                if entry.existing:
                    if fingerprint(target) != entry.existing:
                        raise ValueError(f"目标文件已改变，请重新预览：{entry.relative}")
                    staged.replace(target)
                elif os.name == "nt":
                    staged.rename(target)
                else:
                    os.link(staged, target)
                committed.append((entry, target, staged))
        except (OSError, ValueError):
            for entry, target, staged in reversed(committed):
                if entry.existing:
                    (staged.parent / ".原文件备份").replace(target)
                else:
                    target.unlink(missing_ok=True)
            raise
    return {"count": len(included), "skipped": len(entries) - len(included),
            "folder": str(destination), "time": time.time()}


def export_library(project, glyphs, destination, coordinated, conflict, report):
    """保留原有调用方式，使用统一的清单和导出流程。"""
    destination, entries, collisions = plan_library_export(
        project, glyphs, destination, "mixed" if coordinated else "extracted", "flat", ExportNaming())
    if collisions:
        raise ValueError("同一批次包含重复的目标文件名。")
    return publish_library_export(project, destination, entries, conflict, report)
