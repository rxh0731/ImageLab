"""管理独立单字项目、增量导出和持久化校对记录。"""
from __future__ import annotations

from dataclasses import asdict, fields, replace
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
from stat import S_ISREG
import tempfile
import time
import uuid

import numpy as np
from PIL import Image

from .exporting import export_image, normalize_format, read_dpi, read_text_image
from .ocr_models import DEFAULT_MODEL, model_info, pipeline_info, recognize_regions as recognize_with_model
from .segmentation import (CharacterRegion, crop_character, effective_character_image,
                           safe_label, segment_characters,
                           trim_character_transparency, CHARACTER_CROP_VERSION,
                           SEGMENTATION_VERSION, is_long_page)
from .timing import write_timing, time_page_stage
from .diagnostics import task_checkpoint

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp", ".psd"}
DEFAULT_SETTINGS = {"reading_order": "vertical_rl", "format": "png", "white_background": False,
                    "margin_percent": 10, "use_output_dpi": False, "dpi": 300,
                    "allow_missing_dpi": False, "fallback_dpi": 300}
SEGMENTATION_ADJUSTMENTS = ("projection_gap_scale", "fragment_gap_scale", "minimum_ink_scale")
SEGMENTATION_POSTPROCESS_VERSION = 1


class CharacterCancelled(Exception):
    pass


def page_files(directory: Path) -> list[Path]:
    return sorted((p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES),
                  key=lambda p: p.name.casefold())


def fingerprint(path: Path) -> dict:
    stat = path.stat()
    return {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def source_key(path: Path) -> str:
    return hashlib.sha256(str(path.resolve()).casefold().encode("utf-8")).hexdigest()[:24]


def record_path(root: Path, source: Path) -> Path:
    return root / ".imagelab-review" / f"{source_key(source)}.json"


def save_record(root: Path, record: dict) -> None:
    path = record_path(root, Path(record["source"]))
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f".{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def load_record(root: Path, source: Path) -> dict | None:
    canonical = str(source.resolve()).casefold()
    key = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:24]
    path = root / ".imagelab-review" / f"{key}.json"
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    record = json.loads(text)
    if not isinstance(record, dict):
        raise ValueError("校对记录格式有误。")
    if record.get("version") != 1 or record.get("fingerprint") != fingerprint(source):
        return None
    if canonical != str(record.get("source", "")).casefold():
        return None
    return record


def regions_from_record(record: dict) -> list[CharacterRegion]:
    keys = {item.name for item in fields(CharacterRegion)}
    return [CharacterRegion(**{k: v for k, v in item.items() if k in keys}) for item in record["regions"]]


def source_resolution(source: Path) -> tuple[tuple[float, float], bool]:
    dpi = read_dpi(source, fallback=float("nan"))
    missing = not all(math.isfinite(v) and v > 0 for v in dpi)
    return ((300.0, 300.0) if missing else dpi), missing


def needs_resegmentation(record: dict | None, size: tuple[int, int] | list[int]) -> bool:
    """查找仍使用旧版自动边界的记录。"""
    if not record or record.get("segmentation_version", 1) >= SEGMENTATION_VERSION:
        return False
    width, height = size
    order = record.get("reading_order", "vertical_rl")
    return is_long_page(width, height, order) or any(
        region.get("boundary_mode") == "polygon" and not region.get("boundary_edited")
        for region in record["regions"])


def segment_page_regions(image, reading_order, implementation=None, segmentation_params=None):
    """从透明度或灰度分析图生成字框，保留输入图像。"""
    task_checkpoint("准备分字掩膜", 图片尺寸=image.size)
    with image.getchannel("A") as channel:
        mask = np.asarray(channel)
    if np.all(mask == 255):
        with image.convert("L") as gray:
            mask = np.where(np.asarray(gray) < 245, 255, 0).astype(np.uint8)
    segment = implementation.segment_characters if implementation else segment_characters
    options = {key: segmentation_params[key] for key in SEGMENTATION_ADJUSTMENTS
               if segmentation_params is not None and key in segmentation_params}
    task_checkpoint("进入分字计算", 实现=getattr(segment, "__module__", ""), 阅读顺序=reading_order, 分字参数=options)
    regions = segment(mask, reading_order, **options)
    task_checkpoint("分字计算返回", 字框数=len(regions) if regions is not None else 0)
    if regions:
        regions, merged_regions = merge_fragmented_character_regions(regions, reading_order)
        if merged_regions:
            task_checkpoint("合并疑似同字碎框", 合并组数=len(merged_regions), 当前字框数=len(regions))
    return regions


def merge_fragmented_character_regions(regions, reading_order):
    """合并紧邻且整体尺寸符合单字的上下或左右笔画碎框。"""
    if len(regions) < 2:
        return list(regions), []

    vertical = reading_order == "vertical_rl"
    along_start = "y" if vertical else "x"
    along_size = "height" if vertical else "width"
    cross_start = "x" if vertical else "y"
    cross_size = "width" if vertical else "height"
    pitch = float(np.median([max(region.width, region.height) for region in regions]))
    if pitch <= 0:
        return list(regions), []

    ordered = sorted(enumerate(regions), key=lambda item: (getattr(item[1], along_start),
                                                            getattr(item[1], cross_start)))

    def bounds(group):
        along_lo = min(getattr(region, along_start) for _, region in group)
        along_hi = max(getattr(region, along_start) + getattr(region, along_size) for _, region in group)
        cross_lo = min(getattr(region, cross_start) for _, region in group)
        cross_hi = max(getattr(region, cross_start) + getattr(region, cross_size) for _, region in group)
        return along_lo, along_hi, cross_lo, cross_hi

    def may_join(group, candidate_index, candidate):
        members = [region for _, region in group]
        if max([getattr(region, along_size) for region in members] +
               [getattr(candidate, along_size)]) > pitch * .66:
            return False
        previous = members[-1]
        previous_end = getattr(previous, along_start) + getattr(previous, along_size)
        gap = max(0, getattr(candidate, along_start) - previous_end)
        if gap > pitch * .20:
            return False

        current = group + [(None, candidate)]
        along_lo, along_hi, cross_lo, cross_hi = bounds(current)
        cross_span = cross_hi - cross_lo
        along_span = along_hi - along_lo
        if not pitch * .48 <= along_span <= pitch * 1.20:
            return False
        if not pitch * .64 <= cross_span <= pitch * 1.16:
            return False

        center = (cross_lo + cross_hi) / 2
        for region in members + [candidate]:
            region_center = getattr(region, cross_start) + getattr(region, cross_size) / 2
            if abs(region_center - center) > pitch * .18:
                return False
            if cross_span and min(cross_hi, getattr(region, cross_start) + getattr(region, cross_size)) - max(
                    cross_lo, getattr(region, cross_start)) < min(cross_span, getattr(region, cross_size)) * .58:
                return False
        member_indexes = {index for index, _ in group} | {candidate_index}
        union_along = (along_lo, along_hi)
        union_cross = (cross_lo, cross_hi)
        for other_index, other in enumerate(regions):
            if other_index in member_indexes:
                continue
            other_along = (getattr(other, along_start),
                           getattr(other, along_start) + getattr(other, along_size))
            other_cross = (getattr(other, cross_start),
                           getattr(other, cross_start) + getattr(other, cross_size))
            along_overlap = min(union_along[1], other_along[1]) - max(union_along[0], other_along[0])
            cross_overlap = min(union_cross[1], other_cross[1]) - max(union_cross[0], other_cross[0])
            other_center = sum(other_cross) / 2
            if (along_overlap > pitch * .12 and cross_overlap > pitch * .12
                    and abs(other_center - center) > pitch * .28):
                return False
        return True

    groups = []
    consumed = set()
    for position, (index, region) in enumerate(ordered):
        if index in consumed:
            continue
        group = [(index, region)]
        cursor = position + 1
        while cursor < len(ordered):
            candidate_index, candidate = ordered[cursor]
            if candidate_index in consumed:
                cursor += 1
                continue
            if may_join(group, candidate_index, candidate):
                group.append((candidate_index, candidate))
                consumed.add(candidate_index)
                cursor += 1
                continue
            candidate_start = getattr(candidate, along_start)
            group_end = max(getattr(item, along_start) + getattr(item, along_size) for _, item in group)
            if candidate_start - group_end > pitch * .20:
                break
            cursor += 1
        groups.append(group)

    indexed_result = []
    merged = []
    for group in groups:
        if len(group) == 1:
            indexed_result.append((group[0][0], group[0][1]))
            continue
        source_regions = [region for _, region in group]
        left = min(region.x for region in source_regions)
        top = min(region.y for region in source_regions)
        right = max(region.x + region.width for region in source_regions)
        bottom = max(region.y + region.height for region in source_regions)
        combined = CharacterRegion(left, top, right - left, bottom - top,
                                   "未识别", "待校对", needs_review=True)
        indexed_result.append((min(index for index, _ in group), combined))
        merged.append(combined)
    result = [region for _, region in sorted(indexed_result, key=lambda item: item[0])]
    return result, merged


def analyze_page(source: Path, reading_order: str, progress=None, cancelled=lambda: False,
                 implementation=None, ocr_threshold=.50, *, segmentation_params=None,
                 ocr_model_id=DEFAULT_MODEL, keep_low_candidates=False,
                 review_characters="", recognize=True) -> tuple[Image.Image, dict]:
    started = time.perf_counter()

    def report(value, message):
        if cancelled():
            raise CharacterCancelled()
        if progress:
            progress(value, message)

    image = None
    try:
        initial_fingerprint = fingerprint(source)
        report(2, "读取输入图片，不重新去背景")
        task_checkpoint("读取单字提取输入", 图片=source)
        load_started = time.perf_counter()
        image = read_text_image(source)
        dpi, missing = source_resolution(source)
        write_timing("单字输入读取", source, time.perf_counter() - load_started)
        report(12, "分析单字区域")
        crop_region = implementation.crop_character if implementation else crop_character
        effective_image = implementation.effective_character_image if implementation else effective_character_image
        segmentation_started = time.perf_counter()
        regions = segment_page_regions(image, reading_order, implementation, segmentation_params)
        segmentation_seconds = time.perf_counter() - segmentation_started
        write_timing("单字分割", source, segmentation_seconds, 字数=len(regions))
        ocr_started = time.perf_counter()
        if recognize:
            task_checkpoint("开始文字识别", 模型=ocr_model_id, 字框数=len(regions))
        if recognize and keep_low_candidates:
            recognize_for_review(image, regions, ocr_threshold,
                                 lambda v, m: report(20 + int(v * .65), m), ocr_model_id)
        elif recognize:
            recognize_with_model(image, regions, ocr_threshold, lambda v, m: report(20 + int(v * .65), m),
                                 model_id=ocr_model_id)
        else:
            for region in regions:
                region.ocr_pending = True
        model_name = model_info(ocr_model_id).name if recognize else None
        ocr_seconds = time.perf_counter() - ocr_started if recognize else 0.0
        if recognize:
            flag_outside_character_table(regions, review_characters)
            task_checkpoint("文字识别返回", 模型=model_name)
            write_timing("文字识别", source, ocr_seconds, algorithm=model_name)
        check_started = time.perf_counter()
        for region in regions:
            report(86, "检查单字有效笔画")
            with crop_region(image, region, 0) as crop:
                effective, uncertain = effective_image(crop)
                effective.close()
                region.needs_review |= uncertain
        write_timing("识别后字形检查", source, time.perf_counter() - check_started, 字数=len(regions))
        report(90, "生成单字校对记录")
        if fingerprint(source) != initial_fingerprint:
            raise ValueError("识别期间输入图片已改变，请重新分析。")
        record = {"version": 1, "source": str(source.resolve()), "fingerprint": initial_fingerprint,
                  "size": list(image.size), "dpi": list(dpi), "dpi_missing": missing,
                  "reading_order": reading_order, "segmentation_version":
                      implementation.SEGMENTATION_VERSION if implementation else SEGMENTATION_VERSION,
                  "stage_seconds": {"characters": round(segmentation_seconds, 3), "ocr": round(ocr_seconds, 3)},
                  "regions": [asdict(r) for r in regions],
                  "exports": {}, "analysis_seconds": round(time.perf_counter() - started, 3)}
        if recognize:
            record.update(ocr_model=model_name, ocr_model_id=ocr_model_id,
                          ocr_pipeline=pipeline_info(ocr_model_id), ocr_completed=True)
        else:
            record.update(glyph_naming="sequence", ocr_completed=False)
        return image, record
    except BaseException:
        if image is not None:
            image.close()
        raise


def recognize_for_review(image, regions, threshold, report, model_id=DEFAULT_MODEL):
    """保留人工校对；识别先在副本完成，成功后提交待处理字框。"""
    targets = [region for region in regions if not region.manually_reviewed or region.ocr_pending]
    working = [replace(region) for region in targets]
    for region in working:
        region.label, region.status = "未识别", "待校对"
        region.recognition_score = 0.0
        region.manually_reviewed = False
    recognize_with_model(image, working, 0.0, report, model_id=model_id)
    for original, region in zip(targets, working):
        if region.label == "未识别" or region.recognition_score < threshold:
            region.status = "待校对"
        region.ocr_pending = False
        for key in ("label", "status", "recognition_score", "manually_reviewed", "ocr_pending"):
            setattr(original, key, getattr(region, key))


def has_saved_characters(record):
    """区分已保存字形与仅存在字框的页面，兼容旧版提取记录。"""
    return bool(record and record.get("analyzed", True) and record.get("regions")
                and all(region["uid"] in record.get("exports", {}) for region in record["regions"]))


def saved_character_paths(root, record, regions=None):
    """核验已保存单字的来源、边界及文件版本，防止识别过期字形。"""
    source = Path(record["source"])
    if fingerprint(source) != record["fingerprint"]:
        raise ValueError("初始化图已改变，请先重新提取并保存单字。")
    config = _export_config(record, record.get("export_settings", {}))
    folder = root / source.stem
    paths = []
    for region in regions if regions is not None else regions_from_record(record):
        entry = record.get("exports", {}).get(region.uid, {})
        name = entry.get("name", "")
        if not name or name in (".", "..") or any(char in name for char in "/\\:"):
            raise ValueError("当前页有尚未保存的单字，请先进入单字提取保存。")
        path = folder / name
        if not _owned(path, entry):
            raise ValueError(f"单字图片缺失或已改变，请重新提取并保存：{name}")
        if entry.get("recipe") != _recipe(record, region, config, name):
            raise ValueError("字框或提取参数已改变，请先保存单字，再执行识别。")
        paths.append(path)
    return paths


def pending_ocr_uids(record):
    """找出待识别字框，以及没有当前字形识别来源的未识别字框。"""
    exports = record.get("exports", {})
    sources = record.get("ocr_sources", {})
    targets = set()
    for region in record["regions"]:
        uid = region["uid"]
        if region.get("ocr_pending"):
            targets.add(uid)
        elif region.get("label") in (None, "", "未识别"):
            saved_fingerprint = exports.get(uid, {}).get("file_fingerprint")
            if not saved_fingerprint or sources.get(uid) != saved_fingerprint:
                targets.add(uid)
    return targets


def ocr_is_complete(record):
    """校验待识别字框和未识别字框均有当前字形对应的识别结果。"""
    return has_saved_characters(record) and not pending_ocr_uids(record)


def recognize_saved_page(root, record, recognition, report, cancelled=lambda: False, *, pending_only=False):
    """识别已落盘的单字，成功后返回整页副本，失败或取消保留原记录。"""
    from copy import deepcopy
    from .library_project import running_binding
    if not has_saved_characters(record):
        raise ValueError("请先在单字提取中提取并保存当前页字形。")
    result = deepcopy(record)
    result.setdefault("glyph_naming", "saved")
    regions = regions_from_record(result)
    targets = regions
    if pending_only:
        pending = pending_ocr_uids(result)
        targets = [region for region in regions if region.uid in pending]
    paths = saved_character_paths(root, result, targets)
    executed = running_binding("ocr", recognition)
    model_id = executed["params"].get("ocr_model_id", DEFAULT_MODEL)
    threshold = executed["params"].get("ocr_threshold", .50)

    def progress(value, message):
        if cancelled():
            raise CharacterCancelled()
        if report:
            report(value, message)

    started = time.perf_counter()
    for region in targets:
        region.label, region.status = "未识别", "待校对"
        region.recognition_score = 0.0
        region.manually_reviewed = False
    progress(0, f"识别已保存单字，共 {len(targets)} 字")
    recognize_with_model(None, targets, 0.0, progress, model_id=model_id, glyph_paths=paths)
    for region in targets:
        region.ocr_pending = False
        if region.label == "未识别" or region.recognition_score < threshold:
            region.status = "待校对"
    flag_outside_character_table(targets, executed["params"].get("review_characters", ""))
    progress(100, "文字识别完成")
    saved_character_paths(root, result, targets)
    elapsed = time.perf_counter() - started
    result.update(regions=[asdict(region) for region in regions], recognition_binding=executed,
                  ocr_model=model_info(model_id).name, ocr_model_id=model_id,
                  ocr_pipeline=pipeline_info(model_id))
    result.setdefault("stage_seconds", {})["ocr"] = round(elapsed, 3)
    result.setdefault("ocr_sources", {}).update({region.uid: fingerprint(path) for region, path in zip(targets, paths)})
    result["ocr_completed"] = ocr_is_complete(result)
    write_timing("文字识别", Path(result["source"]), elapsed, algorithm=model_info(model_id).name,
                 版本=executed, 字数=len(targets), 输入="已保存单字")
    return result


def flag_outside_character_table(regions, characters):
    """保留原识别文字，把不在校对字表中的候选标为待校对。"""
    if not characters:
        return
    allowed = set(characters)
    for region in regions:
        if not region.manually_reviewed and region.label != "未识别" and region.label not in allowed:
            region.status = "待校对"
            region.needs_review = True


def refresh_record_geometry(image: Image.Image, record: dict) -> dict:
    """
    更新旧校对记录的边界，保留已识别的文字、确认状态和区域标识。
    新版分割仅提供字框和自动多边形。
    """
    if image.mode == "RGBA":
        with image.getchannel("A") as channel:
            alpha = np.asarray(channel)
    else:
        with image.convert("RGBA") as rgba, rgba.getchannel("A") as channel:
            alpha = np.asarray(channel)
    if np.all(alpha == 255):
        with image.convert("L") as gray:
            alpha = np.where(np.asarray(gray) < 245, 255, 0).astype(np.uint8)
    current = segment_characters(alpha, record.get("reading_order", "vertical_rl"))
    previous = regions_from_record(record)

    def intersection_over_union(first, second):
        width = max(0, min(first.x + first.width, second.x + second.width) - max(first.x, second.x))
        height = max(0, min(first.y + first.height, second.y + second.height) - max(first.y, second.y))
        overlap = width * height
        return overlap / (first.area + second.area - overlap) if overlap else 0.

    # 只更新归属明确的空间匹配。
    # 用户可调整顺序、合并或删除字框，因此识别记录须按空间位置匹配。
    matches = {}
    competing = set()
    for index, old in enumerate(previous):
        options = [new_index for new_index, new in enumerate(current)
                   if intersection_over_union(old, new) > .5]
        if len(options) == 1:
            new_index = options[0]
            if new_index in matches:
                competing.add(new_index)
            matches[new_index] = index
    changed = False
    for new_index, old_index in matches.items():
        old, new = previous[old_index], current[new_index]
        if new_index in competing or old.boundary_edited:
            continue
        old.needs_review |= new.needs_review
        if new.boundary_mode != "polygon" and (new.needs_review or old.boundary_mode != "polygon"):
            continue
        geometry = ("x", "y", "width", "height", "boundary_mode", "polygon")
        for key in geometry:
            value = getattr(new, key)
            if value != getattr(old, key):
                changed = True
                setattr(old, key, value)

    record["regions"] = [asdict(region) for region in previous]
    record["segmentation_version"] = SEGMENTATION_VERSION
    if changed:
        record["thumbnail_version"] = 0
        record["thumbnail_boxes"] = {}
        record["pending_export"] = bool(record.get("exports"))
    return record


def _owned(path: Path, entry: dict) -> bool:
    try:
        info = path.stat()
    except OSError:
        return False
    return (S_ISREG(info.st_mode)
            and entry.get("file_fingerprint") == {"size": info.st_size, "mtime_ns": info.st_mtime_ns})


def _export_file_stamp(path):
    try:
        return fingerprint(path)
    except FileNotFoundError:
        return None


def _publish_page_exports(folder, changes, root, updated_record, expected_record):
    """一起提交单字文件与校对记录；写入失败时恢复已经改动的文件。"""
    backup_dir = None
    committed = []
    keep_backups = False
    try:
        for path, staged, expected in changes:
            if _export_file_stamp(path) != expected:
                raise FileExistsError(f"单字文件在保存期间已改变：{path}")
            backup = None
            if expected is not None:
                if backup_dir is None:
                    backup_dir = Path(tempfile.mkdtemp(prefix=".imagelab-backup-", dir=folder))
                backup = backup_dir / path.name
                try:
                    os.link(path, backup)
                except OSError:
                    shutil.copy2(path, backup)
            if staged is None:
                path.unlink()
            elif expected is None:
                if os.name == "nt":
                    staged.rename(path)
                else:
                    os.link(staged, path)
            else:
                staged.replace(path)
            committed.append((path, backup))
        if _export_file_stamp(record_path(root, Path(updated_record["source"]))) != expected_record:
            raise FileExistsError("校对记录在保存期间已改变，请重新载入后再保存。")
        save_record(root, updated_record)
    except Exception as exc:
        failures = []
        for path, backup in reversed(committed):
            try:
                if backup is None:
                    path.unlink(missing_ok=True)
                else:
                    backup.replace(path)
            except OSError:
                failures.append(path.name)
        if failures:
            keep_backups = True
            location = f"，旧文件备份位于 {backup_dir}" if backup_dir is not None else ""
            raise OSError(f"单字保存失败，以下文件无法恢复：{'、'.join(failures)}{location}") from exc
        raise
    finally:
        if backup_dir is not None and not keep_backups:
            try:
                for backup in backup_dir.iterdir():
                    backup.unlink()
                backup_dir.rmdir()
            except OSError:
                pass


def _resolutions(record: dict, config: dict):
    source_dpi = tuple(record["dpi"])
    if record.get("dpi_missing"):
        if not config["allow_missing_dpi"]:
            raise ValueError("输入图片缺少有效 DPI，请勾选“缺失 DPI 时使用指定值”并设置分辨率。")
        source_dpi = (float(config["fallback_dpi"]),) * 2
    output_dpi = (float(config["dpi"]),) * 2 if config["use_output_dpi"] else source_dpi
    if any(not math.isfinite(v) or v <= 0 for v in (*source_dpi, *output_dpi)):
        raise ValueError("图片分辨率必须为有效正数。")
    return source_dpi, output_dpi


def _crop_algorithm(record):
    binding = record.get("algorithm_binding")
    if not binding:
        return None
    from .library_project import bound_algorithm
    return bound_algorithm("characters", binding)


def _recipe(record, region, config, name):
    source_dpi, output_dpi = _resolutions(record, config)
    fmt = normalize_format(config["format"])
    recipe = {"box": [region.x, region.y, region.width, region.height],
              "boundary_mode": region.boundary_mode,
              "polygon": region.polygon,
              "source": record["fingerprint"], "margin": config["margin_percent"],
              "source_dpi": source_dpi, "output_dpi": output_dpi,
              "format": fmt, "white": config["white_background"],
              "crop_version": (record.get("algorithm_binding") or CHARACTER_CROP_VERSION)}
    if fmt == "psd" or fmt == "tif" and config["white_background"]:
        recipe["layer_name"] = Path(name).stem
    return hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()


def _export_config(record, settings):
    config = {**DEFAULT_SETTINGS, **settings}
    binding = record.get("algorithm_binding")
    if binding:
        config["margin_percent"] = binding["params"].get("margin_percent", 10)
    return config


def character_filename(record, region, sequence, fmt):
    """让提取序号独立于识别文字，同时兼容旧版已命名图片。"""
    stem = Path(record["source"]).stem
    if record.get("glyph_naming") == "sequence":
        return f"{stem}-{sequence:03d}.{fmt}"
    if record.get("glyph_naming") == "saved":
        saved = record.get("exports", {}).get(region.uid, {}).get("name")
        if saved:
            return saved
    return f"{safe_label(region.label)}-{stem}-{sequence:03d}.{fmt}"


def needs_export_pixels(record: dict, root: Path, settings: dict, only_uids: set[str] | None = None) -> bool:
    """批量任务再次运行时，无需解码整页即可检查文件是否仍可复用。"""
    config = _export_config(record, settings)
    _resolutions(record, config)
    source = Path(record["source"])
    for i, region in enumerate(regions_from_record(record), 1):
        if only_uids is not None and region.uid not in only_uids:
            continue
        name = character_filename(record, region, i, normalize_format(config['format']))
        previous = record.get("exports", {}).get(region.uid, {})
        if (previous.get("recipe") != _recipe(record, region, config, name)
                or not _owned(root / source.stem / previous.get("name", "__missing__"), previous)):
            return True
    return False


@time_page_stage("单字文件导出")
def sync_exports(image: Image.Image | None, record: dict, root: Path, settings: dict,
                 include_pending: bool = True, progress=None, cancelled=lambda: False,
                 overwrite: bool = False, only_uids: set[str] | None = None) -> list[Path]:
    """
    暂存修改的字形，提交后清理已废弃的自有文件。
    只修改名称时沿用原始图像内容。
    覆盖外部文件或被外部修改的文件须明确确认。
    筛选保留原序号。
    """
    config = _export_config(record, settings)
    source = Path(record["source"])
    expected_record = _export_file_stamp(record_path(root, source))
    if record["fingerprint"] != fingerprint(source):
        raise ValueError("输入图片已改变，请重新分字后再导出，避免使用过期字框。")
    source_dpi, output_dpi = _resolutions(record, config)
    fmt = normalize_format(config["format"])
    folder = root / source.stem
    folder.mkdir(parents=True, exist_ok=True)
    old_exports = record.get("exports", {})
    for entry in old_exports.values():
        name = entry.get("name") if isinstance(entry, dict) else None
        if not isinstance(name, str) or not name or name in (".", "..") or any(c in name for c in "/\\:"):
            raise ValueError("旧单字文件名记录有误，尚未更改现有文件。")
    owned = {e["name"]: e["file_fingerprint"] for e in old_exports.values() if _owned(folder / e["name"], e)}
    regions = regions_from_record(record)
    implementation = _crop_algorithm(record)
    crop_region = implementation.crop_character if implementation else crop_character
    trim_region = implementation.trim_character_transparency if implementation else trim_character_transparency
    # 保存校对时也更新已导出的待校对字形，避免导出目录遗留旧文件。
    # 导出范围只限制新增项。
    selected = [(i, r) for i, r in enumerate(regions, 1)
                if (only_uids is None or r.uid in only_uids)
                and (include_pending or r.status == "已确认" or r.uid in old_exports)]
    planned = [(i, r, character_filename(record, r, i, fmt)) for i, r in selected]
    canonical_source = source.resolve()
    expected_targets = {}
    for _, _, name in planned:
        path = folder / name
        if path.resolve() == canonical_source:
            raise ValueError("单字导出路径不能覆盖输入图片。")
        expected = expected_targets[name] = _export_file_stamp(path)
        if expected is not None and owned.get(name) != expected and not overwrite:
            raise FileExistsError(f"目标文件已存在或被外部修改，请确认覆盖：{path}")
    def check():
        if cancelled():
            raise CharacterCancelled()
    output, new_exports, staged = [], dict(old_exports), []
    with tempfile.TemporaryDirectory(prefix=".imagelab-export-", dir=folder) as temporary:
        for done, (i, region, name) in enumerate(planned, 1):
            check()
            path = folder / name
            digest = _recipe(record, region, config, name)
            previous = old_exports.get(region.uid, {})
            old_path = folder / previous.get("name", "__missing__")
            unchanged = previous.get("recipe") == digest and _owned(old_path, previous)
            if unchanged and previous["name"] == name:
                new_exports[region.uid] = previous.copy()
            else:
                staged_path = Path(temporary) / name
                if unchanged:
                    # 在提交前复制到暂存区，避免互换名称或重新编号时覆盖其他字形的源文件。
                    shutil.copyfile(old_path, staged_path)
                    if not _owned(old_path, previous):
                        raise FileExistsError(f"原单字文件在保存期间已改变：{old_path}")
                else:
                    if image is None:
                        raise ValueError("图片像素尚未载入，无法生成修改后的单字。")
                    with crop_region(image, region, 0) as crop:
                        trimmed = trim_region(crop, config["margin_percent"])
                    try:
                        size = (max(1, round(trimmed.width * output_dpi[0] / source_dpi[0])),
                                max(1, round(trimmed.height * output_dpi[1] / source_dpi[1])))
                        if size != trimmed.size:
                            resized = trimmed.resize(size, Image.Resampling.LANCZOS)
                            trimmed.close()
                            trimmed = resized
                        export_image(trimmed, staged_path, fmt, config["white_background"], output_dpi)
                    finally:
                        trimmed.close()
                staged.append((path, staged_path, expected_targets[name]))
                new_exports[region.uid] = {"name": name, "recipe": digest,
                                           "file_fingerprint": fingerprint(staged_path)}
            output.append(path)
            if progress:
                progress(int(done * 100 / max(1, len(planned))), f"导出单字 {done}/{len(planned)}")
        check()
        if fingerprint(source) != record["fingerprint"]:
            raise ValueError("导出期间输入图片已改变，尚未覆盖现有单字文件，请重新分析。")
        for name, expected in expected_targets.items():
            if _export_file_stamp(folder / name) != expected:
                raise FileExistsError(f"单字文件在保存期间已改变：{folder / name}")
        selected_ids = {r.uid for _, r in selected}
        valid_ids = {r.uid for r in regions}
        new_exports = {uid: entry for uid, entry in new_exports.items()
                       if uid in valid_ids or only_uids is not None and uid not in only_uids}
        live_names = {e["name"] for e in new_exports.values()}
        for uid, previous in old_exports.items():
            if only_uids is not None and uid not in only_uids:
                continue
            if uid not in valid_ids or uid in selected_ids:
                name = previous["name"]
                if name not in live_names and name in owned:
                    staged.append((folder / name, None, owned.pop(name)))
        updated = {**record, "exports": new_exports, "export_settings": config}
        # 开始提交后不再检查取消，避免记录和图片只更新一半。
        _publish_page_exports(folder, staged, root, updated, expected_record)
        record.update(exports=new_exports, export_settings=config)
    return output


@time_page_stage("单字缩略图")
def write_thumbnails(image: Image.Image, record: dict, root: Path, cancelled=lambda: False,
                     *, reuse=False, changed_uids=()) -> None:
    folder = root / ".imagelab-review" / "thumbs" / source_key(Path(record["source"]))
    folder.mkdir(parents=True, exist_ok=True)
    boxes = {}
    details = {region["uid"]: region for region in record["regions"]}
    implementation = _crop_algorithm(record)
    crop_region = implementation.crop_character if implementation else crop_character
    trim_region = implementation.trim_character_transparency if implementation else trim_character_transparency
    for region in regions_from_record(record):
        if cancelled():
            raise CharacterCancelled()
        box = [region.x, region.y, region.width, region.height]
        path = folder / f"{region.uid}.png"
        if (reuse and record.get("thumbnail_version") == CHARACTER_CROP_VERSION
                and region.uid not in changed_uids and record.get("thumbnail_boxes", {}).get(region.uid) == box
                and path.is_file()):
            boxes[region.uid] = box
            continue
        with crop_region(image, region, 0) as crop:
            trimmed = trim_region(crop, _export_config(record, {})["margin_percent"],
                review_callback=lambda uncertain, uid=region.uid:
                    details[uid].__setitem__("needs_review", details[uid].get("needs_review", False) or uncertain))
        try:
            trimmed.thumbnail((88, 88), Image.Resampling.LANCZOS)
            trimmed.save(path)
            boxes[region.uid] = box
        finally:
            trimmed.close()
    record["thumbnail_boxes"] = boxes
    record["thumbnail_version"] = CHARACTER_CROP_VERSION


def thumbnail_path(root: Path, source: Path, uid: str) -> Path:
    return root / ".imagelab-review" / "thumbs" / source_key(source) / f"{uid}.png"
