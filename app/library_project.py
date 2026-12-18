
"""管理字库项目文件、算法版本和字形输出。"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, replace
from functools import partial
from hashlib import file_digest, sha256
from importlib import import_module
from pathlib import Path
import json
import os
import re
import shutil
from stat import S_ISREG
import tempfile
from uuid import uuid4

from PIL import Image
import warnings

from .character_project import (DEFAULT_SETTINGS, SEGMENTATION_ADJUSTMENTS, SEGMENTATION_POSTPROCESS_VERSION,
                                analyze_page, fingerprint,
                                load_record, record_path, regions_from_record, thumbnail_path)
from .character_order import number_character_regions, ordered_character_records
from .exporting import export_image, read_dpi
from .ocr_models import DEFAULT_MODEL, MODELS, model_info, pipeline_info
from .ocr import is_single_cjk

ROOT = Path(__file__).resolve().parent.parent
ALGORITHM_CATALOG_FILE = ROOT / "templates" / "算法目录.json"
ALGORITHM_RELEASES = {stage: {} for stage in ("cleanup", "characters", "ocr")}
SUFFIXES = {".png", ".tif", ".tiff", ".jpg", ".jpeg", ".bmp", ".webp"}
FORMATS = ("png", "tif", "jpg", "psd")
WORK_DIRECTORIES = {
    "原图": "1-原图",
    "初始化图": "2-初始化图",
    "单字": "3-单字",
    "统一字形": "4-统一字形",
    "导出": "5-导出",
}
# 每个字库批次使用明确的去背景和单字提取算法名称。
# 同一实现暂时可被多个批次算法复用，后续调整时通过新版本标识保持旧项目稳定。
ALGORITHMS = {
    "ocr": {key: (model.name, key) for key, model in MODELS.items()},
    "cleanup": {
        "cleanup-shiefuping-v2": ("抠图算法-谢福平手书", "xiefuping_cleanup"),
        "cleanup-shiefuping-v3": ("抠图算法-谢福平手书（边缘清理）", "xiefuping_edge_cleanup"),
        "cleanup-shiefuping-v4": ("抠图算法-谢福平手书（边缘与散点清理）", "xiefuping_speck_cleanup"),
        "cleanup-taishan-v1": ("抠图算法-泰山金刚经", "taishan_cleanup"),
        "cleanup-shiefuping-v1": ("抠图算法-谢福平手书（旧版）", "baseline_v1.processing"),
        "cleanup-mohe-v1": ("抠图算法-摩诃般若", "mohe_cleanup"),
    },
    "characters": {
        "characters-shiefuping-v1": ("分字算法-谢福平手书", "baseline_v1.segmentation"),
        "characters-taishan-v1": ("分字算法-泰山金刚经", "taishan_segmentation"),
        "characters-mohe-v1": ("分字算法-摩诃般若", "mohe_segmentation"),
    },
}
# 算法调整窗口只保存影响分析和分字的参数。
ALGORITHM_DEFAULT_PARAMS = {
    "cleanup": {
        "cleanup-shiefuping-v1": {"image_type": "rubbing", "mode": "conservative", "keep_faint": True,
                                   "background_radius": 31, "contrast": 1.28, "threshold_bias": 5,
                                   "denoise_radius": 0.65},
        "cleanup-taishan-v1": {"image_type": "rubbing", "mode": "conservative", "keep_faint": True,
                                "background_radius": 31, "contrast": 1.28, "threshold_bias": 5,
                                "denoise_radius": 0.65},
        "cleanup-mohe-v1": {"image_type": "book", "mode": "conservative", "keep_faint": True,
                            "threshold_bias": 0},
    },
    "characters": {
        "characters-shiefuping-v1": {"reading_order": "vertical_rl", "ocr_threshold": .50},
        "characters-taishan-v1": {"reading_order": "vertical_rl", "ocr_threshold": .50},
        "characters-mohe-v1": {"reading_order": "vertical_rl", "ocr_threshold": .50},
    },
}
ALGORITHM_DEFAULT_PARAMS["cleanup"]["cleanup-shiefuping-v2"] = dict(
    ALGORITHM_DEFAULT_PARAMS["cleanup"]["cleanup-shiefuping-v1"])
ALGORITHM_DEFAULT_PARAMS["cleanup"]["cleanup-shiefuping-v3"] = dict(
    ALGORITHM_DEFAULT_PARAMS["cleanup"]["cleanup-shiefuping-v2"])
ALGORITHM_DEFAULT_PARAMS["cleanup"]["cleanup-shiefuping-v4"] = dict(
    ALGORITHM_DEFAULT_PARAMS["cleanup"]["cleanup-shiefuping-v3"])
# 兼容已经创建的字库项目。新建或重新选择算法时统一保存为上面的正式名称。
LEGACY_ALGORITHM_ALIASES = {
    "imagelab-cleanup-v1": "cleanup-shiefuping-v1",
    "imagelab-characters-v1": "characters-shiefuping-v1",
}
# 每组最后一项是当前实现摘要，前面是可以继续使用该实现的旧项目摘要。
COMPATIBLE_BASELINE_DIGESTS = {
    "imagelab-cleanup-v1": (
        "69dcac34ba1150e18cd2ea78b71cf6e93f9bc71fb4e3c813df15d18180a913df",
        "a9d031605ecfe238e008fa20b3113b706d366f58616b608ebf2377141e6d7f59",
    ),
    "cleanup-taishan-v1": (
        "a9d031605ecfe238e008fa20b3113b706d366f58616b608ebf2377141e6d7f59",
        "8955a2fea82adbecc1373b8b1b8f01e264dd4d35fd5a3003a05967980fbc61c7",
        "0e55284e1d0726732bd7f5be67cc415439e72008632fd9d492adada8ef4faf55",
        "0e854cf6727f0a7a43d5be16d82d0f318b893afd80300fbe3f572be6b7dde8ba",
    ),
    "cleanup-shiefuping-v2": (
        "231d30cb4fbb471c2a16cd049e031524c510f1b4ebe9e600e15a2fab2d76a4a8",
        "c971278927c0dc86a2254ad982cb2117da8f59709fe8f40aad9aa6526e50720d",
    ),
    "characters-taishan-v1": (
        "aeb2609a509478b347b1c7b6261e7279737f9e74712d03569484460b538bb65d",
        "0dc592f59aee40e118ce71ff7f24a967cf1dbc99e8eb18eb6e8ddb0b2be98d3a",
        "c43aa9537116293df27d81784b1069f8db3210d50e0a8714867bc6bd4ae2d52b",
        "ce669ae71498d330482154b6cabb917ecce8ef1d9ef773ca2047ac6dca45677a",
    ),
}
# 保持已发布的分字算法绑定可用，包括新增倍率和多边形留白前的版本。
SEGMENTATION_SOURCE_DIGEST = "c1a1355ca788b233b6bcd269023dfe7fb0f6062595712c492949c9fba0fcb8ef"
PREVIOUS_SEGMENTATION_DIGESTS = (
    "1215f0a5da0d7b49538e6b51f86615ab0c2d65ead043239af15b422cd97065cd",
    "dd810aa1c0fa9db31098e86122a6e71d1af6adc899df8e70f7fe501bd9677ff1",
    "aeb2609a509478b347b1c7b6261e7279737f9e74712d03569484460b538bb65d",
    "709872bb39bdef36940bad857146539723215a605049d33515b4cb552a387648",
    "0d8aa73c312c18ed214068e9a46ebd1b7626e319a5d539e1148041aeb618c3a0",
)
# 同一实现只因检出时转换换行符而产生的摘要也可以识别。
SEGMENTATION_LINE_ENDING_DIGESTS = {
    "75d8e52747b52d9cd43da131f3771b6ae68c09c96366012bf33d100c7ab5dd39": SEGMENTATION_SOURCE_DIGEST,
    "51918eeb5dd16a9f0dff296456b2252005f3a84cbf255f9035b7ceb80804cf2d":
        COMPATIBLE_BASELINE_DIGESTS["characters-taishan-v1"][-1],
    "67eb06895898da83bb6116c574a187bdc3307b95f220fda7664406456949b7bf": PREVIOUS_SEGMENTATION_DIGESTS[0],
    "6662760fd9dadcac57592ad1deed20ad7bfd79590e5dd9613004e47d3cee624e":
        COMPATIBLE_BASELINE_DIGESTS["characters-taishan-v1"][-2],
    "28a641358c5d7234a0113f975036ea0d5f566f7877de7eb7940cfb1ae81f740c":
        SEGMENTATION_SOURCE_DIGEST,
    "5d9f4b1cbe84c0315d7c7ff3d14efb0d14dbbaf4c257d8dee5e1436cd2a71f6c":
        SEGMENTATION_SOURCE_DIGEST,
}
# 摩诃般若旧版项目可在重新分字时使用逐列错位修正版。
MOHE_SEGMENTATION_PREVIOUS_DIGESTS = {
    "a9e82a2496c2970fb2e2b95b9fb35a0f37a81d923cc5c2a58e3769c4ad362c31",
    "6de94974086ea7aa499cdea266fa1d81512b945a4cb78fc9e355649991a8b9d8",
    "118c6302749f200c0b1599ab5aa03a4ab45310ea44159c40ec1c536819973e8f",
    "bbb7d66b704e2c4b75fee36ceb4bc847f981e55ea3d746106788958a2bd279a7",
    "6133befba96be581692d90a5e6ac53624abfbf439f0e71a2540a434a33e5424f",
    "71182af14b085b194b2105a4bccdc40b741a5be5fbd966ddc8e267f5c7ffa4a4",
    "9f66aa26b9494d16c321b258b5dfae38cf7884d4e8cc68771bb4f592464e4156",
    "acf2edd7c1f8f49ec54f03a62563fa805b7ffa93fa56c95772e37a5232cd00b4",
    "c894c0d10a97a31e2ced8e7dd84c73371493960e5f98c1f7d4b71176c9009601",
    "e30ab0e0180bb05d2f95df0e4b6b7d905282d38e5d5ca9e0c3f3c051c4c9ff54",
}
MOHE_SEGMENTATION_CURRENT_DIGESTS = {
    "b307e808e1896a13e1e83da79462f9b42d492cd23ff42dca6f487c9db5bf77cb",
    "49ffe2674795c3dddfdce701501217c404e4abe9771d8c21980e8a4bd0e55bc9",
}


def algorithm(stage, identity):
    identity = LEGACY_ALGORITHM_ALIASES.get(identity, identity)
    try:
        _, module = ALGORITHMS[stage][identity]
    except KeyError as exc:
        raise ValueError(f"当前安装缺少算法版本 {identity}，请安装该版本后重试。") from exc
    return import_module(f".{module}", __package__)


def algorithm_info(stage, identity):
    """返回算法的显示名称和实现模块，并兼容旧算法标识。"""
    canonical = LEGACY_ALGORITHM_ALIASES.get(identity, identity)
    try:
        return ALGORITHMS[stage][canonical]
    except KeyError as exc:
        raise ValueError(f"当前安装缺少算法版本 {identity}，请安装该版本后重试。") from exc


def _load_algorithm_catalog():
    if not ALGORITHM_CATALOG_FILE.is_file():
        return
    try:
        values = json.loads(ALGORITHM_CATALOG_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    for stage, entries in values.items() if isinstance(values, dict) else ():
        if stage not in ALGORITHMS or not isinstance(entries, dict):
            continue
        for identity, entry in entries.items():
            if not isinstance(entry, dict) or not isinstance(entry.get("name"), str):
                continue
            module = entry.get("module")
            if not isinstance(module, str):
                continue
            # 内置算法的实现和名称随程序发布，目录文件保留用户保存的参数。
            ALGORITHMS[stage].setdefault(identity, (entry["name"], module))
            ALGORITHM_DEFAULT_PARAMS.setdefault(stage, {})[identity] = dict(entry.get("params", {}))
            if isinstance(entry.get("release"), dict):
                ALGORITHM_RELEASES[stage][identity] = entry["release"]


_load_algorithm_catalog()


def algorithm_parameters(stage, identity):
    """返回算法调整窗口使用的参数副本。"""
    canonical = LEGACY_ALGORITHM_ALIASES.get(identity, identity)
    values = deepcopy(ALGORITHM_DEFAULT_PARAMS.get(stage, {}).get(canonical, {}))
    if stage == "characters":
        return dict.fromkeys(SEGMENTATION_ADJUSTMENTS, 1.0) | values
    if stage == "ocr":
        return {"ocr_threshold": .50, **values, "ocr_model_id": algorithm_info(stage, canonical)[1]}
    return values


def save_algorithm_parameters(stage, identity, params):
    """发布下一参数版本，保留已有版本。"""
    canonical = LEGACY_ALGORITHM_ALIASES.get(identity, identity)
    previous = ALGORITHM_RELEASES[stage].get(canonical, {})
    family = previous.get("family", canonical)
    title = previous.get("title", algorithm_info(stage, canonical)[0])
    if (digest_parameters(algorithm_parameters(stage, canonical)) == digest_parameters(params)
            and all(previous.get(key, value) == value for key, value in _algorithm_version(stage, canonical).items())):
        return canonical
    revision = ALGORITHM_RELEASES[stage].get(latest_algorithm(stage, canonical), {}).get("revision", 1) + 1
    return register_algorithm(stage, f"{title}（修订 {revision}）", canonical, params,
                              family=family, revision=revision, title=title)


def latest_algorithm(stage, identity):
    """查询同系列已发布的最新版本。"""
    canonical = LEGACY_ALGORITHM_ALIASES.get(identity, identity)
    family = ALGORITHM_RELEASES[stage].get(canonical, {}).get("family", canonical)
    versions = [(entry["revision"], key) for key, entry in ALGORITHM_RELEASES[stage].items()
                if entry.get("family") == family]
    return max(versions)[1] if versions else canonical


def _write_algorithm_release(stage, identity, name, module, params, release):
    custom = {current_stage: {} for current_stage in ALGORITHMS}
    for current_stage, entries in ALGORITHMS.items():
        for current_identity, (current_name, current_module) in entries.items():
            custom[current_stage][current_identity] = {
                "name": current_name, "module": current_module,
                "params": ALGORITHM_DEFAULT_PARAMS.get(current_stage, {}).get(current_identity, {}),
            }
            if version := ALGORITHM_RELEASES[current_stage].get(current_identity):
                custom[current_stage][current_identity]["release"] = version
    custom[stage][identity] = {"name": name, "module": module, "params": params, "release": release}
    write_json(ALGORITHM_CATALOG_FILE, custom)
    ALGORITHMS[stage][identity] = (name, module)
    ALGORITHM_DEFAULT_PARAMS.setdefault(stage, {})[identity] = deepcopy(params)
    ALGORITHM_RELEASES[stage][identity] = release


def register_algorithm(stage, name, base_identity, params, *, family=None, revision=1, title=None):
    """注册一个保留原算法的独立参数版本。"""
    name = validate_name(name)
    if any(title == name for entries in ALGORITHMS.values() for title, _ in entries.values()):
        raise ValueError("算法名称已存在，请使用其他名称。")
    canonical = LEGACY_ALGORITHM_ALIASES.get(base_identity, base_identity)
    _, module = algorithm_info(stage, canonical)
    identity = f"{stage}-custom-{uuid4().hex[:12]}"
    release = {**_algorithm_version(stage, canonical), "family": family or identity,
               "revision": revision, "title": title or name}
    _write_algorithm_release(stage, identity, name, module, params, release)
    return identity


def algorithm_users(libraries, stage, identity):
    """查找使用指定算法标识的字库名称。"""
    canonical = LEGACY_ALGORITHM_ALIASES.get(identity, identity)
    users = []
    libraries = Path(libraries)
    if not libraries.is_dir():
        return users
    for manifest in libraries.glob("*/项目数据/项目.json"):
        try:
            data = json.loads(manifest.read_text(encoding="utf-8"))
            bindings = data.get("bindings", {})
            bound = bindings.get(stage, {}).get("algorithm")
            if stage == "ocr" and bound is None:
                bound = bindings.get("characters", {}).get("params", {}).get("ocr_model_id", DEFAULT_MODEL)
            if stage == "cleanup" and any(item.get("algorithm") == canonical
                                          for item in data.get("cleanup_overrides", {}).values()):
                bound = canonical
            used = LEGACY_ALGORITHM_ALIASES.get(bound, bound) == canonical
            if not used and stage in PAGE_BINDING_FIELDS:
                folder = manifest.parent.parent
                used = any(_record_uses_algorithm(path, stage, canonical)
                           for name in (WORK_DIRECTORIES["单字"], "单字")
                           for path in (folder / name / ".imagelab-review").glob("*.json"))
            if used:
                users.append(str(data.get("name", manifest.parent.parent.name)))
        except (OSError, ValueError, AttributeError):
            continue
    return users


def _record_uses_algorithm(path, stage, identity):
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
        saved = record.get(PAGE_BINDING_FIELDS[stage], {}).get("algorithm")
        return LEGACY_ALGORITHM_ALIASES.get(saved, saved) == identity
    except (OSError, ValueError, AttributeError):
        return False


def bound_algorithm(stage, binding, *, actual=None):
    identity = binding["algorithm"]
    module = algorithm(stage, identity)
    expected = binding.get("implementation_sha256")
    if expected:
        if actual is None:
            actual = digest_file(Path(module.__file__))
        if stage == "characters":
            actual = SEGMENTATION_LINE_ENDING_DIGESTS.get(actual, actual)
            expected = SEGMENTATION_LINE_ENDING_DIGESTS.get(expected, expected)
        baseline = COMPATIBLE_BASELINE_DIGESTS.get(identity)
        if stage == "cleanup" and baseline is None:
            _, module_name = algorithm_info(stage, identity)
            family = {"xiefuping_cleanup": "cleanup-shiefuping-v2", "taishan_cleanup": "cleanup-taishan-v1"}
            baseline = COMPATIBLE_BASELINE_DIGESTS.get(family.get(module_name))
        compatible_baseline = baseline and actual == baseline[-1] and expected in baseline[:-1]
        compatible_segmentation = (stage == "characters" and actual == SEGMENTATION_SOURCE_DIGEST
                                   and expected in PREVIOUS_SEGMENTATION_DIGESTS)
        compatible_mohe = (stage == "characters" and actual in MOHE_SEGMENTATION_CURRENT_DIGESTS
                           and expected in MOHE_SEGMENTATION_PREVIOUS_DIGESTS | MOHE_SEGMENTATION_CURRENT_DIGESTS)
        if actual != expected and (binding.get("version_locked") or binding.get("revision") or
                                   not (compatible_baseline or compatible_segmentation or compatible_mohe)):
            raise ValueError(f"算法 {identity} 的实现与项目记录不一致。")
    return module


def _algorithm_version(stage, identity):
    """取得当前安装中的实现、公共处理流程或模型版本。"""
    if stage == "ocr":
        _, model_id = algorithm_info(stage, identity)
        model = model_info(model_id)
        return {"ocr_model": model.name, "ocr_sha256": model.sha256, "ocr_pipeline": pipeline_info(model_id)}
    module = algorithm(stage, identity)
    digest = digest_file(Path(module.__file__))
    version = {"implementation_sha256": SEGMENTATION_LINE_ENDING_DIGESTS.get(digest, digest)
               if stage == "characters" else digest}
    if stage == "characters":
        version["postprocess_version"] = SEGMENTATION_POSTPROCESS_VERSION
        version["shared_implementation_sha256"] = _source_version("baseline_v1/segmentation.py", "polygon_spacing.py")
    elif stage == "cleanup":
        version["shared_implementation_sha256"] = _source_version("processing.py", "baseline_v1/processing.py", "exporting.py")
    return version


def _source_version(*paths):
    """对共享实现统一换行后生成摘要。"""
    digests = {}
    for path in paths:
        source = (ROOT / "app" / path).read_bytes().replace(b"\r\n", b"\n")
        digests[path] = sha256(source).hexdigest()
    return digest_parameters(digests)


def _check_algorithm_version(stage, identity, expected, actual):
    if any(expected.get(key) != value for key, value in actual.items() if key != "ocr_model"):
        name = algorithm_info(stage, identity)[0]
        raise ValueError(f"当前安装缺少「{name}」绑定的运行版本，请使用对应版本或在字库设置中更新。")


def published_binding(stage, identity, template, params):
    canonical = LEGACY_ALGORITHM_ALIASES.get(identity, identity)
    version = _algorithm_version(stage, canonical)
    if release := ALGORITHM_RELEASES[stage].get(canonical):
        version = {key: release[key] for key in (*version, "revision") if key in release}
    if stage == "ocr":
        params = {**params, "ocr_model_id": algorithm_info(stage, canonical)[1]}
    return {"algorithm": canonical, "template": template, "params": deepcopy(params),
            "display_name": algorithm_info(stage, canonical)[0], "version_locked": True, **version}


def running_binding(stage, binding):
    """校验绑定并记录实际运行的版本。"""
    identity = binding["algorithm"]
    version = _algorithm_version(stage, identity)
    if stage != "ocr":
        bound_algorithm(stage, binding, actual=version["implementation_sha256"])
    if binding.get("version_locked") or binding.get("revision"):
        _check_algorithm_version(stage, identity, binding, version)
    return {**deepcopy(binding), **version}


PAGE_BINDING_FIELDS = {"characters": "algorithm_binding", "ocr": "recognition_binding"}
VERSION_FIELDS = ("implementation_sha256", "shared_implementation_sha256", "postprocess_version",
                  "ocr_sha256", "ocr_pipeline")


def binding_changed(stage, previous, current):
    """比较实际影响结果的参数与可确认的版本，兼容缺少版本字段的旧记录。"""
    old_id = previous.get("algorithm")
    new_id = current.get("algorithm")
    if LEGACY_ALGORITHM_ALIASES.get(old_id, old_id) != LEGACY_ALGORITHM_ALIASES.get(new_id, new_id):
        return True
    if stage == "ocr":
        defaults = {"ocr_threshold": .50, "review_characters": ""}
    elif stage == "characters":
        defaults = {**dict.fromkeys(SEGMENTATION_ADJUSTMENTS, 1.0), "reading_order": "vertical_rl"}
    else:
        defaults = {}
    old_params, new_params = previous.get("params", {}), current.get("params", {})
    if any(old_params.get(key, default) != new_params.get(key, default) for key, default in defaults.items()):
        return True
    for key in VERSION_FIELDS:
        old, new = previous.get(key), current.get(key)
        if old is not None and new is not None:
            if key == "implementation_sha256" and stage == "characters":
                old = SEGMENTATION_LINE_ENDING_DIGESTS.get(old, old)
                new = SEGMENTATION_LINE_ENDING_DIGESTS.get(new, new)
            if old != new:
                return True
    return False


def write_json(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(values, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def digest_file(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def digest_parameters(values):
    return sha256(json.dumps(values, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def character_templates(libraries):
    presets = {"标准分字": {"reading_order": "vertical_rl", "margin_percent": 10, "ocr_threshold": .50}}
    for path in (libraries / ".模板" / "单字提取").glob("*.json"):
        try:
            values = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(values, dict):
                presets[path.stem] = values
        except (OSError, ValueError):
            continue
    return presets


def validate_name(name):
    name = name.strip()
    if (not name or len(name) > 100 or name in (".", "..") or name.endswith(".")
            or re.search(r'[<>:"/\\|?*\x00-\x1f]', name)
            or re.fullmatch(r"(?i)(CON|PRN|AUX|NUL|COM[1-9¹²³]|LPT[1-9¹²³])", name.split(".")[0])):
        raise ValueError("请输入有效的字库或模板名称。")
    return name


def validate_spec(spec):
    """检查单字图片规格是否在支持范围内。"""
    width, height = spec["width"], spec["height"]
    if (spec["format"] not in FORMATS or not 1 <= spec["dpi"] <= 4800
            or not 1 <= width <= 30000 or not 1 <= height <= 30000
            or width * height > 50_000_000):
        raise ValueError("字库图片规格超出支持范围。")
    if spec.get("reading_order", "vertical_rl") not in ("vertical_rl", "horizontal_lr"):
        raise ValueError("请选择有效的阅读顺序。")


@dataclass
class ImageScan:
    source: Path
    available: list
    duplicates: list
    failed: list


def scan_images(source, recursive, report, existing=None, exclude=None, *, check_cancelled=None):
    """按内容散列检查候选、库内原图及本批次的重复项。"""
    source = Path(source).resolve(strict=True)
    if not source.is_dir():
        raise ValueError("请选择原图目录。")
    tree = exclude.resolve() if exclude else None
    paths = []
    for path in (source.rglob("*") if recursive else source.iterdir()):
        if check_cancelled is not None:
            check_cancelled()
        if (path.suffix.lower() in SUFFIXES and path.is_file() and not path.is_symlink()
                and (tree is None or not path.resolve().is_relative_to(tree))):
            paths.append(path)
    paths.sort(key=lambda path: path.relative_to(source).as_posix().casefold())
    found = dict(existing or {})
    scan = ImageScan(source, [], [], [])
    for index, path in enumerate(paths, 1):
        report(round(100 * index / len(paths)), f"检查 {index}/{len(paths)} · {path.name}")
        try:
            digest = digest_file(path)
            if digest in found:
                scan.duplicates.append((path, found[digest]))
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", Image.DecompressionBombWarning)
                with Image.open(path):
                    pass
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            scan.failed.append((path, str(exc)))
            continue
        found[digest] = path
        scan.available.append((path, digest))
    return scan


def copy_originals(directory, files, source, used, report):
    records = []
    for index, (path, digest) in enumerate(files, 1):
        report(round(98 * (index - 1) / len(files)), f"导入 {index}/{len(files)} · {path.name}")
        relative = path.relative_to(source)
        stem = ".".join((*relative.parts[:-1], path.stem))
        candidate, number = stem, 2
        while candidate.casefold() in used:
            candidate = f"{stem}~{number}"
            number += 1
        used.add(candidate.casefold())
        target = directory / (candidate + path.suffix)
        shutil.copy2(path, target)
        if digest_file(target) != digest:
            raise ValueError(f"扫描后图片已改变，请重新扫描：{path.name}")
        records.append({"name": target.name, "source": str(path), "relative": relative.as_posix(),
                        "sha256": digest, "dpi": list(read_dpi(target)), "fingerprint": fingerprint(target)})
    return records


@dataclass(frozen=True)
class Glyph:
    uid: str
    label: str
    page: str
    path: Path
    status: str
    margin: int = 10
    file_fingerprint: dict | None = None
    sequence: int = 0
    original_label: str | None = None
    grid_code: str = ""


class LibraryProject:
    def __init__(self, directory):
        self.directory = Path(directory).resolve()
        self.data = json.loads((self.directory / "项目数据" / "项目.json").read_text(encoding="utf-8"))
        if self.data.get("version") != 1:
            raise ValueError("字库项目版本不受支持。")
        bindings = self.data["bindings"]
        if "ocr" not in bindings:
            legacy = bindings["characters"]["params"]
            model_id = legacy.get("ocr_model_id", DEFAULT_MODEL)
            bindings["ocr"] = published_binding("ocr", model_id, "建库识别参数",
                                                {"ocr_threshold": legacy.get("ocr_threshold", .50)})
        self._pages_by_stem = {Path(item["name"]).stem: item for item in self.data["images"]}
        self._upgrade_work_directories()

    def _upgrade_work_directories(self):
        changes = [(self.directory / old, self.directory / new) for old, new in WORK_DIRECTORIES.items()]
        changes = [(old, new) for old, new in changes if old.exists() or old.is_symlink()]
        if not changes:
            return
        for old, new in changes:
            if not old.is_dir() or old.resolve() != old or new.exists() or new.is_symlink():
                raise ValueError(f"无法迁移工作目录，请检查「{old.name}」和「{new.name}」。")

        undo = []

        def move(old, new):
            if old == new or not old.exists():
                return
            if new.exists() or new.is_symlink():
                raise FileExistsError(f"迁移目标已存在：{new}")
            old.rename(new)
            undo.append(partial(new.rename, old))

        def update(path, record, **changes):
            write_json(path, {**record, **changes})
            undo.append(partial(write_json, path, record))

        old_initialized = self.directory / "初始化图"
        old_characters = self.directory / "单字"
        characters = old_characters if old_characters.is_dir() else self.characters
        review_dir = characters / ".imagelab-review"
        try:
            # 校对记录和缩略图使用初始化图的绝对路径作为索引，改名时需一起更新。
            if review_dir.exists() and review_dir.resolve() != review_dir:
                raise ValueError(f"无法迁移链接指向的校对目录：{review_dir}")
            for path in list(review_dir.glob("*.json")):
                record = json.loads(path.read_text(encoding="utf-8"))
                source = Path(record["source"])
                if not source.is_relative_to(old_initialized):
                    continue
                target = self.initialized / source.relative_to(old_initialized)
                old_thumbs = thumbnail_path(characters, source, "占位").parent
                new_thumbs = thumbnail_path(characters, target, "占位").parent
                if path.resolve() != path or (old_thumbs.exists() and old_thumbs.resolve() != old_thumbs):
                    raise ValueError(f"无法迁移链接指向的校对记录或缩略图：{path}")
                move(old_thumbs, new_thumbs)
                new_record = record_path(characters, target)
                move(path, new_record)
                update(new_record, record, source=str(target))

            recent_export = self.metadata / "最近导出.json"
            if recent_export.is_file():
                record = json.loads(recent_export.read_text(encoding="utf-8"))
                old_exported = self.directory / "导出"
                folder = Path(record["folder"])
                if folder.is_relative_to(old_exported):
                    update(recent_export, record, folder=str(self.exported / folder.relative_to(old_exported)))
            for old, new in changes:
                move(old, new)
        except (OSError, ValueError, KeyError):
            for restore in reversed(undo):
                restore()
            raise

    @property
    def name(self):
        return self.data["name"]

    @property
    def original(self):
        return self.directory / WORK_DIRECTORIES["原图"]

    @property
    def initialized(self):
        return self.directory / WORK_DIRECTORIES["初始化图"]

    @property
    def characters(self):
        return self.directory / WORK_DIRECTORIES["单字"]

    @property
    def coordinated(self):
        return self.directory / WORK_DIRECTORIES["统一字形"]

    @property
    def exported(self):
        return self.directory / WORK_DIRECTORIES["导出"]

    @property
    def metadata(self):
        return self.directory / "项目数据"

    @property
    def spec(self):
        return self.data["spec"]

    @property
    def originals(self):
        return [self.original / item["name"] for item in self.data["images"]]

    def save(self):
        write_json(self.metadata / "项目.json", self.data)

    def set_reference_text(self, path):
        """保存本字库启用的参考经文文件。"""
        data = {**self.data}
        if path:
            data["reference_text"] = str(Path(path).resolve())
        else:
            data.pop("reference_text", None)
        write_json(self.metadata / "项目.json", data)
        self.data = data

    @classmethod
    def create(cls, libraries, name, source, recursive, spec, bindings, report, scan=None, *, begin_commit=None):
        name = validate_name(name)
        source = source.resolve(strict=True)
        if not source.is_dir():
            raise ValueError("请选择原图目录。")
        libraries = libraries.resolve()
        destination = libraries / name
        if destination.exists():
            raise FileExistsError(f"字库已存在：{name}")
        if source.is_relative_to(destination):
            raise ValueError("请选择项目之外的原图目录。")
        validate_spec(spec)
        bindings = {stage: published_binding(stage, binding["algorithm"], binding["template"], binding["params"])
                    for stage, binding in bindings.items()}
        scan = scan or scan_images(source, recursive, report, exclude=libraries)
        if not scan.available:
            raise ValueError("没有可导入的原图，请检查扫描结果。")
        libraries.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".导入-", dir=libraries) as temporary:
            work = Path(temporary) / "项目"
            for folder in (*WORK_DIRECTORIES.values(), "项目数据"):
                (work / folder).mkdir(parents=True)
            records = copy_originals(work / WORK_DIRECTORIES["原图"], scan.available, scan.source, set(), report)
            report(99, "正在保存字库项目")
            write_json(work / "项目数据" / "项目.json",
                       {"version": 1, "name": name, "spec": spec, "bindings": bindings, "images": records})
            if begin_commit is not None:
                begin_commit()
            work.rename(destination)
        return cls(destination)

    def scan_images(self, source, recursive, report, *, check_cancelled=None):
        source = Path(source).resolve(strict=True)
        if source.is_relative_to(self.directory):
            raise ValueError("请选择字库项目之外的原图目录。")
        existing = self.original_digests(check_cancelled=check_cancelled)
        return scan_images(source, recursive, report, existing, self.directory.parent,
                           check_cancelled=check_cancelled)

    def original_digests(self, *, check_cancelled=None):
        existing = {}
        for item in self.data["images"]:
            if check_cancelled is not None:
                check_cancelled()
            path = self.original / item["name"]
            if path.is_file():
                digest = item.get("sha256")
                if not digest or item.get("fingerprint") != fingerprint(path):
                    digest = digest_file(path)
                existing[digest] = path
        return existing

    def add_images(self, source, recursive, report, scan=None, *, check_cancelled=None, begin_commit=None):
        scan = scan or self.scan_images(source, recursive, report)
        used = {path.stem.casefold() for path in self.original.iterdir()}
        existing = self.original_digests(check_cancelled=check_cancelled)
        files = [(path, digest) for path, digest in scan.available if digest not in existing]
        if not files:
            return 0
        with tempfile.TemporaryDirectory(prefix=".添加-", dir=self.directory) as temporary:
            staged = Path(temporary)
            added = copy_originals(staged, files, scan.source, used, report)
            if begin_commit is not None:
                begin_commit()
            published = []
            try:
                for item in added:
                    path = self.original / item["name"]
                    os.link(staged / item["name"], path)
                    published.append(path)
                    item["fingerprint"] = fingerprint(path)
                data = {**self.data, "images": [*self.data["images"], *added]}
                write_json(self.metadata / "项目.json", data)
            except OSError:
                for path in published:
                    path.unlink()
                raise
            self.data = data
        self._pages_by_stem.update((Path(item["name"]).stem, item) for item in added)
        return len(added)

    def cleanup_binding(self, original=None):
        default = self.data["bindings"]["cleanup"]
        return self.data.get("cleanup_overrides", {}).get(original.name, default) if original else default

    def set_cleanup_binding(self, original, identity):
        overrides = dict(self.data.get("cleanup_overrides", {}))
        if identity is None:
            overrides.pop(original.name, None)
        elif overrides.get(original.name, {}).get("algorithm") != identity:
            overrides[original.name] = published_binding("cleanup", identity, "单张抠图参数",
                                                         algorithm_parameters("cleanup", identity))
        data = {**self.data, "cleanup_overrides": overrides}
        write_json(self.metadata / "项目.json", data)
        self.data = data

    def cleanup_parameters(self, original=None):
        params = dict(self.cleanup_binding(original)["params"])
        return {"image_type": "other", "mode": "balanced", "keep_faint": True,
                **params, "output_format": "tif", "use_output_dpi": False,
                "white_background": False}

    def change_algorithm(self, stage, identity):
        old = self.data["bindings"][stage]
        if old["algorithm"] == identity:
            return
        self.data["bindings"][stage] = published_binding(stage, identity, old["template"], old["params"])
        try:
            self.save()
        except OSError:
            self.data["bindings"][stage] = old
            raise

    def update_settings(self, name, spec, bindings):
        """保存项目设置，保留校对记录使用的项目目录和图片路径。"""
        name = validate_name(name)
        validate_spec(spec)
        updated_bindings = dict(self.data["bindings"])
        for stage, selection in bindings.items():
            old = updated_bindings[stage]
            identity, template, params = selection["algorithm"], selection["template"], selection["params"]
            if identity == old["algorithm"] and not selection.get("refresh_version"):
                updated_bindings[stage] = {**old, "template": template, "params": deepcopy(params)}
            else:
                updated_bindings[stage] = published_binding(stage, identity, template, params)
        previous = deepcopy(self.data.get("previous_bindings", {}))
        for stage in PAGE_BINDING_FIELDS:
            old = self.data["bindings"][stage]
            if binding_changed(stage, old, updated_bindings[stage]):
                previous.setdefault(stage, []).append(old)
        settings = {**self.data, "name": name, "spec": {**self.spec, **spec}, "bindings": updated_bindings,
                    "previous_bindings": previous}
        write_json(self.metadata / "项目.json", settings)
        self.data = settings

    def page_binding(self, stage, record=None):
        """使用已保存的单页覆盖，否则使用字库当前默认配置。"""
        saved = (record or {}).get(PAGE_BINDING_FIELDS[stage]) or {}
        default = self.data["bindings"][stage]
        if saved.get("scope") == "page":
            selected = saved
        elif (saved.get("algorithm") and "scope" not in saved
                and LEGACY_ALGORITHM_ALIASES.get(saved["algorithm"], saved["algorithm"])
                != LEGACY_ALGORITHM_ALIASES.get(default.get("algorithm"), default.get("algorithm"))
                and all(binding_changed(stage, saved, previous)
                        for previous in self.data.get("previous_bindings", {}).get(stage, []))):
            selected = {**saved, "scope": "page"}
        else:
            selected = default
        if stage == "characters" and "reading_order" in self.spec:
            return {**selected, "params": {**selected["params"], "reading_order": self.reading_order}}
        return selected

    def extraction_updates(self, record):
        """返回需要重新处理的阶段，保留原有审核和导出结果。"""
        if not record or not record.get("analyzed", True):
            return []
        return [stage for stage, field in PAGE_BINDING_FIELDS.items()
                if (saved := record.get(field)) and binding_changed(stage, saved, self.page_binding(stage, record))]

    def character_parameters(self):
        binding = self.data["bindings"]["characters"]
        return {**DEFAULT_SETTINGS, **binding["params"], **self.data["bindings"]["ocr"]["params"],
                "reading_order": self.reading_order,
                "format": self.spec["format"], "dpi": self.spec["dpi"],
                "use_output_dpi": True, "fallback_dpi": self.spec["dpi"],
                "allow_missing_dpi": True, "white_background": self.spec.get("white", False)}

    @property
    def reading_order(self):
        """优先使用字库规格，兼容旧字库中保存在分字参数里的阅读顺序。"""
        legacy = self.data["bindings"]["characters"]["params"].get("reading_order", "vertical_rl")
        return self.spec.get("reading_order", legacy)

    def result_path(self, original):
        return self.initialized / f"{original.stem}.png"

    def existing_result_path(self, original):
        result = self.result_path(original)
        if result.is_file():
            return result
        legacy = self.initialized / original.name
        return legacy if legacy.is_file() else result

    def review_initialized(self, original):
        if original not in self.originals:
            raise ValueError("所选图片不属于当前字库。")
        result = self.existing_result_path(original)
        if not result.is_file():
            raise ValueError("请先保存初始化结果，再确认审核。")
        record = self.cleanup_record(original)
        # 审核保留处理来源和算法信息，旧结果仍可显示对应提示。
        write_json(self.metadata / "初始化记录" / f"{original.name}.json",
                   {**record, "source": record.get("source", fingerprint(original)),
                    "result": fingerprint(result), "reviewed": True})

    def remove_original(self, original):
        if original not in self.originals:
            raise ValueError("所选图片不属于当前字库。")
        pages = self._review_source_paths(self.working_result(original))
        paths = [original, *pages,
                 self.metadata / "初始化记录" / f"{original.name}.json",
                 self.characters / original.stem]
        for page in pages:
            review = record_path(self.characters, page)
            paths.extend((review, thumbnail_path(self.characters, page, "占位").parent))
            if review.is_file():
                previous = json.loads(review.read_text(encoding="utf-8"))
                for region in previous.get("regions", []):
                    uid = region.get("uid", "")
                    if re.fullmatch(r"[0-9a-f-]+", uid):
                        paths.extend((self.metadata / "统一记录" / f"{uid}.json",
                                      self.coordinated / f"{uid}.png"))
        data = {**self.data, "images": [item for item in self.data["images"] if item["name"] != original.name],
                "cleanup_overrides": {name: value for name, value in self.data.get("cleanup_overrides", {}).items()
                                      if name != original.name}}
        recovery = self.metadata / "已删除图片" / uuid4().hex
        moved = []
        try:
            for path in dict.fromkeys(paths):
                if path.exists() and path.resolve() == path:
                    target = recovery / path.relative_to(self.directory)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    path.rename(target)
                    moved.append((path, target))
            write_json(recovery / "原项目记录.json", self.data)
            write_json(self.metadata / "项目.json", data)
        except OSError:
            for path, target in reversed(moved):
                target.rename(path)
            raise
        self.data = data
        self._pages_by_stem.pop(original.stem, None)
        return recovery

    def cleanup_record(self, original):
        path = self.metadata / "初始化记录" / f"{original.name}.json"
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
        return {}

    def cleanup_state(self, original):
        saved = self.cleanup_record(original)
        result = self.existing_result_path(original)
        if not result.is_file():
            return "待处理"
        if not saved or saved.get("result") != fingerprint(result):
            return "待审核"
        state = "已审核" if saved.get("reviewed") else "待审核"
        active = self.cleanup_provenance(self.cleanup_parameters(original), original)
        if (saved.get("source") != fingerprint(original)
                or saved.get("algorithm") and (binding_changed("cleanup", saved, active)
                                                 or saved.get("params_hash") != active["params_hash"])):
            state += " · 旧结果"
        return state

    def working_result(self, original):
        result = self.existing_result_path(original)
        if result.suffix.lower() == ".png" or not result.is_file():
            return result
        metadata = self.cleanup_record(original)
        master = self.initialized / ".透明母版" / f"{original.stem}.tif"
        if (master.is_file() and metadata.get("result") == fingerprint(result)
                and metadata.get("master") == fingerprint(master)):
            return master
        return result

    def initialized_page(self, page):
        original = self._pages_by_stem.get(page.stem)
        return self.existing_result_path(self.original / original["name"]) if original else page

    def cleanup_inputs(self):
        return [page for path in self.originals if (page := self.working_result(path)).is_file()]

    def extraction_counts(self, pages):
        """统计已有有效分字记录的页数和单字数。"""
        pages_with_records = character_count = 0
        for page in pages:
            try:
                record = load_record(self.characters, page)
            except (OSError, ValueError):
                continue
            regions = record.get("regions") if record else None
            if isinstance(regions, list):
                pages_with_records += 1
                character_count += len(regions)
        return pages_with_records, character_count

    def save_initialized(self, original, image, dpi, provenance, manual, overwrite=True, reviewed=False):
        destination = self.result_path(original)
        existing = self.existing_result_path(original)
        if not overwrite and existing.exists():
            raise FileExistsError(existing)
        with tempfile.TemporaryDirectory(prefix=".保存-", dir=self.initialized) as temp:
            stage = Path(temp)
            staged = stage / destination.name
            with image.convert("RGBA") as pixels, pixels.getchannel("A") as alpha:
                # 统一全透明像素的隐藏颜色，保留半透明边缘并提高无损压缩率。
                with alpha.point([255] + [0] * 255) as transparent:
                    pixels.paste((0, 0, 0, 0), mask=transparent)
                export_image(pixels, staged, "png", False, dpi)
            backup = stage / "备份"
            if overwrite and destination.exists():
                os.link(destination, backup)
            if overwrite:
                staged.replace(destination)
            else:
                os.link(staged, destination)
            try:
                record = {**provenance, "manual": manual, "reviewed": reviewed, "source": fingerprint(original),
                          "result": fingerprint(destination), "dpi": list(dpi)}
                write_json(self.metadata / "初始化记录" / f"{original.name}.json", record)
            except OSError:
                if backup.exists():
                    backup.replace(destination)
                else:
                    destination.unlink(missing_ok=True)
                raise
        return destination

    def cleanup_provenance(self, params, original=None, *, executed=False):
        binding = self.cleanup_binding(original)
        if executed:
            binding = running_binding("cleanup", binding)
        return {**{key: value for key, value in binding.items() if key != "params"},
                "parameters": deepcopy(params), "params_hash": digest_parameters(params)}

    def glyphs(self, issues=None):
        corrections = self.glyph_label_corrections()
        directory = self.characters
        has_history = issues is not None and (directory / ".imagelab-review").is_dir()
        for page in self.cleanup_inputs():
            try:
                record = load_record(directory, page)
                if record is not None:
                    regions, exports = record.get("regions"), record.get("exports")
                    binding = record.get("algorithm_binding", {})
                    params = binding.get("params", {}) if isinstance(binding, dict) else None
                    if not isinstance(regions, list) or not isinstance(exports, dict) or not isinstance(params, dict):
                        raise ValueError("校对记录结构有误。")
            except (OSError, ValueError) as exc:
                if issues is not None:
                    issues.append(f"{page.name} · 校对记录无法读取：{exc}")
                continue
            if not record:
                if has_history and self.review_has_history(page):
                    issues.append(f"{page.name} · 初始化图已更新，请重新分字")
                continue
            page_name = self.initialized_page(page).name
            folder = directory / page.stem
            margin = params.get("margin_percent", 10)
            if regions and all(all(key in region for key in ("x", "y", "width", "height")) for region in regions):
                numbered = number_character_regions(
                    regions, record.get("reading_order", "vertical_rl"),
                    box=lambda item: (item["x"], item["y"], item["width"], item["height"]))
                grid_codes = {region["uid"]: code for region, code in numbered}
            else:
                grid_codes = {}
            for sequence, region in enumerate(regions, 1):
                if not isinstance(region, dict) or not all(isinstance(region.get(key), str)
                                                            for key in ("uid", "label", "status")):
                    if issues is not None:
                        issues.append(f"{page_name} · 第 {sequence} 字的校对记录有误")
                    continue
                uid, label = region["uid"], region["label"]
                entry = exports.get(uid, {})
                if not isinstance(entry, dict) or not isinstance(entry.get("name", ""), str):
                    if issues is not None:
                        issues.append(f"{page_name} · 第 {sequence} 字的导出记录有误")
                    continue
                name = entry.get("name", "")
                if not name:
                    continue
                path = folder / name
                expected = entry.get("file_fingerprint")
                try:
                    source = path.stat() if Path(name).name == name else None
                except (OSError, ValueError):
                    source = None
                if (source and S_ISREG(source.st_mode)
                        and {"size": source.st_size, "mtime_ns": source.st_mtime_ns} == expected):
                    correction = corrections.get(uid, {})
                    corrected = correction.get("label") if (correction.get("source") == expected
                        and correction.get("original") == label) else None
                    yield Glyph(uid, corrected or label, page_name,
                                path, region["status"], margin, expected, sequence,
                                label if corrected and corrected != label else None,
                                grid_codes.get(uid, ""))
                elif issues is not None:
                    issues.append(f"{name} · 单字图片缺失或已修改，请更新单字导出")

    def glyph_label_corrections(self):
        """读取按字形编号保存的文字校正记录。"""
        path = self.metadata / "文字校对.json"
        if not path.exists():
            return {}
        data = json.loads(path.read_text(encoding="utf-8"))
        labels = data.get("labels") if isinstance(data, dict) else None
        if not isinstance(labels, dict) or any(not isinstance(item, dict) for item in labels.values()):
            raise ValueError("文字校对记录格式有误。")
        return labels

    def save_glyph_label(self, glyph, label):
        """单独保存文字校正，保留原始名称和原始字形来源。"""
        original = glyph.original_label if glyph.original_label is not None else glyph.label
        label = label.strip()
        if label != original and not is_single_cjk(label):
            raise ValueError("请输入一个汉字。")
        stamp = fingerprint(glyph.path)
        if glyph.file_fingerprint and stamp != glyph.file_fingerprint:
            raise ValueError("单字图片已改变，请重新打开字形统一页面。")
        labels = self.glyph_label_corrections()
        labels[glyph.uid] = {"original": original, "label": label, "source": stamp, "revision": uuid4().hex}
        write_json(self.metadata / "文字校对.json", {"version": 1, "labels": labels})
        return replace(glyph, label=label, original_label=original if label != original else None)

    @staticmethod
    def duplicate_decision_current(decision, corrections, members=()):
        """文字校正后让涉及该字的查重决定重新进入审核。"""
        if not members:
            members = (decision.get("keep_uid"), *decision.get("excluded_uids", ()))
        reviewed = decision.get("label_revisions", {})
        return all(corrections.get(uid, {}).get("revision") == reviewed.get(uid) for uid in members)

    def duplicate_decisions(self):
        """读取查重决定；损坏的记录不能当成空白记录覆盖。"""
        path = self.metadata / "重复字形检查.json"
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}
        except (OSError, ValueError) as exc:
            raise ValueError("重复字形检查记录无法读取，请恢复记录后再继续。") from exc
        groups = data.get("groups") if isinstance(data, dict) else None
        if not isinstance(groups, dict) or any(not isinstance(item, dict) for item in groups.values()):
            raise ValueError("重复字形检查记录格式有误，请恢复记录后再继续。")
        for item in groups.values():
            excluded = item.get("excluded_uids", [])
            if (not isinstance(excluded, list) or any(not isinstance(uid, str) for uid in excluded)
                    or not isinstance(item.get("label_revisions", {}), dict)
                    or "near_sources" in item and (not isinstance(item["near_sources"], dict)
                        or any(not isinstance(source, dict) or not isinstance(source.get("path"), str)
                               or not isinstance(source.get("stamp"), dict)
                               for source in item["near_sources"].values()))):
                raise ValueError("重复字形检查记录格式有误，请恢复记录后再继续。")
        return groups

    def duplicate_excluded_uids(self):
        """返回重复字形检查中已经确认剔除的字形编号。"""
        groups = self.duplicate_decisions()
        if not groups:
            return set()
        corrections = self.glyph_label_corrections()
        exact_excluded, near_excluded, near_reviewed = set(), set(), set()
        directory = self.characters
        # 同一组有新确认时，以最新的整组选择为准，仍保留原有精确查重记录。
        for decision in reversed(list(groups.values())):
            status = decision.get("status")
            if status not in ("confirmed", "keep_all"):
                continue
            sources = decision.get("near_sources")
            if not self.duplicate_decision_current(decision, corrections, sources or ()):
                continue
            excluded = decision.get("excluded_uids", ()) if status == "confirmed" else ()
            if sources is None:
                exact_excluded.update(excluded)
                continue
            if not sources or near_reviewed.intersection(sources):
                continue
            try:
                current = all((path := (directory / source["path"]).resolve()).is_relative_to(directory)
                              and fingerprint(path) == source["stamp"] for source in sources.values())
            except (OSError, ValueError, TypeError, KeyError):
                current = False
            if current:
                near_reviewed.update(sources)
                near_excluded.update(excluded)
        return (exact_excluded - near_reviewed) | near_excluded

    def analyze(self, source, order, report, cancelled, binding=None, recognition=None):
        binding = running_binding("characters", binding or self.data["bindings"]["characters"])
        implementation = algorithm("characters", binding["algorithm"])
        keep_low_candidates = recognition is not None
        recognition = running_binding("ocr", recognition or self.data["bindings"]["ocr"])
        ocr_params = recognition["params"]
        image, record = analyze_page(source, order, report, cancelled, implementation,
                                     ocr_params.get("ocr_threshold", .50),
                                     segmentation_params=binding["params"],
                                     ocr_model_id=ocr_params.get("ocr_model_id", DEFAULT_MODEL),
                                     keep_low_candidates=keep_low_candidates,
                                     **({"review_characters": ocr_params["review_characters"]}
                                        if ocr_params.get("review_characters") else {}))
        record["algorithm_binding"] = {"scope": "library", **binding}
        record["recognition_binding"] = {"scope": "library", **recognition}
        record["regions"] = ordered_character_records(record)
        return image, record

    def extract_page(self, source, order, report, cancelled, binding=None):
        """执行当前分字算法，保存阶段由调用方提交单字图片与记录。"""
        binding = running_binding("characters", binding or self.data["bindings"]["characters"])
        implementation = algorithm("characters", binding["algorithm"])
        image, record = analyze_page(source, order, report, cancelled, implementation,
                                     segmentation_params=binding["params"], recognize=False)
        record["algorithm_binding"] = {"scope": "library", **binding}
        record["regions"] = ordered_character_records(record)
        return image, record

    def _review_source_paths(self, source):
        original = self._pages_by_stem.get(source.stem)
        if not original:
            return (source,)
        legacy = self.initialized / original["name"]
        master = self.initialized / ".透明母版" / f"{source.stem}.tif"
        return tuple(dict.fromkeys((source, legacy.with_suffix(".png"), legacy, master)))

    def review_has_history(self, source):
        return any(record_path(self.characters, path).is_file() for path in self._review_source_paths(source))

    def old_review_record(self, source):
        for page in self._review_source_paths(source):
            path = record_path(self.characters, page)
            if path.is_file():
                return json.loads(path.read_text(encoding="utf-8"))
        return None

    def coordinate_record(self, glyph):
        path = self.metadata / "统一记录" / f"{glyph.uid}.json"
        if path.is_file():
            record = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(record, dict) or "source" not in record:
                raise ValueError("统一字形记录格式有误。")
            if record["source"] == fingerprint(glyph.path):
                return record
        return {}

    def coordinated_path(self, glyph, record=None):
        if record is None:
            record = self.coordinate_record(glyph)
        target = self.coordinated / f"{glyph.uid}.png"
        if record and target.is_file() and record.get("output") == fingerprint(target):
            return target
        return None

    def save_coordinated(self, glyph, pixels, transform, grid):
        """暂存图片并保留上一版，直到统一记录写入成功。"""
        source = fingerprint(glyph.path)
        if glyph.file_fingerprint and source != glyph.file_fingerprint:
            raise ValueError(f"单字图片已改变：{glyph.path.name}")
        target = self.coordinated / f"{glyph.uid}.png"
        record_path = self.metadata / "统一记录" / f"{glyph.uid}.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".统一保存-", dir=target.parent) as folder:
            staged = Path(folder) / target.name
            export_image(pixels, staged, "png", dpi=(self.spec["dpi"],) * 2)
            record = {"source": source, "output": fingerprint(staged), "transform": transform, "grid": list(grid)}
            if "quad" in transform or transform.get("layout") == 2:
                record["canvas"] = list(pixels.size)
            pending_record = Path(folder) / "统一记录.json"
            write_json(pending_record, record)
            record_path.parent.mkdir(parents=True, exist_ok=True)
            if fingerprint(glyph.path) != source:
                raise ValueError(f"单字图片在保存期间已改变：{glyph.path.name}")
            backup = target.with_name(f".{target.stem}-{uuid4().hex}.备份.tmp")
            backed_up = target.is_file()
            if backed_up:
                try:
                    os.link(target, backup)
                except OSError:
                    shutil.copy2(target, backup)
            try:
                staged.replace(target)
            except OSError:
                backup.unlink(missing_ok=True)
                raise
            try:
                pending_record.replace(record_path)
            except OSError:
                try:
                    if backed_up:
                        backup.replace(target)
                    else:
                        target.unlink()
                except OSError as rollback_error:
                    recovery = f"旧图片备份位于 {backup}" if backed_up else f"请核对 {target}"
                    raise OSError(f"统一字形保存失败，恢复未完成。{recovery}") from rollback_error
                raise
            backup.unlink(missing_ok=True)
