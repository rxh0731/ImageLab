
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
import tempfile
from uuid import uuid4

from PIL import Image
import warnings

from .character_project import (DEFAULT_SETTINGS, SEGMENTATION_ADJUSTMENTS, analyze_page, fingerprint,
                                load_record, record_path, thumbnail_path)
from .character_order import ordered_character_records
from .exporting import export_image, read_dpi
from .ocr_models import DEFAULT_MODEL, MODELS, model_info
from .ocr import is_single_cjk

ROOT = Path(__file__).resolve().parent.parent
ALGORITHM_CATALOG_FILE = ROOT / "templates" / "算法目录.json"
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
    """保存算法的全局默认参数，不修改已有字库项目的参数快照。"""
    canonical = LEGACY_ALGORITHM_ALIASES.get(identity, identity)
    ALGORITHM_DEFAULT_PARAMS.setdefault(stage, {})[canonical] = deepcopy(params)
    custom = {current_stage: {} for current_stage in ALGORITHMS}
    for current_stage, entries in ALGORITHMS.items():
        for current_identity, (name, module) in entries.items():
            custom[current_stage][current_identity] = {
                "name": name, "module": module,
                "params": ALGORITHM_DEFAULT_PARAMS.get(current_stage, {}).get(current_identity, {}),
            }
    write_json(ALGORITHM_CATALOG_FILE, custom)


def register_algorithm(stage, name, base_identity, params):
    """注册一个保留原算法的独立参数版本。"""
    name = validate_name(name)
    if any(title == name for entries in ALGORITHMS.values() for title, _ in entries.values()):
        raise ValueError("算法名称已存在，请使用其他名称。")
    canonical = LEGACY_ALGORITHM_ALIASES.get(base_identity, base_identity)
    _, module = algorithm_info(stage, canonical)
    identity = f"{stage}-custom-{uuid4().hex[:12]}"
    ALGORITHMS[stage][identity] = (name, module)
    ALGORITHM_DEFAULT_PARAMS.setdefault(stage, {})[identity] = deepcopy(params)
    save_algorithm_parameters(stage, identity, params)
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
            if LEGACY_ALGORITHM_ALIASES.get(bound, bound) == canonical:
                users.append(str(data.get("name", manifest.parent.parent.name)))
        except (OSError, ValueError, AttributeError):
            continue
    return users


def bound_algorithm(stage, binding):
    identity = binding["algorithm"]
    module = algorithm(stage, identity)
    expected = binding.get("implementation_sha256")
    if expected:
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
        if actual != expected and not (compatible_baseline or compatible_segmentation or compatible_mohe):
            raise ValueError(f"算法 {identity} 的实现与项目记录不一致。")
    return module


def published_binding(stage, identity, template, params):
    canonical = LEGACY_ALGORITHM_ALIASES.get(identity, identity)
    if stage == "ocr":
        name, model_id = algorithm_info(stage, canonical)
        model = model_info(model_id)
        return {"algorithm": canonical, "template": template, "display_name": name,
                "params": {**params, "ocr_model_id": model_id},
                "ocr_model": model.name, "ocr_sha256": model.sha256}
    module = algorithm(stage, canonical)
    binding = {"algorithm": canonical, "template": template, "params": deepcopy(params),
               "display_name": algorithm_info(stage, canonical)[0],
               "implementation_sha256": digest_file(Path(module.__file__))}
    if stage == "characters":
        model = model_info(params.get("ocr_model_id", DEFAULT_MODEL))
        binding["ocr_model"], binding["ocr_sha256"] = model.name, model.sha256
    return binding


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
        elif self.cleanup_binding(original)["algorithm"] != identity:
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
            if stage == "ocr":
                updated_bindings[stage] = published_binding(stage, identity, template, params)
                continue
            if identity == old["algorithm"]:
                updated_bindings[stage] = {**old, "template": template, "params": deepcopy(params)}
                if stage == "characters":
                    model = model_info(params.get("ocr_model_id", DEFAULT_MODEL))
                    updated_bindings[stage].update(ocr_model=model.name, ocr_sha256=model.sha256)
            else:
                updated_bindings[stage] = published_binding(stage, identity, template, params)
        settings = {**self.data, "name": name, "spec": {**self.spec, **spec}, "bindings": updated_bindings}
        write_json(self.metadata / "项目.json", settings)
        self.data = settings

    def character_parameters(self):
        binding = self.data["bindings"]["characters"]
        return {**DEFAULT_SETTINGS, **binding["params"], **self.data["bindings"]["ocr"]["params"],
                "format": self.spec["format"], "dpi": self.spec["dpi"],
                "use_output_dpi": True, "fallback_dpi": self.spec["dpi"],
                "allow_missing_dpi": True, "white_background": self.spec.get("white", False)}

    def result_path(self, original):
        return self.initialized / f"{original.stem}.png"

    def existing_result_path(self, original):
        result = self.result_path(original)
        if result.is_file():
            return result
        legacy = self.initialized / original.name
        return legacy if legacy.is_file() else result

    def review_initialized(self, original):
        result = self.existing_result_path(original)
        record = self.cleanup_record(original)
        if not record or record.get("result") != fingerprint(result):
            record = {**self.cleanup_provenance(self.cleanup_parameters(original), original),
                      "source": fingerprint(original), "result": fingerprint(result)}
        write_json(self.metadata / "初始化记录" / f"{original.name}.json", {**record, "reviewed": True})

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
        if (saved.get("source") != fingerprint(original) or saved.get("algorithm") != active["algorithm"]
                or saved.get("params_hash") != active["params_hash"]):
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

    def cleanup_provenance(self, params, original=None):
        binding = self.cleanup_binding(original)
        return {"algorithm": binding["algorithm"], "template": binding["template"],
                "implementation_sha256": binding.get("implementation_sha256"),
                "parameters": deepcopy(params), "params_hash": digest_parameters(params)}

    def glyphs(self, issues=None):
        corrections = self.glyph_label_corrections()
        for page in self.cleanup_inputs():
            record = load_record(self.characters, page)
            if not record:
                if issues is not None and self.review_has_history(page):
                    issues.append(f"{self.initialized_page(page).name} · 初始化图已更新，请重新分字")
                continue
            params = record.get("algorithm_binding", {}).get("params", {})
            for sequence, region in enumerate(record["regions"], 1):
                entry = record["exports"].get(region["uid"], {})
                name = entry.get("name", "")
                if not name:
                    continue
                path = self.characters / page.stem / name
                expected = entry.get("file_fingerprint")
                if Path(name).name == name and path.is_file() and fingerprint(path) == expected:
                    uid, label = region["uid"], region["label"]
                    correction = corrections.get(uid, {})
                    corrected = correction.get("label") if (correction.get("source") == expected
                        and correction.get("original") == label) else None
                    yield Glyph(uid, corrected or label, self.initialized_page(page).name,
                                path, region["status"], params.get("margin_percent", 10), expected, sequence,
                                label if corrected and corrected != label else None)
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

    def duplicate_excluded_uids(self):
        """返回重复字形检查中已经确认剔除的字形编号。"""
        path = self.metadata / "重复字形检查.json"
        if not path.is_file():
            return set()
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return set()
        corrections = self.glyph_label_corrections()
        exact_excluded, near_excluded, near_reviewed = set(), set(), set()
        directory = self.characters
        # 同一组有新确认时，以最新的整组选择为准，仍保留原有精确查重记录。
        for decision in reversed(list(data.get("groups", {}).values())):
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
        binding = binding or self.data["bindings"]["characters"]
        implementation = bound_algorithm("characters", binding)
        keep_low_candidates = recognition is not None
        recognition = recognition or self.data["bindings"]["ocr"]
        ocr_params = recognition["params"]
        image, record = analyze_page(source, order, report, cancelled, implementation,
                                     ocr_params.get("ocr_threshold", .50),
                                     segmentation_params=binding["params"],
                                     ocr_model_id=ocr_params.get("ocr_model_id", DEFAULT_MODEL),
                                     keep_low_candidates=keep_low_candidates)
        record["algorithm_binding"] = deepcopy(binding)
        record["recognition_binding"] = deepcopy(recognition)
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
        source = fingerprint(glyph.path)
        if glyph.file_fingerprint and source != glyph.file_fingerprint:
            raise ValueError(f"单字图片已改变：{glyph.path.name}")
        target = self.coordinated / f"{glyph.uid}.png"
        export_image(pixels, target, "png", dpi=(self.spec["dpi"],) * 2)
        record = {"source": source, "output": fingerprint(target), "transform": transform, "grid": list(grid)}
        if "quad" in transform or transform.get("layout") == 2:
            record["canvas"] = list(pixels.size)
        write_json(self.metadata / "统一记录" / f"{glyph.uid}.json", record)
