
"""管理字库项目文件、算法版本和字形输出。"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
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

from .character_project import (DEFAULT_SETTINGS, SEGMENTATION_ADJUSTMENTS, analyze_page, fingerprint,
                                load_record, record_path)
from .exporting import export_image, on_white, read_dpi
from .ocr_models import DEFAULT_MODEL, model_info

ROOT = Path(__file__).resolve().parent.parent
ALGORITHM_CATALOG_FILE = ROOT / "templates" / "算法目录.json"
SUFFIXES = {".png", ".tif", ".tiff", ".jpg", ".jpeg", ".bmp", ".webp"}
FORMATS = ("png", "tif", "jpg", "psd")
# 每个字库批次使用明确的去背景和单字提取算法名称。
# 同一实现暂时可被多个批次算法复用，后续调整时通过新版本标识保持旧项目稳定。
ALGORITHMS = {
    "cleanup": {
        "cleanup-shiefuping-v2": ("抠图算法-谢福平手书", "xiefuping_cleanup"),
        "cleanup-taishan-v1": ("抠图算法-泰山金刚经", "taishan_cleanup"),
        "cleanup-shiefuping-v1": ("抠图算法-谢福平手书（旧版）", "baseline_v1.processing"),
    },
    "characters": {
        "characters-shiefuping-v1": ("分字算法-谢福平手书", "baseline_v1.segmentation"),
        "characters-taishan-v1": ("分字算法-泰山金刚经", "taishan_segmentation"),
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
    },
    "characters": {
        "characters-shiefuping-v1": {"reading_order": "vertical_rl", "ocr_threshold": .50},
        "characters-taishan-v1": {"reading_order": "vertical_rl", "ocr_threshold": .50},
    },
}
ALGORITHM_DEFAULT_PARAMS["cleanup"]["cleanup-shiefuping-v2"] = dict(
    ALGORITHM_DEFAULT_PARAMS["cleanup"]["cleanup-shiefuping-v1"])
# 兼容已经创建的字库项目。新建或重新选择算法时统一保存为上面的正式名称。
LEGACY_ALGORITHM_ALIASES = {
    "imagelab-cleanup-v1": "cleanup-shiefuping-v1",
    "imagelab-characters-v1": "characters-shiefuping-v1",
}
# 旧项目记录的是注释和文档字符串汉化前的文件摘要。
LOCALIZED_BASELINE_DIGESTS = {
    "imagelab-cleanup-v1": (
        "69dcac34ba1150e18cd2ea78b71cf6e93f9bc71fb4e3c813df15d18180a913df",
        "a9d031605ecfe238e008fa20b3113b706d366f58616b608ebf2377141e6d7f59",
    ),
    "cleanup-taishan-v1": (
        "a9d031605ecfe238e008fa20b3113b706d366f58616b608ebf2377141e6d7f59",
        "8955a2fea82adbecc1373b8b1b8f01e264dd4d35fd5a3003a05967980fbc61c7",
    ),
    "characters-taishan-v1": (
        "aeb2609a509478b347b1c7b6261e7279737f9e74712d03569484460b538bb65d",
        "0dc592f59aee40e118ce71ff7f24a967cf1dbc99e8eb18eb6e8ddb0b2be98d3a",
    ),
}
# 新增的三个倍率均为 1 时沿用原版分字行为，允许这两个已发布摘要读取。
SEGMENTATION_SOURCE_DIGEST = "709872bb39bdef36940bad857146539723215a605049d33515b4cb552a387648"
PREVIOUS_SEGMENTATION_DIGESTS = (
    "dd810aa1c0fa9db31098e86122a6e71d1af6adc899df8e70f7fe501bd9677ff1",
    "aeb2609a509478b347b1c7b6261e7279737f9e74712d03569484460b538bb65d",
)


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
        return dict.fromkeys(SEGMENTATION_ADJUSTMENTS, 1.0) | {"ocr_model_id": DEFAULT_MODEL} | values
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
            bound = data.get("bindings", {}).get(stage, {}).get("algorithm")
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
        compatible_segmentation = (stage == "characters" and actual == SEGMENTATION_SOURCE_DIGEST
                                   and expected in PREVIOUS_SEGMENTATION_DIGESTS)
        if (actual != expected and LOCALIZED_BASELINE_DIGESTS.get(identity) != (expected, actual)
                and not compatible_segmentation):
            raise ValueError(f"算法 {identity} 的实现与项目记录不一致。")
    return module


def published_binding(stage, identity, template, params):
    canonical = LEGACY_ALGORITHM_ALIASES.get(identity, identity)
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


@dataclass(frozen=True)
class Glyph:
    uid: str
    label: str
    page: str
    path: Path
    status: str
    margin: int = 10
    file_fingerprint: dict | None = None


class LibraryProject:
    def __init__(self, directory):
        self.directory = Path(directory).resolve()
        self.data = json.loads((self.directory / "项目数据" / "项目.json").read_text(encoding="utf-8"))
        if self.data.get("version") != 1:
            raise ValueError("字库项目版本不受支持。")
        self._pages_by_stem = {Path(item["name"]).stem: item for item in self.data["images"]}

    @property
    def name(self):
        return self.data["name"]

    @property
    def original(self):
        return self.directory / "原图"

    @property
    def initialized(self):
        return self.directory / "初始化图"

    @property
    def characters(self):
        return self.directory / "单字"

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
    def create(cls, libraries, name, source, recursive, spec, bindings, report):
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
        report(1, "正在扫描原图目录")
        skip_library_tree = libraries.is_relative_to(source)
        images = sorted((path for path in (source.rglob("*") if recursive else source.iterdir())
                         if path.is_file() and not path.is_symlink() and path.suffix.lower() in SUFFIXES
                         and (not skip_library_tree or not path.is_relative_to(libraries))),
                        key=lambda path: str(path.relative_to(source)).casefold())
        if not images:
            raise ValueError("所选目录没有支持的图片。")
        libraries.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".导入-", dir=libraries) as temporary:
            work = Path(temporary) / "项目"
            for folder in ("原图", "初始化图", "单字", "统一字形", "导出", "项目数据"):
                (work / folder).mkdir(parents=True)
            records, used_stems = [], set()
            for index, path in enumerate(images, 1):
                report(round(98 * (index - 1) / len(images)), f"导入 {index}/{len(images)} · {path.name}")
                relative = path.relative_to(source)
                stem = ".".join((*relative.parts[:-1], path.stem))
                name_candidate = stem
                number = 2
                while name_candidate.casefold() in used_stems:
                    name_candidate = f"{stem}~{number}"
                    number += 1
                used_stems.add(name_candidate.casefold())
                copied = work / "原图" / (name_candidate + path.suffix)
                shutil.copy2(path, copied)
                records.append({"name": copied.name, "source": str(path),
                                "relative": relative.as_posix(), "sha256": digest_file(copied),
                                "dpi": list(read_dpi(copied)), "fingerprint": fingerprint(copied)})
            report(99, "正在保存字库项目")
            write_json(work / "项目数据" / "项目.json",
                       {"version": 1, "name": name, "spec": spec, "bindings": bindings, "images": records})
            work.rename(destination)
        return cls(destination)

    def add_images(self, source, recursive, report):
        source = Path(source).resolve(strict=True)
        if not source.is_dir() or source.is_relative_to(self.directory):
            raise ValueError("请选择字库项目之外的原图目录。")
        paths = sorted((path for path in (source.rglob("*") if recursive else source.iterdir())
                        if path.is_file() and not path.is_symlink() and path.suffix.lower() in SUFFIXES),
                       key=lambda path: str(path.relative_to(source)).casefold())
        if not paths:
            raise ValueError("所选目录没有支持的图片。")
        used = {Path(item["name"]).stem.casefold() for item in self.data["images"]}
        added = []
        for index, path in enumerate(paths, 1):
            report(round(98 * (index - 1) / len(paths)), f"添加 {index}/{len(paths)} · {path.name}")
            relative = path.relative_to(source)
            stem = ".".join((*relative.parts[:-1], path.stem))
            candidate, number = stem, 2
            while candidate.casefold() in used:
                candidate = f"{stem}~{number}"
                number += 1
            used.add(candidate.casefold())
            target = self.original / (candidate + path.suffix)
            shutil.copy2(path, target)
            added.append({"name": target.name, "source": str(path),
                          "relative": relative.as_posix(), "sha256": digest_file(target),
                          "dpi": list(read_dpi(target)), "fingerprint": fingerprint(target)})
        self.data["images"].extend(added)
        self.save()
        self._pages_by_stem = {Path(item["name"]).stem: item for item in self.data["images"]}
        return len(added)

    def cleanup_parameters(self):
        params = dict(self.data["bindings"]["cleanup"]["params"])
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
        return {**DEFAULT_SETTINGS, **binding["params"],
                "format": self.spec["format"], "dpi": self.spec["dpi"],
                "use_output_dpi": True, "fallback_dpi": self.spec["dpi"],
                "allow_missing_dpi": True, "white_background": self.spec.get("white", False)}

    def result_path(self, original):
        return self.initialized / original.name

    def cleanup_record(self, original):
        path = self.metadata / "初始化记录" / f"{original.name}.json"
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
        return {}

    def cleanup_state(self, original):
        saved = self.cleanup_record(original)
        if not self.result_path(original).is_file():
            return "待初始化"
        if not saved or saved["result"] != fingerprint(self.result_path(original)):
            return "已有图 · 需核对"
        state = "已手工修正" if saved.get("manual") else "已初始化"
        active = self.cleanup_provenance(self.cleanup_parameters())
        if (saved["source"] != fingerprint(original) or saved.get("algorithm") != active["algorithm"]
                or saved.get("params_hash") != active["params_hash"]):
            state += " · 旧结果"
        return state

    def working_result(self, original):
        result = self.result_path(original)
        if not result.is_file():
            return result
        metadata = self.cleanup_record(original)
        master = self.initialized / ".透明母版" / f"{original.stem}.tif"
        if (master.is_file() and metadata.get("result") == fingerprint(result)
                and metadata.get("master") == fingerprint(master)):
            return master
        return result

    def initialized_page(self, page):
        original = self._pages_by_stem.get(page.stem)
        return self.initialized / original["name"] if original else page

    def cleanup_inputs(self):
        return [self.working_result(path) for path in self.originals if self.result_path(path).is_file()]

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

    def save_initialized(self, original, image, dpi, provenance, manual, overwrite=True):
        destination = self.result_path(original)
        suffix = original.suffix.lower()
        transparent_master = None
        if suffix in (".jpg", ".jpeg", ".bmp", ".webp"):
            transparent_master = self.initialized / ".透明母版" / f"{original.stem}.tif"
        dest_format = {".tiff": "tif", ".jpeg": "jpg"}.get(suffix, suffix[1:])
        if destination.exists() and not overwrite:
            raise FileExistsError(destination)
        with tempfile.TemporaryDirectory(prefix=".保存-", dir=self.initialized) as temp:
            stage = Path(temp)
            staged = stage / destination.name
            if dest_format in FORMATS:
                export_image(image, staged, dest_format, False, dpi)
            elif dest_format == "bmp":
                with on_white(image) as composite:
                    composite.save(staged, dpi=dpi)
            else:
                image.save(staged, lossless=True)
            sources = [(staged, destination)]
            if transparent_master:
                master = stage / "透明图.tif"
                export_image(image, master, "tif", False, dpi)
                transparent_master.parent.mkdir(exist_ok=True)
                sources.append((master, transparent_master))
            backups = {}
            for index, (_, target) in enumerate(sources):
                if target.exists():
                    backup = stage / f"备份-{index}"
                    os.link(target, backup)
                    backups[target] = backup
            published = []
            try:
                for pending, target in sources:
                    if overwrite or target != destination:
                        pending.replace(target)
                    else:
                        os.link(pending, target)
                    published.append(target)
                record = {**provenance, "manual": manual, "source": fingerprint(original),
                          "result": fingerprint(destination),
                          "master": fingerprint(transparent_master) if transparent_master else None,
                          "dpi": list(dpi)}
                write_json(self.metadata / "初始化记录" / f"{original.name}.json", record)
            except OSError:
                for target in reversed(published):
                    if target in backups:
                        backups[target].replace(target)
                    else:
                        target.unlink(missing_ok=True)
                raise
        return destination

    def cleanup_provenance(self, params):
        binding = self.data["bindings"]["cleanup"]
        return {"algorithm": binding["algorithm"], "template": binding["template"],
                "implementation_sha256": binding.get("implementation_sha256"),
                "parameters": deepcopy(params), "params_hash": digest_parameters(params)}

    def glyphs(self, issues=None):
        for page in self.cleanup_inputs():
            record = load_record(self.characters, page)
            if not record:
                if issues is not None and self.review_has_history(page):
                    issues.append(f"{self.initialized_page(page).name} · 初始化图已更新，请重新分字")
                continue
            params = record.get("algorithm_binding", {}).get("params", {})
            for region in record["regions"]:
                entry = record["exports"].get(region["uid"], {})
                name = entry.get("name", "")
                if not name:
                    continue
                path = self.characters / page.stem / name
                expected = entry.get("file_fingerprint")
                if Path(name).name == name and path.is_file() and fingerprint(path) == expected:
                    yield Glyph(region["uid"], region["label"], self.initialized_page(page).name,
                                path, region["status"], params.get("margin_percent", 10), expected)
                elif issues is not None:
                    issues.append(f"{name} · 单字图片缺失或已修改，请更新单字导出")

    def analyze(self, source, order, report, cancelled, binding=None):
        binding = binding or self.data["bindings"]["characters"]
        implementation = bound_algorithm("characters", binding)
        image, record = analyze_page(source, order, report, cancelled, implementation,
                                     binding["params"].get("ocr_threshold", .50),
                                     segmentation_params=binding["params"],
                                     ocr_model_id=binding["params"].get("ocr_model_id", DEFAULT_MODEL))
        record["algorithm_binding"] = deepcopy(binding)
        return image, record

    def review_has_history(self, source):
        return record_path(self.characters, source).is_file()

    def coordinate_record(self, glyph):
        path = self.metadata / "统一记录" / f"{glyph.uid}.json"
        if path.is_file():
            record = json.loads(path.read_text(encoding="utf-8"))
            if record["source"] == fingerprint(glyph.path):
                return record
        return {}

    def coordinated_path(self, glyph):
        record = self.coordinate_record(glyph)
        target = self.directory / "统一字形" / f"{glyph.uid}.png"
        if record and target.is_file() and record.get("output") == fingerprint(target):
            return target
        return None

    def save_coordinated(self, glyph, pixels, transform, grid):
        target = self.directory / "统一字形" / f"{glyph.uid}.png"
        export_image(pixels, target, "png", dpi=(self.spec["dpi"],) * 2)
        write_json(self.metadata / "统一记录" / f"{glyph.uid}.json",
                   {"source": fingerprint(glyph.path), "output": fingerprint(target),
                    "transform": transform, "grid": list(grid)})
