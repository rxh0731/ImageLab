
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image

from app.character_project import fingerprint, load_record, save_record, sync_exports, thumbnail_path
from app.exporting import export_image, read_dpi
from app.library_project import (ALGORITHMS, LEGACY_ALGORITHM_ALIASES, LibraryProject,
                                 algorithm_info, bound_algorithm, digest_file, write_json)
from app.library_render import ExportNaming, TRANSFORM, export_library, plan_library_export, render_glyph


class LibraryProjectTests(unittest.TestCase):
    def setUp(self):
        workspace = TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.root = Path(workspace.name)
        self.source = self.root / "扫描件"
        self.source.mkdir()
        self.libraries = self.root / "字库"
        self.spec = {"width": 180, "height": 220, "dpi": 450, "format": "png"}
        self.bindings = {
            "cleanup": {"algorithm": "imagelab-cleanup-v1", "template": "拓片",
                        "params": {"background_radius": 31}},
            "characters": {"algorithm": "imagelab-characters-v1", "template": "竖排",
                           "params": {"margin_percent": 10, "ocr_threshold": .70}},
        }

    def write_source(self, relative, fill=(38, 42, 47)):
        path = self.source / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        with Image.new("RGB", (140, 140), "white") as image:
            image.paste(fill, (40, 35, 100, 105))
            image.save(path, dpi=(300, 300))
        return path

    def test_named_algorithm_catalog_and_legacy_names(self):
        self.assertEqual(
            [title for title, _ in ALGORITHMS["cleanup"].values()],
            ["抠图算法-谢福平手书", "抠图算法-泰山金刚经", "抠图算法-谢福平手书（旧版）",
             "抠图算法-摩诃般若"],
        )
        self.assertEqual(
            [title for title, _ in ALGORITHMS["characters"].values()],
            ["分字算法-谢福平手书", "分字算法-泰山金刚经", "分字算法-摩诃般若"],
        )
        self.assertEqual(
            algorithm_info("cleanup", "imagelab-cleanup-v1")[0],
            "抠图算法-谢福平手书（旧版）",
        )
        self.assertEqual(
            algorithm_info("characters", "imagelab-characters-v1")[0],
            "分字算法-谢福平手书",
        )
        self.assertEqual(set(LEGACY_ALGORITHM_ALIASES), {
            "imagelab-cleanup-v1", "imagelab-characters-v1",
        })

    def create(self, name="试验字库", recursive=True):
        return LibraryProject.create(self.libraries, name, self.source, recursive,
                                     self.spec, self.bindings, lambda *_: None)

    def test_import_preserves_bytes_and_uses_unique_stems_across_extensions(self):
        sources = (self.write_source("foo.bar.png"), self.write_source("foo/bar.tif"),
                   self.write_source("foo/卷一/原图.png", (32, 32, 32)))
        project = self.create()
        self.assertEqual(len(project.originals), 3)
        self.assertEqual(len({path.stem.casefold() for path in project.originals}), 3)
        self.assertIn("foo.卷一.原图.png", {path.name for path in project.originals})
        self.assertCountEqual(map(digest_file, project.originals), map(digest_file, sources))
        self.assertEqual([path.name for path in self.create("不含子目录", False).originals], ["foo.bar.png"])

    def test_add_images_appends_without_rewriting_existing_originals(self):
        first = self.write_source("卷一/一.png")
        project = self.create()
        before = digest_file(project.originals[0])
        added_source = self.write_source("卷二/一.png", (35, 35, 35))
        count = project.add_images(self.source / "卷二", False, lambda *_: None)
        self.assertEqual(count, 1)
        self.assertEqual(digest_file(project.originals[0]), before)
        self.assertEqual({path.name for path in project.originals}, {"卷一.一.png", "一.png"})
        self.assertEqual(digest_file(project.originals[1]), digest_file(added_source))
        duplicate = self.write_source("卷二/副本.png", (35, 35, 35))
        scan = project.scan_images(duplicate.parent, False, lambda *_: None)
        self.assertEqual(len(scan.duplicates), 2)
        self.assertEqual(project.add_images(duplicate.parent, False, lambda *_: None, scan), 0)

    def test_project_uses_frozen_algorithm_and_copied_parameters(self):
        self.write_source("原图.png")
        original = self.create()
        self.bindings["cleanup"]["params"]["background_radius"] = 47
        second = self.create("试验第二版")
        reopened = LibraryProject(original.directory)
        self.assertEqual(reopened.cleanup_parameters()["background_radius"], 31)
        self.assertEqual(second.cleanup_parameters()["background_radius"], 47)
        binding = reopened.data["bindings"]["cleanup"]
        self.assertTrue(bound_algorithm("cleanup", binding).__name__.endswith("baseline_v1.processing"))
        with self.assertRaisesRegex(ValueError, "实现"):
            bound_algorithm("cleanup", {**binding, "implementation_sha256": "unexpected"})

    def test_bindings_with_pretranslation_source_digests_remain_valid(self):
        old_digests = {
            "cleanup": "69dcac34ba1150e18cd2ea78b71cf6e93f9bc71fb4e3c813df15d18180a913df",
            "characters": "dd810aa1c0fa9db31098e86122a6e71d1af6adc899df8e70f7fe501bd9677ff1",
        }
        for stage, digest in old_digests.items():
            with self.subTest(stage=stage):
                binding = {**self.bindings[stage], "implementation_sha256": digest}
                self.assertIn("baseline_v1", bound_algorithm(stage, binding).__name__)
                with patch("app.library_project.digest_file", return_value="unexpected"):
                    with self.assertRaisesRegex(ValueError, "实现"):
                        bound_algorithm(stage, binding)

    def test_jpeg_initialization_saves_transparent_png_and_exports_glyphs_at_project_size(self):
        source = self.write_source("卷一/一.jpg")
        project = self.create()
        original = project.originals[0]
        provenance = project.cleanup_provenance(project.cleanup_parameters())
        with Image.new("RGBA", (140, 140), (205, 180, 90, 0)) as alpha_master:
            alpha_master.paste((38, 42, 47, 255), (40, 35, 100, 105))
            alpha_master.putpixel((39, 35), (120, 85, 40, 96))
            initialized = project.save_initialized(original, alpha_master, (300, 300), provenance, True)
            self.assertEqual(alpha_master.getpixel((0, 0)), (205, 180, 90, 0))
        self.assertEqual(initialized.name, "卷一.一.png")
        self.assertEqual(digest_file(original), digest_file(source))
        page, = project.cleanup_inputs()
        self.assertEqual(page, initialized)
        self.assertEqual(list(project.initialized.iterdir()), [initialized])
        with Image.open(page) as image:
            self.assertEqual(image.mode, "RGBA")
            self.assertEqual(image.size, (140, 140))
            self.assertEqual(image.getpixel((0, 0)), (0, 0, 0, 0))
            self.assertEqual(image.getpixel((39, 35)), (120, 85, 40, 96))
            self.assertEqual(image.getpixel((80, 60)), (38, 42, 47, 255))
            self.assertAlmostEqual(image.info["dpi"][0], 300, delta=.0127)
        self.assertTrue(project.cleanup_record(original)["manual"])
        from app.baseline_v1 import segmentation
        with patch.object(segmentation, "recognize_regions") as recognize:
            image, record = project.analyze(page, "vertical_rl", lambda *_: None, lambda: False)
        self.assertEqual(recognize.call_args.kwargs["min_score"], .70)
        self.assertEqual(len(record["regions"]), 1)
        record["regions"][0].update(label="一", status="已确认")
        with image:
            paths = sync_exports(image, record, project.characters, project.character_parameters())
        self.assertEqual(len(paths), 1)
        glyph, = project.glyphs()
        self.assertEqual(glyph.page, initialized.name)
        destination = project.exported
        export_library(project, [glyph], destination, False, "stop", lambda *_: None)
        transform = {**TRANSFORM, "rotation": 8}
        with render_glyph(glyph.path, (180, 220), (160, 200), transform) as image:
            project.save_coordinated(glyph, image, transform, (160, 200))
        export_library(project, [glyph], destination, True, "overwrite", lambda *_: None)
        exported, = destination.glob("*.png")
        with Image.open(exported) as image, Image.open(project.coordinated_path(glyph)) as saved:
            self.assertEqual(image.size, (180, 220))
            self.assertEqual(image.tobytes(), saved.tobytes())
        # PNG 以整数像素每米保存分辨率，最小单位相当于 0.0254 DPI。
        self.assertAlmostEqual(read_dpi(exported)[0], 450, delta=.0127)

    def test_glyph_label_correction_reopens_and_changes_export_names(self):
        self.write_source("卷一.jpg")
        project = self.create()
        original, = project.originals
        with Image.new("RGBA", (140, 140), (0, 0, 0, 255)) as image:
            page = project.save_initialized(original, image, (300, 300),
                                            project.cleanup_provenance(project.cleanup_parameters()), True)
            path = project.characters / page.stem / "元-卷一-001.png"
            path.parent.mkdir()
            image.save(path)
        source_fingerprint = fingerprint(path)
        record = {
            "source": str(page), "version": 1, "fingerprint": fingerprint(page),
            "regions": [{"uid": "item-1", "label": "元", "status": "待校对"}],
            "exports": {"item-1": {"name": path.name, "file_fingerprint": source_fingerprint}},
        }
        save_record(project.characters, record)
        glyph, = project.glyphs()
        decision = {"status": "confirmed", "keep_uid": glyph.uid, "excluded_uids": ["item-2"]}
        decisions_path = project.metadata / "重复字形检查.json"
        write_json(decisions_path, {"groups": {"test": decision}})
        self.assertEqual(project.duplicate_excluded_uids(), {"item-2"})
        with self.assertRaisesRegex(ValueError, "一个汉字"):
            project.save_glyph_label(glyph, "无法")
        project.save_glyph_label(glyph, "无")

        reopened = LibraryProject(project.directory)
        corrected, = reopened.glyphs()
        self.assertEqual((corrected.uid, corrected.label, corrected.original_label), (glyph.uid, "无", "元"))
        self.assertEqual(fingerprint(path), source_fingerprint)
        self.assertEqual(load_record(project.characters, page), record)
        self.assertEqual(reopened.duplicate_excluded_uids(), set())
        decision["label_revisions"] = {glyph.uid: reopened.glyph_label_corrections()[glyph.uid]["revision"]}
        write_json(decisions_path, {"groups": {"test": decision}})
        self.assertEqual(reopened.duplicate_excluded_uids(), {"item-2"})
        _, entries, _ = plan_library_export(reopened, [corrected], reopened.exported, "extracted",
                                           "character", ExportNaming(("character", "sequence")))
        self.assertEqual(entries[0].relative, Path("无/无-001.png"))
        _, entries, _ = plan_library_export(reopened, [corrected], reopened.exported, "extracted",
                                           "character", ExportNaming())
        self.assertEqual(entries[0].relative, Path("无") / path.name)

        reopened.save_glyph_label(corrected, corrected.original_label)
        restored, = reopened.glyphs()
        self.assertEqual((restored.label, restored.original_label), ("元", None))
        self.assertEqual(reopened.duplicate_excluded_uids(), set())

    def test_opening_legacy_project_upgrades_work_directories_and_reviews(self):
        self.write_source("一.jpg")
        project = self.create()
        work = {"原图": project.original, "初始化图": project.initialized, "单字": project.characters,
                "统一字形": project.coordinated, "导出": project.exported}
        self.assertEqual([path.name for path in work.values()],
                         ["1-原图", "2-初始化图", "3-单字", "4-统一字形", "5-导出"])
        for old, numbered in work.items():
            numbered.rename(project.directory / old)
        legacy_source = project.directory / "初始化图" / ".透明母版" / "一.tif"
        with Image.new("RGBA", (140, 140), (17, 35, 41, 255)) as image:
            export_image(image, legacy_source, "tif")
        old_characters = project.directory / "单字"
        record = {"version": 1, "source": str(legacy_source), "fingerprint": fingerprint(legacy_source),
                  "regions": [{"uid": "a1", "label": "一", "status": "已确认"}]}
        save_record(old_characters, record)
        thumb = thumbnail_path(old_characters, legacy_source, "a1")
        thumb.parent.mkdir(parents=True)
        thumb.write_bytes(b"thumbnail")
        legacy_export = project.directory / "导出"
        write_json(project.metadata / "最近导出.json", {"folder": str(legacy_export)})
        (legacy_export / "保留.png").write_bytes(b"export")

        reopened = LibraryProject(project.directory)
        self.assertTrue(reopened.originals[0].is_file())
        source = reopened.initialized / ".透明母版" / "一.tif"
        self.assertEqual(load_record(reopened.characters, source), {**record, "source": str(source)})
        self.assertEqual(thumbnail_path(reopened.characters, source, "a1").read_bytes(), b"thumbnail")
        recent = json.loads((reopened.metadata / "最近导出.json").read_text(encoding="utf-8"))
        self.assertEqual(recent["folder"], str(reopened.exported))
        self.assertEqual((reopened.exported / "保留.png").read_bytes(), b"export")
        self.assertTrue(all(not (project.directory / old).exists() for old in work))
        self.assertEqual(LibraryProject(project.directory).original, reopened.original)

    def test_legacy_jpeg_and_master_remain_readable_until_png_is_saved(self):
        self.write_source("一.jpg")
        project = self.create()
        original, = project.originals
        legacy = project.initialized / original.name
        master = project.initialized / ".透明母版" / "一.tif"
        record_path = project.metadata / "初始化记录" / "一.jpg.json"
        provenance = project.cleanup_provenance(project.cleanup_parameters())
        with Image.new("RGBA", (140, 140), (17, 35, 41, 255)) as image:
            export_image(image, legacy, "jpg")
            export_image(image, master, "tif")
            write_json(record_path, {**provenance, "manual": True, "source": fingerprint(original),
                                     "result": fingerprint(legacy), "master": fingerprint(master)})
            save_record(project.characters, {"source": str(master), "regions": []})
            self.assertEqual(project.cleanup_inputs(), [master])
            self.assertEqual(project.cleanup_state(original), "待审核")
            with self.assertRaises(FileExistsError):
                project.save_initialized(original, image, (300, 300), provenance, False, overwrite=False)
            png = project.save_initialized(original, image, (300, 300), provenance, True)
        self.assertEqual(project.cleanup_inputs(), [png])
        self.assertEqual(project.old_review_record(png)["source"], str(master))
        self.assertTrue(legacy.is_file())
        self.assertTrue(master.is_file())

    def test_character_ink_threshold_changes_project_segmentation(self):
        source = self.source / "小字.png"
        with Image.new("RGBA", (140, 140)) as pixels:
            pixels.paste((38, 42, 47, 255), (50, 50, 75, 74))
            pixels.save(source)
        project = self.create()
        from app.baseline_v1 import segmentation
        with patch.object(segmentation, "recognize_regions"):
            image, record = project.analyze(source, "vertical_rl", lambda *_: None, lambda: False)
            with image:
                self.assertEqual(len(record["regions"]), 1)
            binding = deepcopy(project.data["bindings"]["characters"])
            binding["params"]["minimum_ink_scale"] = 1.5
            project.update_settings(project.name, project.spec, {"characters": binding})
            reopened = LibraryProject(project.directory)
            image, record = reopened.analyze(source, "vertical_rl", lambda *_: None, lambda: False)
            with image:
                self.assertEqual(len(record["regions"]), 0)
                self.assertEqual(record["algorithm_binding"]["params"]["minimum_ink_scale"], 1.5)

    def test_failed_initialization_save_keeps_previous_result_and_record(self):
        self.write_source("一.jpg")
        project = self.create()
        original, = project.originals
        provenance = project.cleanup_provenance(project.cleanup_parameters())
        with Image.new("RGBA", (35, 40), (17, 35, 41, 255)) as image:
            result = project.save_initialized(original, image, (300, 300), provenance, False)
            record = deepcopy(project.cleanup_record(original))
            before = digest_file(result), digest_file(project.working_result(original))
            image.paste((187, 53, 41, 255), (0, 0, 35, 40))
            with patch("app.library_project.write_json", side_effect=OSError("保存失败")):
                with self.assertRaises(OSError):
                    project.save_initialized(original, image, (300, 300), provenance, True)
        self.assertEqual(project.cleanup_record(original), record)
        self.assertEqual((digest_file(result), digest_file(project.working_result(original))), before)
