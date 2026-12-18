"""读取现有校对字框，比较旧识别流程、共享流程与缓存耗时，不修改字库。"""
import argparse
from contextlib import ExitStack
from dataclasses import asdict, fields
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

from app import ocr, ocr_models, ocr_pipeline
from app.baseline_v1 import ocr as old_ocr
from app.baseline_v1.segmentation import recognize_regions as old_recognize
from app.character_project import read_text_image
from app.ocr_cache import OCRDiskCache
from app.segmentation import CharacterRegion


def main():
    """使用固定字框和空缓存，记录逐字结果及耗时差异。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=32)
    parser.add_argument("--repeat", type=int, default=2)
    parser.add_argument("--library", action="append")
    args = parser.parse_args()
    if args.limit < 2 or args.repeat < 1:
        parser.error("样字数量至少为二，重复次数至少为一。")
    root = Path(__file__).resolve().parents[1]
    cases = []
    for library, names in (("JGJ", ("字帖001.png", "字帖005.png", "字帖331.png", "字帖640.png")),
                           ("摩訶般若", None), ("金刚经-泰山", None)):
        if args.library and library not in args.library:
            continue
        selected = []
        for path in sorted((root / "字库" / library / "3-单字" / ".imagelab-review").glob("*.json")):
            record = json.loads(path.read_text(encoding="utf-8"))
            source = Path(record["source"])
            if record.get("regions") and source.is_file() and (names is None or source.name in names):
                selected.append((source, record))
                if names is None:
                    break
        for source, record in sorted(selected):
            boxes = record["regions"]
            if len(boxes) > args.limit:
                # 兼顾均匀空间取样与历史低置信字，保留原有阅读顺序。
                indices = {index * len(boxes) // (args.limit // 2) for index in range(args.limit // 2)}
                indices.update(sorted(range(len(boxes)), key=lambda index: boxes[index].get("recognition_score", 0))
                               [:args.limit - len(indices)])
                if len(indices) < args.limit:
                    indices.update(index for index in range(len(boxes)) if index not in indices
                                   and len(indices) < args.limit)
                boxes = [boxes[index] for index in sorted(indices)][:args.limit]
            cases.append((library, source, boxes))
    if not cases:
        raise ValueError("没有找到可比较的已分字样图。")
    started = perf_counter()
    baseline_engine = old_ocr.CharacterRecognizer(old_ocr.ensure_model())
    baseline_setup = perf_counter() - started
    started = perf_counter()
    engine = ocr.CharacterRecognizer(ocr.ensure_model())
    setup = perf_counter() - started
    keys = {field.name for field in fields(CharacterRegion)}
    entries = []

    with TemporaryDirectory(prefix="ocr-benchmark-") as temporary:
        engine._disk_cache.close()
        for library, source, boxes in cases:
            with read_text_image(source) as image:
                entry = {"library": library, "source": str(source), "size": image.size,
                         "boxes": len(boxes), "measurements": []}
                for repeat in range(args.repeat):
                    methods = ("baseline", "shared") if repeat % 2 == 0 else ("shared", "baseline")
                    for method in methods:
                        active = baseline_engine if method == "baseline" else engine
                        active.clear_prediction_cache()
                        if method == "shared":
                            engine._disk_cache.close()
                            engine._disk_cache = OCRDiskCache(Path(temporary) / f"{len(entries)}-{repeat}.sqlite3",
                                                             ("基准测试",))
                        regions = [CharacterRegion(**{key: value for key, value in box.items() if key in keys})
                                   for box in boxes]
                        for region in regions:
                            region.label, region.status, region.recognition_score = "未识别", "待校对", 0
                        events = []
                        started = perf_counter()
                        with ExitStack() as stack:
                            stack.enter_context(patch("app.diagnostics.task_checkpoint", side_effect=
                                                      lambda phase, **details: events.append((phase, details))))
                            if method == "baseline":
                                stack.enter_context(patch.object(old_ocr, "get_recognizer", return_value=active))
                                old_recognize(image, regions, min_score=0)
                            else:
                                stack.enter_context(patch("app.ocr_pipeline.task_checkpoint", side_effect=
                                                          lambda phase, **details: events.append((phase, details))))
                                ocr_pipeline.recognize_regions(image, regions, min_score=0, engine=active)
                        seconds = perf_counter() - started
                        measurement = {"method": method, "repeat": repeat, "seconds": seconds,
                                       "result": [[region.label, region.recognition_score, region.status]
                                                  for region in regions], "events": events}
                        entry["measurements"].append(measurement)
                        print(json.dumps({"library": library, "file": source.name, "glyphs": len(boxes),
                                          "method": method, "repeat": repeat, "seconds": round(seconds, 3)},
                                         ensure_ascii=True), flush=True)
                    if repeat == args.repeat - 1:
                        engine.clear_prediction_cache()
                        regions = [CharacterRegion(**{key: value for key, value in box.items() if key in keys})
                                   for box in boxes]
                        started = perf_counter()
                        ocr_pipeline.recognize_regions(image, regions, min_score=0, engine=engine)
                        entry["disk_reuse_seconds"] = perf_counter() - started
                        entry["disk_cache_hits"] = engine.prediction_cache_info()["hits"]
                entries.append(entry)
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(json.dumps({"baseline_setup": baseline_setup, "setup": setup,
                                                  "entries": entries}, ensure_ascii=False, indent=2), encoding="utf-8")
        engine._disk_cache.close()


if __name__ == "__main__":
    main()
