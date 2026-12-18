"""所有字库共用的逐字识别、复核与有界预取流程。"""
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import numpy as np

from . import ocr
from .diagnostics import task_checkpoint

PIPELINE_VERSION = 2


def recognize_regions(image, regions, min_score=.50, progress_callback=None, *, engine=None,
                      engine_factory=None, model_name=None, retry_low_confidence=True,
                      prefetch=True, glyph_paths=None):
    """保持裁切和候选规则，仅重叠下一批预处理与当前批推理。"""
    if not regions:
        return True
    if glyph_paths is not None and len(glyph_paths) != len(regions):
        raise ValueError("单字图片数量与识别区域数量不一致。")

    def progress(value, message):
        if progress_callback:
            progress_callback(value, message)

    setup_started = perf_counter()
    model_name = model_name or ocr.MODEL_NAME
    progress(0, f"正在准备 {model_name}")
    task_checkpoint("准备文字识别模型", 模型=model_name, 字框数=len(regions), 识别流程版本=PIPELINE_VERSION)
    if engine is None:
        factory = engine_factory or ocr.get_recognizer
        engine = factory(lambda value, message: progress(int(value * .18), message))
    batch_size = max(1, int(engine.batch_size))
    task_checkpoint("文字识别模型就绪", 模型=model_name,
                    准备耗时秒=round(perf_counter() - setup_started, 3),
                    批大小=batch_size, 推理线程数=getattr(engine, "inference_threads", None))

    def run_pass(indices, mode, start, span):
        found = {}
        crop_seconds = recognize_seconds = 0.0
        started_pass = perf_counter()
        task_checkpoint("开始识别轮次", 模型=model_name, 裁图方式=mode, 字框数=len(indices))

        def prepare(offset):
            started = perf_counter()
            images, owners = [], []
            for index in indices[offset:offset + batch_size]:
                candidate = (ocr.prepare_saved_character(glyph_paths[index], mode) if glyph_paths is not None
                             else ocr.prepare_character(image, regions[index], mode))
                if candidate is not None:
                    images.append(candidate)
                    owners.append(index)
            return images, owners, perf_counter() - started

        # 最多预取一批，后台只读原图；退出前等待裁图结束，避免关闭仍在读取的图片。
        use_prefetch = prefetch and len(indices) > batch_size
        pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ocr-crop") if use_prefetch else None
        future = None
        before = engine.prediction_cache_info() if hasattr(engine, "prediction_cache_info") else {}
        before = before if isinstance(before, dict) else {}
        try:
            if pool:
                future = pool.submit(prepare, 0)
            for offset in range(0, len(indices), batch_size):
                progress(start + int(span * offset / max(1, len(indices))),
                         f"{model_name}：{'识别' if mode == 'square' else '复核'} {offset}/{len(indices)} 个文字")
                images, owners, elapsed = future.result() if future else prepare(offset)
                crop_seconds += elapsed
                future = (pool.submit(prepare, offset + batch_size)
                          if pool and offset + batch_size < len(indices) else None)
                if images:
                    started = perf_counter()
                    predictions = engine.recognize(images)
                    recognize_seconds += perf_counter() - started
                    if len(predictions) != len(owners):
                        raise RuntimeError("文字识别引擎返回的结果数量不正确")
                    found.update(zip(owners, predictions))
                done = min(offset + batch_size, len(indices))
                progress(start + int(span * done / max(1, len(indices))),
                         f"{model_name}：{'识别' if mode == 'square' else '复核'} {done}/{len(indices)} 个文字")
        finally:
            if pool:
                pool.shutdown(wait=True, cancel_futures=True)
        after = engine.prediction_cache_info() if hasattr(engine, "prediction_cache_info") else {}
        after = after if isinstance(after, dict) else {}
        task_checkpoint("识别轮次完成", 模型=model_name, 裁图方式=mode, 字框数=len(indices),
                        已送入识别字数=len(found), 裁图耗时秒=round(crop_seconds, 3),
                        引擎耗时秒=round(recognize_seconds, 3),
                        轮次耗时秒=round(perf_counter() - started_pass, 3),
                        缓存命中字数=after.get("hits", 0) - before.get("hits", 0))
        return found

    best = run_pass(list(range(len(regions))), "square", 18, 48 if retry_low_confidence else 82)
    pending = [index for index in range(len(regions))
               if not ocr.is_single_cjk(best.get(index, ("", 0.0))[0])
               or not np.isfinite(best.get(index, ("", 0.0))[1])
               or best.get(index, ("", 0.0))[1] < .90]
    for mode, start in (("cell", 66), ("tight", 82)) if retry_low_confidence else ():
        alternatives = run_pass(pending, mode, start, 16)
        for index, (text, score) in alternatives.items():
            old_text, old_score = best.get(index, ("", 0.0))
            if ocr.is_single_cjk(text) and np.isfinite(score) and (
                    not ocr.is_single_cjk(old_text) or not np.isfinite(old_score)
                    or text == old_text and score > old_score or score > old_score + .04):
                best[index] = text, score

    # 先完成全部轮次，再提交结果，失败或取消不会留下半页更新。
    progress(100, f"{model_name}：文字识别完成")
    for index, region in enumerate(regions):
        text, score = best.get(index, ("", 0.0))
        if ocr.is_single_cjk(text) and np.isfinite(score) and score >= min_score:
            region.label, region.recognition_score, region.status = text, score, "已确认"
    return True
