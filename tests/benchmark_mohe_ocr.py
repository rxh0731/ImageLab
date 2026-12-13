"""固定字框比较摩诃般若 OCR 耗时和逐字结果，不修改字库。"""
import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import onnxruntime as ort

from app import mohe_segmentation, ocr
from app.character_project import read_text_image, segment_page_regions
from app.segmentation import CharacterRegion, recognize_regions


def main():
    """记录各阶段耗时和逐字结果。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--boxes', type=Path)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--threads', type=int)
    parser.add_argument('--batch', type=int)
    parser.add_argument('--repeat', type=int, default=1)
    args = parser.parse_args()

    def emit(**entry):
        print(json.dumps(entry, ensure_ascii=True), flush=True)

    with read_text_image(args.image) as image:
        started = perf_counter()
        if args.boxes:
            boxes = json.loads(args.boxes.read_text(encoding='utf-8'))['boxes']
        else:
            boxes = [asdict(r) for r in segment_page_regions(image, 'vertical_rl', mohe_segmentation)]
        emit(size=image.size, boxes=len(boxes), boxes_seconds=round(perf_counter() - started, 3))
        if args.limit and args.limit < len(boxes):
            boxes = [boxes[i * len(boxes) // args.limit] for i in range(args.limit)]
        session_init = ort.InferenceSession

        def new_session(*a, sess_options=None, **kw):
            if args.threads is not None:
                sess_options.intra_op_num_threads = args.threads
            return session_init(*a, sess_options=sess_options, **kw)

        started = perf_counter()
        with patch.object(ort, 'InferenceSession', new_session):
            engine = ocr.CharacterRecognizer(ocr.ensure_model())
        if args.batch:
            engine.batch_size = args.batch
        setup = perf_counter() - started
        session_run, prepare, decode = engine.session.run, ocr.prepare_character, ocr.decode_ctc
        stages = defaultdict(Counter)
        mode = 'square'
        widths = Counter()

        def timed_prepare(image, region, layout):
            nonlocal mode
            mode = layout
            started = perf_counter()
            result = prepare(image, region, layout)
            stages[mode]['prepare_s'] += perf_counter() - started
            stages[mode]['crops'] += 1
            return result

        def timed_run(names, inputs, *a, **kw):
            started = perf_counter()
            out = session_run(names, inputs, *a, **kw)
            elapsed = perf_counter() - started
            stages[mode]['inference_s'] += elapsed
            stages[mode]['batches'] += 1
            batch = next(iter(inputs.values()))
            widths[batch.shape[-1]] += 1
            count = sum(widths.values())
            if count % 10 == 0 or count <= 3:
                emit(mode=mode, batches=count, width=batch.shape[-1], seconds=round(elapsed, 3))
            return out

        def timed_decode(*a, **kw):
            started = perf_counter()
            out = decode(*a, **kw)
            stages[mode]['decode_s'] += perf_counter() - started
            return out

        engine.session.run = timed_run
        measurements = []
        with patch.object(ocr, 'prepare_character', timed_prepare), patch.object(ocr, 'decode_ctc', timed_decode):
            for _ in range(args.repeat):
                regions = [CharacterRegion(**box) for box in boxes]
                stages.clear()
                widths.clear()
                started = perf_counter()
                recognize_regions(image, regions, min_score=0, engine=engine)
                result = [[r.label, r.recognition_score] for r in regions]
                measurement = dict(seconds=perf_counter() - started, stages=dict(stages), widths=dict(widths),
                                   cache=engine.prediction_cache_info(), result=result)
                measurements.append(measurement)
                emit(seconds=measurement['seconds'], stages=measurement['stages'], widths=measurement['widths'],
                     cache=measurement['cache'])
        args.output.write_text(json.dumps(dict(image=str(args.image), size=image.size, setup=setup,
                                               threads=args.threads, batch=engine.batch_size, boxes=boxes,
                                               measurements=measurements), ensure_ascii=False), encoding='utf-8')


if __name__ == '__main__':
    main()
