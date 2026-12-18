"""用 JGJ 已保存的固定字框评测本地识别模型，原始结果写入独立目录。"""
import argparse
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from PIL import Image, ImageDraw

from app.character_project import read_text_image, regions_from_record
from app.ocr_models import MODELS, get_engine, pipeline_info, recognize_regions
from app.segmentation import crop_character
from app.ocr import is_single_cjk


# 包含整页、三字短页、惯用繁体、异体、形近误识和已报告的浅墨缺笔样本。
SAMPLES = (1, 2, 3, 5, 24, 32, 83, 99, 131, 211, 229, 264, 331, 370, 416, 478, 522, 529, 632, 640)


def records():
    directory = Path('字库/JGJ/3-单字/.imagelab-review')
    pages = {}
    for path in sorted(directory.glob('*.json')):
        record = json.loads(path.read_text(encoding='utf-8'))
        source = Path(record['source'])
        if source.stem.startswith('字帖') and source.stem[2:5].isdigit() and source.is_file():
            number = int(source.stem[2:5])
            if number in SAMPLES:
                if number in pages:
                    raise ValueError(f'测试样图编号有重复：{number}')
                pages[number] = record
    return [(number, pages[number]) for number in SAMPLES]


def contact_sheet(pages, destination):
    """输出无识别标签的字形图，供独立核对。"""
    with Image.new('RGB', (1120, len(pages) * 86), 'white') as sheet:
        draw = ImageDraw.Draw(sheet)
        for row, (number, record) in enumerate(pages):
            draw.text((5, row * 86 + 25), str(number), fill='black')
            with read_text_image(Path(record['source'])) as image:
                for column, region in enumerate(regions_from_record(record)):
                    with crop_character(image, region, 0) as crop:
                        box = crop.getbbox()
                        if box:
                            with crop.crop(box) as trimmed:
                                trimmed.thumbnail((74, 73), Image.Resampling.LANCZOS)
                                sheet.paste(trimmed, (65 + column * 86, row * 86 + 5), trimmed)
                    draw.text((65 + column * 86, row * 86 + 73), str(column + 1), fill='black')
        sheet.save(destination)


def main():
    """按模型顺序测量每页耗时，关闭预测缓存以比较首次处理。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--model', choices=MODELS, action='append')
    parser.add_argument('--sheet', action='store_true')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--freeze', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    snapshot = args.output / 'samples.json'
    if snapshot.is_file():
        pages = json.loads(snapshot.read_text(encoding='utf-8'))
    else:
        pages = records()
        temporary = snapshot.with_suffix('.tmp')
        temporary.write_text(json.dumps(pages, ensure_ascii=False, indent=2), encoding='utf-8')
        temporary.replace(snapshot)
    if args.freeze:
        return
    if args.sheet:
        contact_sheet(pages, args.output / '样本字形.png')
        return
    for model_id in args.model or MODELS:
        path = args.output / f'{model_id}.json'
        result = json.loads(path.read_text(encoding='utf-8')) if args.resume and path.is_file() else None
        completed = {page['page'] for page in result['pages']} if result else set()
        if len(completed) == len(pages):
            print(model_id, '测试已完成，保留原记录', flush=True)
            continue
        started = perf_counter()
        engine = get_engine(model_id, lambda n, m: print(model_id, n, m, flush=True))
        load_seconds = perf_counter() - started
        if hasattr(engine, '_disk_cache'):
            engine._disk_cache.close()
            engine._disk_cache = None
        if result is None:
            result = {'model': model_id, 'load_seconds': load_seconds,
                      'pipeline': pipeline_info(model_id), 'pages': []}
        if hasattr(engine, 'last_outputs'):
            original_recognize = engine.recognize
            raw_outputs = []
            def audited_recognize(images):
                values = original_recognize(images)
                raw_outputs.extend(engine.last_outputs)
                return values
            engine.recognize = audited_recognize
        for number, record in pages:
            if number in completed:
                continue
            if hasattr(engine, 'last_outputs'):
                raw_outputs.clear()
            regions = regions_from_record(record)
            for region in regions:
                region.label, region.status, region.recognition_score = '未识别', '待校对', 0.
            if hasattr(engine, 'clear_prediction_cache'):
                engine.clear_prediction_cache()
                # 轮次中相同输入也执行推理，避免由缓存造成时间差异。
                engine.prediction_cache_limit = 0
            with read_text_image(Path(record['source'])) as image:
                started = perf_counter()
                with patch('app.ocr_models.get_engine', return_value=engine):
                    recognize_regions(image, regions, 0., model_id=model_id)
                seconds = perf_counter() - started
            result['pages'].append({'page': number, 'name': Path(record['source']).name,
                'seconds': seconds, 'glyphs': [{'label': r.label if is_single_cjk(r.label) else '',
                                               'score': r.recognition_score} for r in regions]})
            if hasattr(engine, 'last_outputs'):
                result['pages'][-1]['raw_outputs'] = raw_outputs[:]
            temporary = path.with_suffix('.tmp')
            temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
            temporary.replace(path)
            print(model_id, number, len(regions), f'{seconds:.2f}', ''.join(r.label for r in regions), flush=True)
        if hasattr(engine, 'last_outputs'):
            engine.recognize = original_recognize
        del engine


if __name__ == '__main__':
    main()
