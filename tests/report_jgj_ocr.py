"""从实测记录生成 JGJ 模型对比报告与逐字明细。"""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import median

from app.ocr_models import MODELS
from app.reference_text import review_status


def compare(reference, prediction):
    if not prediction:
        return '无有效输出'
    relation = review_status(prediction, reference)
    return {'same': '精确匹配', 'variant': '异体', 'simplified': '简繁'}.get(relation, '错字')


def report(directory, destination):
    fixture = Path(__file__).parent / 'fixtures' / 'jgj_ocr_reference.json'
    reference = {int(key): value for key, value in json.loads(fixture.read_text(encoding='utf-8'))['pages'].items()}
    expected = sum(map(len, reference.values()))
    cells = []
    completed_rows = []
    summary = []
    details = []
    threshold_rows = []
    incomplete = []
    for model_id, model in MODELS.items():
        path = directory / f'{model_id}.json'
        raw = json.loads(path.read_text(encoding='utf-8')) if path.is_file() else {'pages': []}
        pages = {page['page']: page for page in raw['pages']}
        if pages.keys() != reference.keys():
            incomplete.append(f'{model.name} {len(pages)}/{len(reference)} 页')
            continue
        counts = Counter()
        accepted = correct_accepted = low_score = 0
        no_predictions = Counter()
        exact_pages = 0
        for key, text in reference.items():
            page = pages[key]
            if len(text) != len(page['glyphs']):
                raise ValueError(f'{model.name} 的样图 {page["name"]} 字框数与参考不一致')
            correct = 0
            for index, (char, output) in enumerate(zip(text, page['glyphs']), 1):
                prediction = output['label']
                outcome = compare(char, prediction)
                counts[outcome] += 1
                if prediction and output['score'] >= .5:
                    accepted += 1
                    correct_accepted += outcome == '精确匹配'
                elif prediction:
                    low_score += 1
                if char == '无':
                    no_predictions[prediction or '空'] += 1
                correct += outcome == '精确匹配'
                raw_outputs = page.get('raw_outputs', [])
                original = raw_outputs[index - 1] if len(raw_outputs) == len(text) else ''
                cells.append((model.name, page['name'], index, char, prediction, outcome,
                              round(output['score'], 5), original, round(page['seconds'], 3)))
            exact_pages += correct == len(text)
        elapsed = [page['seconds'] for page in pages.values()]
        exact = counts['精确匹配']
        compatible = exact + counts['异体'] + counts['简繁']
        completed_rows.append((model.name, sum(elapsed), exact, compatible))
        summary.append(f'| {model.name} | {raw["load_seconds"]:.2f} | {sum(elapsed):.2f} | '
                       f'{median(elapsed):.2f} | {exact}/{expected}（{exact/expected:.1%}） | '
                       f'{compatible}/{expected}（{compatible/expected:.1%}） | {exact_pages}/{len(reference)} |')
        no_text = '、'.join(f'{char} × {n}' for char, n in no_predictions.items())
        details.append(f'| {model.name} | {counts["异体"]} | {counts["简繁"]} | {counts["错字"]} | '
                       f'{counts["无有效输出"]} | {no_text} |')
        threshold_rows.append(f'| {model.name} | {accepted} | {correct_accepted} | '
                              f'{correct_accepted / accepted:.1%} | {low_score} |' if accepted else
                              f'| {model.name} | 0 | 0 | 无 | {low_score} |')

    lines = [
        '# JGJ 字库七种 OCR 模型耗时与准确度比较', '',
        f'样本为 JGJ 的 {len(reference)} 张初始化图和已保存的 {expected} 个字框。'
        '选样覆盖 12 字页、3 字页、浅墨、形近错字、繁体和异体字。', '',
        '参考答案经字形图逐字核读，并与旧校对记录交叉检查。'
        '严格准确率按参考字编码比对。兼容准确率接受项目既有的直接简繁与异体对应。'
        '旧校对对来／來等字形有统一用字规则，严格准确率包含这些编码差异。', '',
        '本机使用 Intel Core i5-10210U 和约 40 GB 可见内存，全部以 CPU 推理。'
        '识别计时包括裁图、推理与识别复核。页图读取、分字、模型加载单独排除。'
        '测试期间关闭结果缓存与经文参考。ONNX 模型最多进行两轮低置信复核，视觉语言模型执行单轮。'
        '主表保留全部有效单字预测，识别最低阈值设为 0，避免将低分但正确的答案误算为空输出。'
        '下文另按程序默认的 0.50 阈值列出自动确认情况。', '',
        '计时限制：测试前期原有桌面程序仍在执行 JGJ 的批量提取，CPU 存在其他负载；'
        '该程序于 2026 年 12 月 14 日 13 时 04 分正常退出，后续测试的负载较低。'
        '因此这些时间反映本机当时的实际等待时间，不能当作独占机器条件下的精确性能倍率。'
        '模型正确率按保存的逐字预测评分；评测不写回字库。', '',
        '视觉语言模型均使用官方权重、本地 Transformers、float32、贪心解码和最长 12 个输出词元。'
        '单字副本最长边为 384 像素，各模型处理器继续执行自己的官方缩放规则。'
        '这些结果测量当前软件的逐字识别适配效果，模型在整页文档解析任务中的成绩需要另行验证。', '',
    ]
    if incomplete:
        lines += ['**评测尚在进行。** 待完成 ' + '、'.join(incomplete) + '。', '']
    elif completed_rows:
        fastest = min(completed_rows, key=lambda row: row[1])
        highest = max(completed_rows, key=lambda row: row[2])
        lines += [f'本次样本中，{fastest[0]} 用时最少，为 {fastest[1]:.2f} 秒；'
                  f'{highest[0]} 的严格正确字数最高，为 {highest[2]}/{expected}。', '']
    lines += ['| 模型 | 加载秒 | 20 页识别秒 | 页耗时中位数秒 | 严格准确率 | 兼容准确率 | 整页全对 |',
              '| --- | ---: | ---: | ---: | ---: | ---: | ---: |', *summary, '',
              '## 字形差异', '',
              '| 模型 | 异体 | 简繁 | 错字 | 无有效输出 | 「无」的预测分布 |',
              '| --- | ---: | ---: | ---: | ---: | --- |', *details, '',
              '## 默认置信阈值的自动确认', '',
              '| 模型 | 自动确认字数 | 其中严格正确 | 自动确认准确率 | 有预测但低于阈值 |',
              '| --- | ---: | ---: | ---: | ---: |', *threshold_rows, '',
              '不同模型的置信度未经统一标定，相同阈值代表各自输出的置信分数。自动确认结果仍需用户复核。', '',
              '## 样图与明细', '', '样图编号为 ' + '、'.join(f'{key:03}' for key in reference) + '。', '',
              f'逐字结果见同目录的 {destination.with_suffix(".csv").name}。页耗时在该页的字形记录中重复列出。', '',
              '风险样本占比较高，准确率和耗时适用于本机、本次样本及所用软件配置。', '']
    destination.write_text('\n'.join(lines), encoding='utf-8')
    with destination.with_suffix('.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('模型', '样图', '阅读顺序', '参考字', '识别字', '判定', '置信度', '原始模型输出', '本页耗时秒'))
        writer.writerows(cells)
    return not incomplete


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    report(args.directory, args.destination)
