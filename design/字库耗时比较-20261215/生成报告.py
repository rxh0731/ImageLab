"""只读分析两份字库及既有日志，生成耗时比较报告和逐页明细。"""

from collections import Counter, defaultdict
from datetime import datetime, timedelta
import csv
import hashlib
import json
from pathlib import Path, PureWindowsPath
import statistics


ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
NAMES = ("金刚经-medium", "金刚经-small")
STAGES = ("单字输入读取", "单字分割", "文字识别", "识别后字形检查", "单字文件导出", "单字缩略图")


def load_lines(path):
    """跳过日志中的普通文本，保留有效的结构化事件和原始行号。"""
    result = []
    for number, line in enumerate(path.read_text(encoding="utf-8-sig", errors="replace").splitlines(), 1):
        try:
            value = json.loads(line)
        except (ValueError, TypeError):
            continue
        if isinstance(value, dict):
            result.append({**value, "日志行号": number})
    return result


def percentile(values, fraction):
    ordered = sorted(values)
    index = (len(ordered) - 1) * fraction
    lower = int(index)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] * (upper - index) + ordered[upper] * (index - lower) if upper != lower else ordered[lower]


def distribution(values):
    return {"数量": len(values), "总计": sum(values), "均值": statistics.mean(values),
            "中位数": statistics.median(values), "P90": percentile(values, .90),
            "P95": percentile(values, .95), "最小": min(values), "最大": max(values)}


def duration(value):
    return f"{value:.3f} 秒（{int(value // 3600)}小时{int(value % 3600 // 60)}分{value % 60:.3f}秒）"


def write_csv(name, rows):
    if not rows:
        return
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def table(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"] +
                     ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows])


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    timing = load_lines(ROOT / "logs/处理耗时.log")
    diagnostic = load_lines(ROOT / "logs/imagelab-desktop.log")
    results, records = {}, {}
    stage_csv, page_csv, pass_csv, raw_events = [], [], [], []
    for name in NAMES:
        project_root = ROOT / "字库" / name
        config = json.loads((project_root / "项目数据/项目.json").read_text(encoding="utf-8"))
        starts = [r for r in diagnostic if r.get("阶段") == "界面启动任务" and r.get("操作") == "批量提取"
                  and name in r.get("目录", "")]
        start = starts[-1]
        run = [r for r in diagnostic if r.get("任务") == start["任务"]]
        end = next(r for r in reversed(run) if r["阶段"] == "后台线程已结束")
        start_dt = datetime.fromisoformat(start["时间"]).replace(tzinfo=None, microsecond=0)
        end_dt = datetime.fromisoformat(end["时间"]).replace(tzinfo=None, microsecond=0) + timedelta(seconds=1)
        associated = [r for r in timing if name in r.get("图片", "")]
        batch = [r for r in associated if start_dt <= datetime.fromisoformat(r["时间"]) < end_dt]
        pages = defaultdict(dict)
        for entry in batch:
            page = PureWindowsPath(entry["图片"]).name
            assert entry["步骤"] not in pages[page], (name, page, entry["步骤"])
            pages[page][entry["步骤"]] = entry
        assert len(pages) == 659
        assert all(all(stage in page for stage in STAGES + ("单字提取",)) for page in pages.values())
        assert all(r["状态"] == "完成" for r in batch)
        counts = {p: stages["单字分割"]["字数"] for p, stages in pages.items()}
        assert sum(counts.values()) == 5029
        stages = {stage: distribution([page[stage]["耗时秒"] for page in pages.values()]) for stage in STAGES}
        page_stats = distribution([page["单字提取"]["耗时秒"] for page in pages.values()])
        unmeasured = page_stats["总计"] - sum(stats["总计"] for stats in stages.values())
        rounds = [r for r in run if r["阶段"] == "识别轮次完成"]
        inference = [r for r in run if r["阶段"] == "识别模型批次完成"]
        ready = [r for r in run if r["阶段"] == "文字识别模型就绪"]
        pass_stats = {}
        for mode in ("square", "cell", "tight"):
            selected = [r for r in rounds if r["裁图方式"] == mode]
            pass_stats[mode] = {key: sum(r.get(key, 0) for r in selected) for key in
                                ("字框数", "已送入识别字数", "缓存命中字数", "裁图耗时秒", "引擎耗时秒", "轮次耗时秒")}
            pass_csv.append({"字库": name, "轮次": mode, **pass_stats[mode]})
        sent = sum(r["已送入识别字数"] for r in rounds)
        hits = sum(r["缓存命中字数"] for r in rounds)
        actual = sum(r["输入尺寸"][0] for r in inference)
        assert sent == hits + actual
        shape_stats = []
        for shape in sorted({tuple(r["输入尺寸"]) for r in inference}):
            entries = [r for r in inference if tuple(r["输入尺寸"]) == shape]
            values = [r["推理耗时秒"] for r in entries]
            shape_stats.append({"输入尺寸": list(shape), **distribution(values)})
        current = {}
        for path in (project_root / "3-单字/.imagelab-review").glob("*.json"):
            value = json.loads(path.read_text(encoding="utf-8"))
            current[PureWindowsPath(value["source"]).name] = value
        records[name] = current
        regions = [region for record in current.values() for region in record["regions"]]
        reference = [r for r in timing if r.get("步骤") == "全库经文核对" and
                     end_dt <= datetime.fromisoformat(r["时间"]) < end_dt + timedelta(seconds=15)]
        excluded = [r for r in associated if r not in batch]
        excluded_stats = {stage: {"数量": len([r for r in excluded if r["步骤"] == stage]),
                                  "耗时秒": sum(r["耗时秒"] for r in excluded if r["步骤"] == stage)}
                          for stage in sorted({r["步骤"] for r in excluded})}
        results[name] = {"任务": start["任务"], "开始": start["时间"], "结束": end["时间"],
                         "进程": start["进程"], "整批秒": end["已耗时秒"], "阶段": stages,
                         "单页": page_stats, "页内未单列秒": unmeasured,
                         "页间及调度秒": end["已耗时秒"] - page_stats["总计"],
                         "页数": len(pages), "批量字数": sum(counts.values()),
                         "分割字数分布": dict(Counter(counts.values())), "页面": pages,
                         "轮次": pass_stats, "送入字次": sent, "命中字次": hits, "实际推理字次": actual,
                         "纯推理秒": sum(r["推理耗时秒"] for r in inference),
                         "解码秒": sum(r["解码耗时秒"] for r in inference),
                         "模型准备秒": sum(r["准备耗时秒"] for r in ready),
                         "线程配置": dict(Counter(r.get("推理线程数") for r in ready)),
                         "批大小": dict(Counter(r.get("批大小") for r in ready)),
                         "推理批次分布": shape_stats, "当前字数": len(regions),
                         "当前人工审核字数": sum(bool(r.get("manually_reviewed")) for r in regions),
                         "当前未识别字数": sum(r["label"] == "未识别" for r in regions),
                         "当前低于阈值字数": sum((r.get("recognition_score") or 0) < .5 for r in regions),
                         "当前平均置信度": statistics.mean(r.get("recognition_score") or 0 for r in regions),
                         "临近批后经文核对": reference, "批次外排除统计": excluded_stats,
                         "配置": {k: config[k] for k in ("spec", "bindings")}}
        for stage, stats in stages.items():
            stage_csv.append({"字库": name, "阶段": stage, **stats,
                              "整批占比百分数": stats["总计"] / end["已耗时秒"] * 100})
        raw_events.extend({"日志": "处理耗时.log", **r} for r in batch)
        raw_events.extend({"日志": "imagelab-desktop.log", **r} for r in run)
        print(f"已汇总 {name}：659 张，5029 字，{end['已耗时秒']:.3f} 秒", flush=True)

    medium, small = (results[name] for name in NAMES)
    names = sorted(medium["页面"])
    assert set(names) == set(small["页面"])
    assert all(medium["页面"][p]["单字分割"]["字数"] == small["页面"][p]["单字分割"]["字数"] for p in names)
    for page in names:
        row = {"图片": page, "批量字数": medium["页面"][page]["单字分割"]["字数"]}
        for name, prefix in zip(NAMES, ("Medium", "Small")):
            for stage in STAGES + ("单字提取",):
                row[f"{prefix}-{stage}秒"] = results[name]["页面"][page][stage]["耗时秒"]
        row["整页节省秒"] = row["Medium-单字提取秒"] - row["Small-单字提取秒"]
        row["整页提速倍数"] = row["Medium-单字提取秒"] / row["Small-单字提取秒"]
        page_csv.append(row)

    hashes = []
    for index, page in enumerate(names, 1):
        paths = [ROOT / "字库" / name / "2-初始化图" / page for name in NAMES]
        values = [digest(path) for path in paths]
        hashes.append({"图片": page, "Medium字节数": paths[0].stat().st_size,
                       "Small字节数": paths[1].stat().st_size, "Medium-SHA256": values[0],
                       "Small-SHA256": values[1], "完全相同": values[0] == values[1]})
        if index % 100 == 0:
            print(f"初始化输入 SHA-256 核验 {index}/659", flush=True)
    assert all(row["完全相同"] for row in hashes)

    disagreements, page_changes = [], []
    matched = equal = auto_matched = auto_equal = 0
    mismatch_pairs = Counter()
    for page in names:
        first, second = (records[name][page]["regions"] for name in NAMES)
        def geometry(region):
            return tuple(region[key] for key in ("x", "y", "width", "height"))
        left, right = {geometry(r): r for r in first}, {geometry(r): r for r in second}
        assert len(left) == len(first) and len(right) == len(second)
        common = set(left) & set(right)
        if len(common) != len(first) or len(common) != len(second) or any(r.get("manually_reviewed") for r in first + second):
            page_changes.append({"图片": page, "Medium当前字数": len(first), "Small当前字数": len(second),
                                 "同坐标字框数": len(common),
                                 "Medium人工审核": sum(bool(r.get("manually_reviewed")) for r in first),
                                 "Small人工审核": sum(bool(r.get("manually_reviewed")) for r in second)})
        for bounds in sorted(common):
            a, b = left[bounds], right[bounds]
            matched += 1
            same = a["label"] == b["label"]
            equal += same
            automatic = not a.get("manually_reviewed") and not b.get("manually_reviewed")
            auto_matched += automatic
            auto_equal += same and automatic
            if not same:
                if automatic:
                    mismatch_pairs[(a["label"], b["label"])] += 1
                disagreements.append({"图片": page, "x": bounds[0], "y": bounds[1],
                                      "宽": bounds[2], "高": bounds[3], "Medium文字": a["label"],
                                      "Small文字": b["label"], "Medium置信度": a.get("recognition_score", 0),
                                      "Small置信度": b.get("recognition_score", 0),
                                      "Medium人工审核": bool(a.get("manually_reviewed")),
                                      "Small人工审核": bool(b.get("manually_reviewed"))})

    compare = {"已核验初始化输入张数": len(hashes), "初始化输入总字节": sum(row["Medium字节数"] for row in hashes),
               "全部输入SHA256一致": True, "当前同坐标字框": matched, "当前相同文字": equal,
               "双方均未人工审核的同坐标字框": auto_matched, "其中相同文字": auto_equal,
               "当前记录发生人工审核或几何差异页面": page_changes,
               "未人工审核分歧字对": [{"Medium": a, "Small": b, "数量": count}
                                      for (a, b), count in mismatch_pairs.most_common()]}
    write_csv("各阶段耗时.csv", stage_csv)
    write_csv("逐页耗时比较.csv", page_csv)
    write_csv("OCR轮次与缓存.csv", pass_csv)
    write_csv("初始化输入SHA256核验.csv", hashes)
    write_csv("同坐标识别分歧.csv", disagreements)
    write_csv("当前人工审核与字框差异页.csv", page_changes)
    (OUT / "分析数据.json").write_text(json.dumps({"字库": results, "比较": compare}, ensure_ascii=False, indent=2), encoding="utf-8")
    with (OUT / "本次批次日志摘录.jsonl").open("w", encoding="utf-8") as stream:
        for row in raw_events:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")

    saved = medium["整批秒"] - small["整批秒"]
    ocr_saved = medium["阶段"]["文字识别"]["总计"] - small["阶段"]["文字识别"]["总计"]
    lines = ["# 金刚经 Medium 与 Small：单字提取耗时分析比较报告", "",
             "分析日期：2026年12月15日。时间统一按日志中的中国标准时间（UTC+8）。仅分析既有运行，不重新执行识别、不修改程序或字库。", "",
             "## 一、主要结论", "",
             f"两份字库各处理 **659张初始化图、5029个分字区域**，全部页面均有完成记录。Medium整批耗时 **{duration(medium['整批秒'])}**；Small为 **{duration(small['整批秒'])}**。Small本次节省 **{duration(saved)}**，缩短 **{saved / medium['整批秒'] * 100:.2f}%**，整批吞吐约为Medium的 **{medium['整批秒'] / small['整批秒']:.3f}倍**。", "",
             f"OCR阶段减少 **{ocr_saved:.3f}秒**，占整批节省时间的 **{ocr_saved / saved * 100:.2f}%**，是主要提速来源。但Small本次存在大量有效识别缓存，二者运行顺序、线程配置也不同，**本次实测总耗时可直接比较，不能把OCR阶段倍数当作模型在相同冷缓存条件下的纯速度倍数**。", "",
             "Small运行后，主要耗时转移到识别后字形检查、导出及缩略图；继续优化应优先研究这些阶段以及OCR裁图，保留原有像素和识别输入规则。", "",
             "## 二、数据来源与统计口径", "",
             "- `logs/处理耗时.log`：逐图读取、分割、OCR、检查、导出、缩略图及整页总耗时。", 
             "- `logs/imagelab-desktop.log`：按任务ID锁定整批边界，并取得OCR轮次、缓存、推理批次、准备模型等细分耗时。", 
             "- 两份字库的`项目数据/项目.json`及`3-单字/.imagelab-review/*.json`：核验参数、当前提取记录和人工审核状态。", 
             "- 对两份字库全部659对初始化图重新计算SHA-256，全部一致；逐页批量分割字数也全部一致。", 
             "- 大项‘单字提取’包含其余阶段；OCR轮次的裁图与推理有预取重叠，细分子任务耗时不能直接相加作为墙钟耗时。", 
             "- 以本次批量任务时间窗口筛选逐图日志，排除批后手动操作；逐图日志精确到秒，任务日志精确到毫秒，边界据任务日志确定。", "",
             "## 三、测试条件与可比性", "",
             table(["项目", "金刚经-medium", "金刚经-small"], [
                 ["任务ID", medium["任务"], small["任务"]],
                 ["开始", medium["开始"], small["开始"]],
                 ["结束（后台线程已结束）", medium["结束"], small["结束"]],
                 ["进程ID", medium["进程"], small["进程"]],
                 ["OCR", "PP-OCRv6 Medium", "PP-OCRv6 Small"],
                 ["分字算法", "分字算法-谢福平手书", "分字算法-谢福平手书"],
                 ["分字参数", "投影/碎片/最小墨迹系数均1.0；竖排右到左", "同左"],
                 ["最终置信阈值", "0.50", "0.50"],
                 ["OCR流程", "版本2；rgba-1024-margin10-v1；开启复核", "同左"],
                 ["模型推理线程数", "8线程（659页均相同）", "4线程（659页均相同）"],
                 ["模型批大小", "最多8字/批", "最多8字/批"],
                 ["输入", "659张；SHA-256逐张一致", "同左"],
                 ["初始化PNG总大小", f"{compare['初始化输入总字节'] / 1024**3:.3f} GiB", "同左"],
                 ["输出规格", "PNG；300 DPI；1287×1264像素；透明背景", "同左"]]), "",
             "输入图中包含约600 DPI的大图，不能只根据字库输出DPI判断OCR输入负载。当前流程先按字框裁单字、限制裁图尺寸，再归一化为模型输入（本次推理批次均为N×3×48×320）；模型并非直接接收整页高清原图。", "",
             "两次为同一进程先后运行，日志没有记录重复交替试验或清空缓存的受控测试步骤。本次分析也未清空任何缓存。日志未记录CPU占用、磁盘吞吐和其他程序负载，因此非OCR阶段差异不能解释为算法被优化。", "",
             "原图初始化图及人工橡皮擦修正由JGJ既有状态复制而来，本次没有重新初始化，**初始化耗时不计入本次单字提取，也不能据此比较抠图算法速度**。", "",
             "## 四、整批及逐页表现", "",
             table(["指标", "Medium", "Small"], [
                 ["整批墙钟秒", f"{medium['整批秒']:.3f}", f"{small['整批秒']:.3f}"],
                 ["逐页总耗时合计秒", f"{medium['单页']['总计']:.3f}", f"{small['单页']['总计']:.3f}"],
                 ["每页平均秒", f"{medium['单页']['均值']:.3f}", f"{small['单页']['均值']:.3f}"],
                 ["每页中位数秒", f"{medium['单页']['中位数']:.3f}", f"{small['单页']['中位数']:.3f}"],
                 ["每页P90秒", f"{medium['单页']['P90']:.3f}", f"{small['单页']['P90']:.3f}"],
                 ["每页P95秒", f"{medium['单页']['P95']:.3f}", f"{small['单页']['P95']:.3f}"],
                 ["最短/最长页秒", f"{medium['单页']['最小']:.3f} / {medium['单页']['最大']:.3f}", f"{small['单页']['最小']:.3f} / {small['单页']['最大']:.3f}"],
                 ["整批每小时图片", f"{659 * 3600 / medium['整批秒']:.2f}", f"{659 * 3600 / small['整批秒']:.2f}"],
                 ["整批平均每字秒（含全部阶段）", f"{medium['整批秒'] / 5029:.3f}", f"{small['整批秒'] / 5029:.3f}"],
                 ["失败/跳过/取消页", "0 / 0 / 0", "0 / 0 / 0"]]), "",
             f"659对页面中，Small更快的有 **{sum(r['整页节省秒'] > 0 for r in page_csv)}页**。逐页提速倍数中位数 **{statistics.median(r['整页提速倍数'] for r in page_csv):.3f}倍**。每页字数并不相同，详见逐页明细，不能以单页耗时直接推断该页识别难度。", "",
             "## 五、各阶段耗时与节省来源", "",
             table(["阶段", "Medium秒", "Medium占整批", "Small秒", "Small占整批", "节省秒", "缩短比例"], [
                 [stage, f"{medium['阶段'][stage]['总计']:.3f}", f"{medium['阶段'][stage]['总计'] / medium['整批秒'] * 100:.2f}%",
                  f"{small['阶段'][stage]['总计']:.3f}", f"{small['阶段'][stage]['总计'] / small['整批秒'] * 100:.2f}%",
                  f"{medium['阶段'][stage]['总计'] - small['阶段'][stage]['总计']:.3f}",
                  f"{(1 - small['阶段'][stage]['总计'] / medium['阶段'][stage]['总计']) * 100:.2f}%"] for stage in STAGES] + [
                 ["页内未单列开销", f"{medium['页内未单列秒']:.3f}", f"{medium['页内未单列秒'] / medium['整批秒'] * 100:.2f}%", f"{small['页内未单列秒']:.3f}", f"{small['页内未单列秒'] / small['整批秒'] * 100:.2f}%", f"{medium['页内未单列秒'] - small['页内未单列秒']:.3f}", "—"],
                 ["页间/任务调度开销", f"{medium['页间及调度秒']:.3f}", "—", f"{small['页间及调度秒']:.3f}", "—", "—", "—"],
                 ["整批合计", f"{medium['整批秒']:.3f}", "100%", f"{small['整批秒']:.3f}", "100%", f"{saved:.3f}", f"{saved / medium['整批秒'] * 100:.2f}%"]]), "",
             "每一阶段均有659条批内记录。页内未单列开销是整页总耗时减去六个互不嵌套阶段的余额，含记录构造、事务提交周边、日志/进度回调、关闭图片等未细分部分以及计时舍入差；不能全部归为某一种I/O。", "",
             table(["阶段", "Medium每页均值", "Medium P95", "Small每页均值", "Small P95"], [
                 [stage] + [f"{results[name]['阶段'][stage][metric]:.3f}秒" for name in NAMES for metric in ("均值", "P95")] for stage in STAGES]), "",
             "‘识别后字形检查’为每个字裁图并检查有效笔画；‘单字文件导出’还包含有效字形计算、留白、PNG编码及文件提交，不能全部视为磁盘写入；‘单字缩略图’为审核显示准备缩略图。这些都保留了现有质量处理。", "",
             "## 六、OCR细分：缓存、复核与真实推理", "",
             "### 6.1 缓存命中与实际推理量", "",
             table(["指标", "Medium", "Small"], [
                 ["首轮单字", "5029", "5029"],
                 ["进入每个复核轮次的字数", medium["轮次"]["cell"]["字框数"], small["轮次"]["cell"]["字框数"]],
                 ["总送入字次（包括复核）", medium["送入字次"], small["送入字次"]],
                 ["缓存命中字次", medium["命中字次"], small["命中字次"]],
                 ["缓存命中率（按字次）", f"{medium['命中字次'] / medium['送入字次'] * 100:.2f}%", f"{small['命中字次'] / small['送入字次'] * 100:.2f}%"],
                 ["真正执行推理字次", medium["实际推理字次"], small["实际推理字次"]],
                 ["纯模型推理合计秒", f"{medium['纯推理秒']:.4f}", f"{small['纯推理秒']:.4f}"],
                 ["CTC解码合计秒", f"{medium['解码秒']:.4f}", f"{small['解码秒']:.4f}"],
                 ["模型准备累计秒", f"{medium['模型准备秒']:.3f}", f"{small['模型准备秒']:.3f}"],
                 ["未命中推理平均每字次", f"{medium['纯推理秒'] / medium['实际推理字次'] * 1000:.2f}毫秒", f"{small['纯推理秒'] / small['实际推理字次'] * 1000:.2f}毫秒"]]), "",
             "缓存按模型SHA-256、运行时版本、推理线程数、归一化规则及实际归一化批次内容区分，因此Small命中不表示直接借用了Medium输出。目录名称不参与图像内容键，既有Small模型对同样输入的缓存可以复用。日志不能区分这些命中具体来自此前哪次任务，也不能精确拆分内存与磁盘命中来源。", "",
             "以同一输入尺寸N×3×48×320分组，列出真正执行推理的批次中位数；这比总OCR墙钟更接近模型计算差异，但样本不完全相同、线程数不同，仍不是严格受控基准。", "",
             table(["每批字数N", "Medium批次数", "Medium中位秒", "Small批次数", "Small中位秒", "观察倍数"], [
                 [a["输入尺寸"][0], a["数量"], f"{a['中位数']:.4f}", b["数量"], f"{b['中位数']:.4f}", f"{a['中位数'] / b['中位数']:.2f}"]
                 for a, b in zip(medium["推理批次分布"], small["推理批次分布"])]), "",
             "### 6.2 三轮识别的耗时", "",
             "首轮square为正方形裁图；首轮低于0.90或结果无效者进入cell、tight两种裁图复核。0.90是复核触发阈值，与字库配置中的最终0.50阈值不同；同一字会重复计为字次。", "",
             table(["模型/轮次", "字次", "命中字次", "裁图工作秒", "引擎调用秒", "轮次墙钟秒"], [
                 [name.rsplit("-", 1)[1] + "/" + mode, entry["已送入识别字数"], entry["缓存命中字数"],
                  f"{entry['裁图耗时秒']:.3f}", f"{entry['引擎耗时秒']:.3f}", f"{entry['轮次耗时秒']:.3f}"]
                 for name in NAMES for mode, entry in results[name]["轮次"].items()]), "",
             "裁图预取与推理重叠，‘裁图工作秒＋引擎调用秒’通常大于轮次墙钟，不能把这三列再次相加。引擎调用包含归一化、缓存查找、推理及解码等。Small的模型推理只占OCR很小一部分，剩余主要是裁图及其周边工作。", "",
             "## 七、慢页与逐页对照", ""]
    for name, prefix in zip(NAMES, ("Medium", "Small")):
        ranked = sorted(page_csv, key=lambda row: row[f"{prefix}-单字提取秒"], reverse=True)[:10]
        lines += [f"### {prefix}耗时最高的10页", "", table(["图片", "字数", "Medium总秒", "Small总秒", "Medium OCR秒", "Small OCR秒"], [
            [r["图片"], r["批量字数"], f"{r['Medium-单字提取秒']:.3f}", f"{r['Small-单字提取秒']:.3f}",
             f"{r['Medium-文字识别秒']:.3f}", f"{r['Small-文字识别秒']:.3f}"] for r in ranked]), ""]
    lines += ["全部659页的六阶段时间、整页时间及逐页节省量见《逐页耗时比较.csv》。", "",
              "## 八、当前结果状态与准确率边界", "",
              "本报告没有逐字人工标准答案，不能把置信度、已确认状态、模型间一致率当作准确率。特别是同样高置信的系统性错字，两模型也可能同时认错。", "",
              table(["当前保存记录", "Medium", "Small"], [
                  ["记录页数", "659", "659"],
                  ["当前区域数", medium["当前字数"], small["当前字数"]],
                  ["人工审核字数", medium["当前人工审核字数"], small["当前人工审核字数"]],
                  ["未识别占位数量", medium["当前未识别字数"], small["当前未识别字数"]],
                  ["分数低于0.50数量", medium["当前低于阈值字数"], small["当前低于阈值字数"]],
                  ["平均模型置信度（非准确率）", f"{medium['当前平均置信度']:.6f}", f"{small['当前平均置信度']:.6f}"]]), "",
              f"批量当时双方均为5029字；当前Medium已存在人工审核记录，且当前共{medium['当前字数']}个区域。因此批后保存记录不能直接代替批量运行的原始输出。按相同页名及完全相同坐标匹配，匹配{matched}对；排除任一方人工审核的条目后，余{auto_matched}对，其中{auto_equal}对文字完全相同（{auto_equal / auto_matched * 100:.2f}%）。这只是当前未人工审核条目的模型一致率，包含异体字、简繁差异和误识差异，**不是准确率**。", "",
              table(["人工审核或字框差异页", "Medium当前字数", "Small当前字数", "同坐标字框", "Medium人工审核", "Small人工审核"], [list(row.values()) for row in page_changes]), "",
              "未人工审核条目中，最常见的文字分歧如下。方向只表示Medium→Small，不代表前者一定正确。", "",
              table(["Medium文字", "Small文字", "数量"], [[a, b, count] for (a, b), count in mismatch_pairs.most_common(15)]), "",
              "如需准确率比较，应冻结批量原始输出，对同一份字图建立人工答案，分别统计严格字形文字准确率、允许异体/简繁的规范化准确率，并把分字错误与OCR错误分开计算。现有《同坐标识别分歧.csv》可用于优先审核有分歧的字，但一致项仍须抽样审核。", "",
              "## 九、经文核对与批后操作", "",
              "批量提取结束后，临近日志中的全库经文核对分别耗时：", "",
              table(["相邻批后核对", "日志时间", "耗时秒", "说明"], [
                  [name, r["时间"], r["耗时秒"], r["说明"]] for name in NAMES for r in results[name]["临近批后经文核对"]]), "",
              "这些核对日志没有字库路径，通过紧邻批量完成的时间及659页/5029字说明关联；不计入上面的批量总耗时，也不等于人工审核耗时。人工审核、改字及后续保存没有完整的用户操作起止记录，无法准确累计。", "",
              "为避免把批后手工动作算进模型比较，以下同路径但批量窗口外的日志已排除：", "",
              table(["字库", "步骤", "排除条数", "排除秒"], [
                  [name, stage, stats["数量"], f"{stats['耗时秒']:.3f}"]
                  for name in NAMES for stage, stats in results[name]["批次外排除统计"].items()]), "",
              "## 十、后续优化建议与收益上限", "",
              "1. **优先检查有效字形计算的重复工作。** 识别后检查、单字导出、缩略图都可能涉及裁图和有效字形计算；可研究一次计算后有界复用，确保去杂、留白、透明像素和导出结果完全一致，并限制内存占用。不能简单取消检查来换速度。", "",
              "2. **研究OCR裁图复用。** Small本次square/cell/tight裁图工作已超过纯模型推理；可优先复用同字框的基础裁图，避免多次扫描大图，但必须逐像素校验输入，不直接降低分辨率或取消复核。", "",
              "3. **导出和缩略图适度并行。** 对PNG编码、缩略图生成做有界预取/流水线试验，保留事务提交、取消、失败回滚和现有透明背景质量；先测CPU、磁盘和峰值内存再决定并行度。", "",
              "4. **以Small作为速度候选，按质量结果决定是否默认。** 本次Small速度优势明显，但没有标准答案支持其准确率更高；可考虑Small首识别、疑似错识再调用Medium的选择性复核方案，前提是验证分歧和高置信误识的召回能力。", "",
              "5. **正式冷/热缓存分开测试。** 固定输入、OCR版本和硬件条件；保留现有缓存，用独立临时缓存命名空间测试两模型冷缓存，再分别测试热缓存，交替顺序重复至少3次；线程数按各模型实测最优值固定并注明。此次未清空任何缓存，也未重跑。", "",
              f"仅作收益上限估算：Small当前OCR总计{small['阶段']['文字识别']['总计']:.3f}秒，即使OCR阶段完全变为零，整批仍约需{small['整批秒'] - small['阶段']['文字识别']['总计']:.3f}秒，最多只减少{small['阶段']['文字识别']['总计'] / small['整批秒'] * 100:.2f}%。因此后续只更换OCR模型，已经难以再次把本次Small总时间减半。", "",
              "## 十一、附属文件", "",
              "- `各阶段耗时.csv`：每阶段总计、均值、中位数、P90/P95、最小/最大与占比。",
              "- `逐页耗时比较.csv`：659页逐页各阶段耗时及节省量。",
              "- `OCR轮次与缓存.csv`：首轮、两轮复核及缓存分解。",
              "- `初始化输入SHA256核验.csv`：659对初始化输入逐文件校验。",
              "- `同坐标识别分歧.csv`：当前保存结果同坐标字框的识别差异，包含人工审核标记。",
              "- `当前人工审核与字框差异页.csv`：当前不能作为原始自动输出直接比较的页面。",
              "- `分析数据.json`：所有汇总及逐页原始记录、配置快照。",
              "- `本次批次日志摘录.jsonl`：本次两个任务的日志摘录，保留原始行号。",
              "- `生成报告.py`：可重复执行的只读分析脚本，仅重新生成本目录报告。", ""]
    report = OUT / "金刚经-medium与small-耗时分析比较报告.md"
    report.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"报告": str(report), "Medium总秒": medium["整批秒"], "Small总秒": small["整批秒"],
                      "节省秒": saved, "OCR节省秒": ocr_saved, "SHA一致": len(hashes),
                      "当前几何匹配": matched, "自动一致": [auto_equal, auto_matched]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
