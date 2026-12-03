"""批量保存校对修改，沿用已有分字和识别结果。"""
from copy import deepcopy
from pathlib import Path
import time

from .character_project import (CharacterCancelled, fingerprint, needs_export_pixels,
                                save_record, sync_exports)
from .exporting import read_text_image


def save_review_edits(root, records, drafts, settings, include_pending=False,
                      progress=None, cancelled=lambda: False, overwrite_sources=()):
    grouped = {}
    for (source, uid), change in drafts.items():
        grouped.setdefault(source, {})[uid] = change
    updated, saved, failures = {}, [], []
    started = time.perf_counter()
    for number, (source, changes) in enumerate(grouped.items()):
        if cancelled():
            break
        image = None
        try:
            record = deepcopy(records[source])
            if fingerprint(Path(source)) != record["fingerprint"]:
                raise ValueError("输入图片已改变，请重新载入并检查字框后再保存。")
            regions = {r["uid"]: r for r in record["regions"]}
            if not changes.keys() <= regions.keys():
                raise ValueError("部分字框已被删除或重新分析，请检查对应草稿。")
            renamed = set()
            for uid, change in changes.items():
                label = change["label"].strip() or "未识别"
                status = change["status"] if label != "未识别" else "待校对"
                if label != regions[uid]["label"]:
                    renamed.add(uid)
                regions[uid].update(label=label, status=status, manually_reviewed=True)
            # 校对修改沿用该页原来的导出参数。
            config = record.get("export_settings") or settings
            export_uids = {uid for uid in changes if include_pending
                           or regions[uid]["status"] == "已确认" or uid in record.get("exports", {})}
            export_uids = {uid for uid in export_uids if uid in renamed or uid not in record.get("exports", {})}

            def report(value, message):
                if cancelled():
                    raise CharacterCancelled()
                if progress:
                    progress(round((number + value / 100) * 100 / max(1, len(grouped))),
                             f"{Path(source).name}：{message}")

            report(0, f"保存校对 {number + 1}/{len(grouped)}")
            if export_uids:
                if needs_export_pixels(record, root, config, only_uids=export_uids):
                    image = read_text_image(Path(source))
                sync_exports(image, record, root, config, include_pending, report, cancelled,
                             source in overwrite_sources, only_uids=export_uids)
            # 图片已完成提交，即使收到取消请求也要保存对应记录。
            record["pending_export"] = bool(record.get("pending_export") and
                                            set(regions) - set(changes))
            save_record(root, record)
            updated[source] = record
            saved.extend((source, uid) for uid in changes)
        except CharacterCancelled:
            break
        except Exception as exc:
            failures.append({"source": source, "message": str(exc),
                             "conflict": isinstance(exc, FileExistsError)})
        finally:
            if image is not None:
                image.close()
    return {"review_save": True, "records": updated, "saved": saved, "failed": failures,
            "cancelled": cancelled(), "elapsed": time.perf_counter() - started}
