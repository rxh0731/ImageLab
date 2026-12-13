"""读取可选参考经文并给单字识别结果提供局部匹配候选。"""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import base64
import os
import re
import shutil
import subprocess
import unicodedata
import zipfile
import xml.etree.ElementTree as ET


_WORD_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_SUPPORTED = {".txt", ".doc", ".docx", ".docm", ".rtf"}


def _read_text(path: Path) -> str:
    """读取常见中文文本编码，并拒绝明显的二进制内容。"""
    data = path.read_bytes()
    for encoding in ("utf-8-sig", "utf-16", "gb18030"):
        try:
            text = data.decode(encoding)
        except UnicodeError:
            continue
        if text and text.count("\x00") > len(text) // 100:
            continue
        return text
    raise ValueError("无法识别文本编码，请另存为 UTF-8、Unicode 或 GB18030 编码的文本文件。")


def _read_docx(path: Path) -> str:
    """从 Word OpenXML 文档中按段落读取文字和表格内容。"""
    paragraphs = []
    try:
        with zipfile.ZipFile(path) as archive:
            names = ["word/document.xml"]
            names.extend(sorted(name for name in archive.namelist()
                                if re.fullmatch(r"word/(?:header|footer)\d+\.xml", name)))
            for name in names:
                if name not in archive.namelist():
                    continue
                root = ET.fromstring(archive.read(name))
                for paragraph in root.iter(_WORD_NS + "p"):
                    parts = []
                    for element in paragraph.iter():
                        if element.tag == _WORD_NS + "t":
                            parts.append(element.text or "")
                        elif element.tag == _WORD_NS + "tab":
                            parts.append("\t")
                        elif element.tag in (_WORD_NS + "br", _WORD_NS + "cr"):
                            parts.append("\n")
                    value = "".join(parts).strip()
                    if value:
                        paragraphs.append(value)
    except (OSError, zipfile.BadZipFile, ET.ParseError) as exc:
        raise ValueError(f"无法读取 Word 文档：{exc}") from exc
    return "\n".join(paragraphs)


def _read_word_document(path: Path) -> str:
    """通过只读、禁用宏的 Word 自动化读取旧版 DOC 和 RTF。"""
    executable = shutil.which("powershell.exe")
    if not executable:
        candidate = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "WindowsPowerShell" / "v1.0" / "powershell.exe"
        if candidate.is_file():
            executable = str(candidate)
    if not executable:
        raise ValueError("当前系统未找到 Windows PowerShell，无法读取此 Word 文档。请另存为 TXT 或 DOCX。")
    safe_path = str(path.resolve()).replace("'", "''")
    script = f"""
$ErrorActionPreference = 'Stop'
$word = $null
$document = $null
try {{
  $word = New-Object -ComObject Word.Application
  $word.Visible = $false
  $word.DisplayAlerts = 0
  $word.AutomationSecurity = 3
  $document = $word.Documents.Open('{safe_path}', $false, $true, $false, '', '', $false, '', '', 0, $false, $false, $false, $false, $true, $false)
  [Console]::OutputEncoding = New-Object System.Text.UTF8Encoding($false)
  [Console]::Write($document.Content.Text)
}} finally {{
  if ($document -ne $null) {{ $document.Close(0) }}
  if ($word -ne $null) {{ $word.Quit(0) }}
}}
"""
    encoded = base64.b64encode(script.encode("utf-16le")).decode("ascii")
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        result = subprocess.run([executable, "-NoLogo", "-NoProfile", "-NonInteractive", "-Sta",
                                 "-EncodedCommand", encoded], capture_output=True, text=True,
                                encoding="utf-8", errors="replace", timeout=120,
                                creationflags=flags, check=False)
    except subprocess.TimeoutExpired as exc:
        raise ValueError("读取 Word 文档超过两分钟，已停止读取。") from exc
    if result.returncode:
        detail = result.stderr.strip() or "Word 无法打开该文件。"
        raise ValueError(detail[-1200:])
    return result.stdout


def read_reference(path: Path) -> str:
    """读取 TXT、DOC、DOCX、DOCM 或 RTF 格式的参考文本。"""
    path = Path(path)
    if path.suffix.casefold() not in _SUPPORTED:
        raise ValueError("参考文本支持 TXT、DOC、DOCX、DOCM 和 RTF 格式。")
    if path.suffix.casefold() == ".txt":
        text = _read_text(path)
    elif path.suffix.casefold() == ".docx":
        text = _read_docx(path)
    else:
        text = _read_word_document(path)
    if not any(_is_cjk(char) for char in text):
        raise ValueError("所选文件中没有找到可用于匹配的中文内容。")
    return text


def _is_cjk(char: str) -> bool:
    value = ord(char)
    return (0x3400 <= value <= 0x4DBF or 0x4E00 <= value <= 0x9FFF
            or 0xF900 <= value <= 0xFAFF or 0x20000 <= value <= 0x323AF
            or value == 0x3007)


def _normalize(text: str) -> str:
    """保留汉字并统一 Unicode 规范形式，忽略标点和段落空白。"""
    return "".join(char for char in unicodedata.normalize("NFC", text) if _is_cjk(char))


REVIEW_STATES = {
    "same": ("一致", "#234337", "#9ce6bb"),
    "variant": ("异体", "#203f58", "#a4d7ff"),
    "simplified": ("简繁", "#392e51", "#dec3ff"),
    "suspect": ("疑似误识", "#503a24", "#ffcd91"),
    "unknown": ("待核对", "#353d48", "#dae1eb"),
    "confirmed": ("已人工核对", "#25433e", "#a5e4d6"),
}


@lru_cache(maxsize=1)
def _review_relations():
    """加载直接字形对应，不把一对多的简繁关系串联成等价关系。"""
    simplified = {}
    reverse = defaultdict(set)
    variants = {frozenset(pair) for pair in ("暗闇", "說説", "衆眾", "於扵", "處䖏")}
    with Path(__file__).with_name("unihan_reference_variants.txt").open(encoding="utf-8") as stream:
        for line in stream:
            if line.startswith("#") or not line.strip():
                continue
            kind, chars = line.rstrip("\n").split("\t")
            if kind == "异":
                variants.add(frozenset(chars))
            else:
                simplified[chars[0]] = set(chars[1:])
                for target in chars[1:]:
                    reverse[target].add(chars[0])
    return simplified, reverse, variants


def review_status(label, reference):
    """判断已经对齐的两个字之间的关系。"""
    if label == reference:
        return "same"
    if not label or label == "未识别":
        return "suspect"
    simplified, reverse, variants = _review_relations()
    if frozenset((label, reference)) in variants:
        return "variant"
    for short, full in ((label, reference), (reference, label)):
        forms = simplified.get(short, set()) - {short}
        if full in forms:
            return "simplified" if forms == {full} and reverse[full] - {full} == {short} else "unknown"
    return "suspect"


def group_reference_bands(cells):
    """沿用界面编号分列或分行，保留空框及每个字的原始位置。"""
    bands = {}
    for start, (code, label) in enumerate(cells):
        band = str(code).partition(".")[0]
        bands.setdefault(band, []).append((start, label))
    return tuple(tuple(band) for band in bands.values())


@dataclass(frozen=True)
class _BandHit:
    """一列在经文中的位置和识别证据。"""

    start: int
    length: int
    anchors: tuple[int, ...]
    differences: int

    @property
    def score(self):
        return len(self.anchors) * 3 - self.differences


class ReferenceMatcher:
    """将裁片内各列分别定位到经文，并联合审核相邻列的位置。"""

    _MAX_HITS = 64
    _BEAM_WIDTH = 48

    def __init__(self, text: str):
        self.text = _normalize(text)
        if len(self.text) < 3:
            raise ValueError("参考文本过短，至少需要三个汉字。")
        self._pairs = defaultdict(list)
        for start, char in enumerate(self.text):
            for distance in range(1, min(4, len(self.text) - start)):
                self._pairs[char, self.text[start + distance], distance].append(start)

    @staticmethod
    def _query(band):
        normalized = (_normalize(label) for _, label in band)
        return tuple(char if len(char) == 1 else "" for char in normalized)

    def _hit_at(self, query, start):
        if start < 0 or start + len(query) > len(self.text):
            return None
        anchors = tuple(i for i, char in enumerate(query) if char and char == self.text[start + i])
        return _BandHit(start, len(query), anchors, sum(map(bool, query)) - len(anchors))

    def _hits(self, query, windows=()):
        votes = Counter()
        for offset, char in enumerate(query):
            if not char:
                continue
            for distance in range(1, min(4, len(query) - offset)):
                positions = self._pairs.get((char, query[offset + distance], distance), ())
                if len(positions) <= 128:
                    votes.update(position - offset for position in positions)
                else:
                    for left, right in windows:
                        a = bisect_left(positions, left + offset)
                        b = bisect_right(positions, right + offset)
                        votes.update(position - offset for position in positions[a:b])
        known = sum(map(bool, query))
        hits = []
        for start, _ in votes.most_common(self._MAX_HITS):
            hit = self._hit_at(query, start)
            if hit and len(hit.anchors) >= max(2, (3 * known + 4) // 5):
                hits.append(hit)
        return hits

    @staticmethod
    def _anchor_windows(column, all_hits, gap_limit, column_length):
        """用其他列的明确锚点限缩高频词搜索范围。"""
        windows = []
        for i, hits in enumerate(all_hits):
            if i == column:
                continue
            distance = gap_limit * abs(i - column)
            for hit in hits:
                if len(hit.anchors) < 3:
                    continue
                if i < column:
                    left = hit.start + hit.length
                    windows.append((left, left + distance))
                else:
                    right = hit.start - column_length
                    windows.append((right - distance, right))
        merged = []
        for left, right in sorted(windows):
            if merged and left <= merged[-1][1] + 1:
                merged[-1] = merged[-1][0], max(right, merged[-1][1])
            else:
                merged.append((left, right))
        return merged

    def _layouts(self, queries):
        """只保留有限条同向且互不重叠的定位路径，允许跳过无法定位的列。"""
        paths = [(0, (), None, -1)]
        gap_limit = max(64, min(160, 3 * max(map(len, queries), default=0)))
        seed_hits = [self._hits(query) for query in queries]
        for column, (query, hits) in enumerate(zip(queries, seed_hits)):
            if not hits:
                windows = self._anchor_windows(column, seed_hits, gap_limit, len(query))
                if windows:
                    hits = self._hits(query, windows)
            next_paths = []
            for score, layout, prev, prev_column in paths:
                next_paths.append((score, (*layout, None), prev, prev_column))
                for hit in hits:
                    if prev:
                        gap = hit.start - prev.start - prev.length
                        if not 0 <= gap <= gap_limit * (column - prev_column):
                            continue
                    next_paths.append((score + hit.score, (*layout, hit), hit, column))
            paths = sorted(next_paths, key=lambda entry: -entry[0])[:self._BEAM_WIDTH]
        known = sum(bool(char) for query in queries for char in query)
        credible = []
        for score, layout, _, _ in paths:
            present = [hit for hit in layout if hit is not None]
            evidence = sum(len(hit.anchors) for hit in present)
            if len(queries) == 1:
                if evidence < 3 or 4 * evidence < 3 * known:
                    continue
            elif len(present) < 2 or evidence < 5 or 5 * evidence < 3 * known:
                continue
            # 至少三列独立对齐后，实际测得的等距关系可区分重复经文位置。
            credible.append((score + (3 if self._uniform_pitch(layout) else 0), layout))
        return sorted(credible, key=lambda entry: -entry[0])

    @staticmethod
    def _neighbor_support(layout, neighbor):
        """仅在两列以上都能在经文中直接接续时使用已有裁片作佐证。"""
        if len(layout) != len(neighbor):
            return 0
        before = after = 0
        for hit, other in zip(layout, neighbor):
            if hit is None or other is None:
                continue
            before += hit.start + hit.length == other.start
            after += other.start + other.length == hit.start
        return max(before, after)

    def _credible_layouts(self, queries, nearby):
        paths = self._layouts(queries)
        if not paths:
            return []
        close = [layout for score, layout in paths if paths[0][0] - score <= 2]
        if len(close) == 1 or not nearby:
            return close
        # 仅比较已经能独立定位的相邻记录；不按文件名推断拼接次序。
        if callable(nearby):
            nearby = nearby()
        neighbors = [layouts[0] for bands in nearby
                     if len(layouts := self._credible_layouts(tuple(map(self._query, bands)), ())) == 1]
        ranked = sorted(((sum(s for other in neighbors
                              if (s := self._neighbor_support(path, other)) >= 2), path)
                         for path in close), key=lambda entry: -entry[0])
        return [ranked[0][1]] if ranked[0][0] > ranked[1][0] else close

    @staticmethod
    def _uniform_pitch(layout, *, allow_partial=False):
        """由三个以上已知列定位结果推断列距，不预设每列字数。"""
        strong = [(i, hit) for i, hit in enumerate(layout) if hit and len(hit.anchors) >= 3]
        if len(strong) < 3:
            if (not allow_partial or len(strong) != 2
                    or any(len(hit.anchors) != hit.length for _, hit in strong)):
                return None
            # 两列完整对上时，仍须有第三列至少两个匹配字验证列距。
            if not any(hit and 2 <= len(hit.anchors) < 3 for hit in layout):
                return None
        i0, first = strong[0]
        i1, second = strong[1]
        pitch, remainder = divmod(second.start - first.start, i1 - i0)
        if remainder or any(hit.start != first.start + pitch * (i - i0)
                            for i, hit in enumerate(layout) if hit):
            return None
        return i0, first.start, pitch, strong[-1][0]

    def _project_missing(self, queries, layout):
        """有三列独立证据符合实测列距时，尝试定位夹在其中的弱证据列。"""
        spacing = None if all(layout) else self._uniform_pitch(layout, allow_partial=True)
        if not spacing:
            return {}
        i0, start, pitch, last = spacing
        return {i: hit for i in range(i0 + 1, last) if layout[i] is None
                and len(queries[i]) <= pitch
                and (hit := self._hit_at(queries[i], start + pitch * (i - i0)))
                and hit.anchors}

    def match_bands(self, bands, *, nearby=(), radius=7):
        """返回按原表格行定位的经文建议，绝不修改识别结果。"""
        queries = tuple(map(self._query, bands))
        layouts = self._credible_layouts(queries, nearby)
        if not layouts:
            return {}
        results = [self._suggestions(bands, queries, layout, radius) for layout in layouts]
        # 某列的经文位置不唯一时，其他列一致的候选仍可显示。
        return {row: candidate for row, candidate in results[0].items()
                if all(other.get(row, {}).get("position") == candidate["position"] for other in results[1:])}

    def review_bands(self, bands, *, nearby=(), radius=7):
        """为每个字返回明确的核对状态，包括无法可靠定位的字。"""
        queries = tuple(map(self._query, bands))
        layouts = self._credible_layouts(queries, nearby)
        results = [self._suggestions(bands, queries, layout, radius) for layout in layouts]
        projected = [self._project_missing(queries, layout) for layout in layouts]
        matched = {}
        for column, band in enumerate(bands):
            for offset, (row, label) in enumerate(band):
                result = {"status": "unknown", "reason": "经文位置不唯一或上下文不足。"}
                if layouts:
                    first = results[0].get(row)
                    if first and all(other.get(row, {}).get("position") == first["position"]
                                     for other in results[1:]):
                        state = review_status(label, first["character"])
                        result = {**first, "status": state}
                        if state == "unknown":
                            result["reason"] = "存在多个简繁对应，请据原图确认。"
                    else:
                        hits = [layout[column] or inferred.get(column)
                                for layout, inferred in zip(layouts, projected)]
                        hit = hits[0]
                        if hit and offset in hit.anchors and all(
                                other and other.start == hit.start for other in hits[1:]):
                            result = {"status": "same"}
                matched[row] = result
        return matched

    def _suggestions(self, bands, queries, layout, radius):
        projected = self._project_missing(queries, layout)
        candidates = {}
        for i, (band, query, located) in enumerate(zip(bands, queries, layout)):
            hit = located or projected.get(i)
            if hit is None:
                continue
            for offset, (row, _) in enumerate(band):
                position = hit.start + offset
                character = self.text[position]
                if character == query[offset]:
                    continue
                anchors = sum(abs(offset - anchor) <= radius for anchor in hit.anchors)
                if anchors < (1 if located is None else 2):
                    continue
                excerpt = self.text[max(0, position - radius):position + radius + 1]
                candidates[row] = {"character": character, "excerpt": excerpt, "anchors": anchors,
                                   "position": position}
        return candidates

    def match(self, labels: list[str], *, radius: int = 7) -> dict[int, dict]:
        """在没有分列信息时，按一个连续片段进行保守匹配。"""
        return self.match_bands((tuple(enumerate(labels)),), radius=radius)
