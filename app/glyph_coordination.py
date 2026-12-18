"""字形统一工作台：分页对照、直接变形和独立保存。"""
from collections import OrderedDict
from functools import lru_cache
from itertools import groupby
import sys

import numpy as np
from PIL import Image
from PySide6.QtCore import QCollator, QEvent, QLocale, QPoint, QPointF, QSignalBlocker, Qt
from PySide6.QtGui import QImage, QKeySequence, QShortcut
from PySide6.QtWidgets import (QApplication, QCheckBox, QDialog, QDialogButtonBox, QFrame,
    QHBoxLayout, QLabel, QLineEdit, QListWidget, QMessageBox, QPushButton, QScrollArea,
    QToolTip, QVBoxLayout, QWidget)

from .character_workspace import CharacterTask
from .glyph_canvas import GlyphCell, GlyphWall
from .layout_widgets import TaskProgressLine
from .library_render import coordination_quad, coordination_source, render_coordinated_glyph, valid_coordination_quad
from .widgets import NoWheelComboBox


def chunks(items):
    """按比较区能容纳的字形数量分页。"""
    size = GlyphWall.COLUMNS * GlyphWall.ROWS
    return [items[i:i + size] for i in range(0, len(items), size)]


def pinyin_sorted(glyphs):
    """用拼音排序，保留同字各写法的原始先后。"""
    if sys.platform != "win32":
        collator = QCollator(QLocale("zh_CN"))
        return sorted(glyphs, key=lambda glyph: (collator.sortKey(glyph.label), glyph.label))
    import ctypes as c
    mapping = c.WinDLL("kernel32", use_last_error=True).LCMapStringEx
    mapping.argtypes = [c.c_wchar_p, c.c_ulong, c.c_wchar_p, c.c_int, c.c_void_p, c.c_int,
                        c.c_void_p, c.c_void_p, c.c_ssize_t]
    mapping.restype = c.c_int

    @lru_cache(maxsize=8192)
    def key(text):
        length = mapping("zh-CN", 0x400, text, -1, None, 0, None, None, 0)
        if length:
            buffer = c.create_string_buffer(length)
            if mapping("zh-CN", 0x400, text, -1, buffer, length, None, None, 0):
                return buffer.raw
        return b"\xff" + text.encode("utf-8")

    return sorted(glyphs, key=lambda glyph: (key(glyph.label), glyph.label))


def pinyin_pages(glyphs):
    """将拼音顺序的字形按原有方式连续分页。"""
    return chunks(pinyin_sorted(glyphs))


def character_row_pages(glyphs):
    """同字各写法保持在同页，每个不同的字从新行开始。"""
    columns, rows = GlyphWall.COLUMNS, GlyphWall.ROWS
    pages, page = [], []
    for _, group in groupby(glyphs, key=lambda glyph: glyph.label):
        items = list(group)
        lines = [items[i:i + columns] for i in range(0, len(items), columns)]
        if page and len(page) + len(lines) > rows:
            pages.append(page)
            page = []
        page.extend(lines)
    if page:
        pages.append(page)
    return pages


class GlyphCoordinationStage(QWidget):
    """按原图或拼音浏览，缓存当页预览并在后台保存字形。"""

    def __init__(self, window):
        super().__init__(window)
        self.project = self.task = self.preview_worker = self.pending_preview = None
        self.records, self.drafts = {}, {}
        self.saved = set()
        self.past, self.future = [], []
        self.cache = OrderedDict()
        self.items, self.groups, self.all_pages = [], [], []
        self.row_pages = []
        self.cells, self.numbers, self.baselines = {}, {}, {}
        self.source_rows = []
        self.indices = [0, 0, 0]
        self.mode = 0
        self.current = None
        self.space = False
        self._wall_rows = GlyphWall.ROWS
        self._position_restore = None
        self.inventory_generation = self.preview_generation = 0
        self.grid_size = (600, 600)
        self.build_layout()
        self.shortcuts = []
        for sequence, action in ((QKeySequence.StandardKey.Undo, self.undo), ("Ctrl+Y", self.redo),
                                 ("Ctrl+Shift+Z", self.redo), (QKeySequence.StandardKey.Save, self.save_page)):
            shortcut = QShortcut(QKeySequence(sequence), self)
            shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            shortcut.activated.connect(action)
            self.shortcuts.append(shortcut)
        QApplication.instance().installEventFilter(self)

    @staticmethod
    def button(text, action, checkable=False):
        button = QPushButton(text, checkable=checkable)
        button.clicked.connect(action)
        return button

    def build_layout(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 3, 0, 0)
        root.setSpacing(7)
        body = QHBoxLayout()
        body.setSpacing(7)
        root.addLayout(body, 1)
        self.sidebar = QFrame(objectName="libraryCard")
        self.sidebar.setFixedWidth(220)
        left = QVBoxLayout(self.sidebar)
        self.source_button = self.button("按原图", lambda: self.switch_mode(0), checkable=True)
        self.all_button = self.button("全库拼音", lambda: self.switch_mode(1), checkable=True)
        left.addWidget(self.source_button)
        left.addWidget(self.all_button)
        self.pinyin_display = NoWheelComboBox()
        self.pinyin_display.addItems(["连续排列", "按文字分行"])
        self.pinyin_display.setAccessibleName("全库拼音显示方式")
        self.pinyin_display.currentIndexChanged.connect(self._pinyin_display_changed)
        left.addWidget(self.pinyin_display)
        self.list_title = QLabel("原图列表", objectName="libraryHeading")
        left.addWidget(self.list_title)
        self.list = QListWidget(objectName="pageList")
        self.list.setUniformItemSizes(True)
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.list.currentRowChanged.connect(self.list_changed)
        left.addWidget(self.list, 1)
        body.addWidget(self.sidebar)
        self.board = QFrame(objectName="libraryCard")
        right = QVBoxLayout(self.board)
        right.setContentsMargins(8, 8, 8, 8)
        right.setSpacing(7)
        right.addWidget(QLabel("字形对比", objectName="libraryHeading"))
        self.wall_scroll_hint = QLabel("拖动字形或手柄调整 · Ctrl＋Z 撤销 · Ctrl＋S 保存", objectName="muted")
        right.addWidget(self.wall_scroll_hint)
        self.operations = QFrame(objectName="libraryCard")
        self.operations.setFixedWidth(198)
        label_bar = QVBoxLayout(self.operations)
        label_bar.addWidget(QLabel("当前字形", objectName="libraryHeading"))
        name_row = QHBoxLayout()
        name_row.addWidget(QLabel("对应汉字"), 1)
        self.label_edit = QLineEdit(alignment=Qt.AlignmentFlag.AlignCenter)
        self.label_edit.setAccessibleName("当前字形对应汉字")
        self.label_edit.setToolTip("回车保存，Tab 保存并选中下一字，Esc 放弃本次输入")
        self.label_edit.setFixedWidth(66)
        self.label_edit.textChanged.connect(self._update_label_controls)
        self.label_edit.returnPressed.connect(self.save_label)
        name_row.addWidget(self.label_edit)
        label_bar.addLayout(name_row)
        self.label_save = self.button("保存文字", self.save_label)
        self.label_restore = self.button("恢复原识别文字", self.restore_label)
        label_bar.addWidget(self.label_save)
        label_bar.addWidget(self.label_restore)
        self.original_label = QLabel(objectName="muted", wordWrap=True)
        self.original_label.setTextFormat(Qt.TextFormat.PlainText)
        label_bar.addWidget(self.original_label)
        label_bar.addStretch(1)
        self.coordination_summary = QLabel(wordWrap=True)
        self.coordination_summary.setProperty("notice", "info")
        label_bar.addWidget(self.coordination_summary)
        self.wall = GlyphWall()
        self.wall_scroll = QScrollArea(widgetResizable=True)
        self.wall_scroll.setObjectName("glyphWall")
        self.wall_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.wall_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.wall_scroll.setWidget(self.wall)
        self.empty = QLabel("暂无可用单字", self.wall.inner, alignment=Qt.AlignmentFlag.AlignCenter,
                            objectName="muted")
        self.empty.hide()
        right.addWidget(self.wall_scroll, 1)
        self.help = self.button("⌨  全部快捷键", self.show_help)
        self.help.setAccessibleName("全部快捷键")
        hints = ("移动：拖框内；Shift 限水平或垂直", "缩放字形：拖角；Alt 以中心缩放",
            "拉伸：拖边柄；Shift 改为等比", "旋转：拖圆柄；Shift 按 15° 吸附",
            "斜切：Ctrl + 拖边柄", "透视：Ctrl + 拖角", "缩放选中字形：Ctrl + 滚轮",
            "平移比较区：空格 + 左键拖动", "撤销／重做：Ctrl + Z ／ Ctrl + Y", "保存本页：Ctrl + S")
        self.help.setToolTip("<b>字形调整</b><br>" + "<br>".join(hints))
        self.help.setToolTipDuration(20000)
        footer = QHBoxLayout()
        self.save = self.button("保存本页", self.save_page)
        self.save.setObjectName("glyphSave")
        self.batch = self.button("批量统一", self.start_batch)
        self.batch.setObjectName("glyphBatch")
        footer.addWidget(self.save)
        footer.addWidget(self.help)
        label_bar.addWidget(self.batch)
        footer.addStretch(1)
        self.prev = self.button("上一页", lambda: self.navigate(self.indices[self.mode]-1))
        self.next = self.button("下一页", lambda: self.navigate(self.indices[self.mode]+1))
        self.number = QLabel("0 / 0", alignment=Qt.AlignmentFlag.AlignCenter)
        self.number.setMinimumWidth(65)
        for widget in (self.prev, self.number, self.next):
            footer.addWidget(widget)
        right.addLayout(footer)
        body.addWidget(self.board, 1)
        body.addWidget(self.operations)
        self.cancel = self.button("取消任务", self.cancel_task)
        self.cancel.hide()
        self.progress = TaskProgressLine("", self.cancel)
        root.addWidget(self.progress)

    def show_help(self):
        QToolTip.showText(self.help.mapToGlobal(QPoint(0, self.help.height())),
                          self.help.toolTip(), self.help, self.help.rect(), 20000)

    def eventFilter(self, watched, event):
        kind = event.type()
        if watched is self.label_edit and kind == QEvent.Type.KeyPress and not self.task:
            if event.key() == Qt.Key.Key_Escape:
                self._show_label()
                return True
            if event.key() == Qt.Key.Key_Tab and event.modifiers() == Qt.KeyboardModifier.NoModifier:
                self._save_label_and_advance()
                return True
        if self.isVisible() and kind in (QEvent.Type.KeyPress, QEvent.Type.KeyRelease, QEvent.Type.ShortcutOverride):
            if event.key() == Qt.Key.Key_Space and not self.task and QApplication.activeModalWidget() is None:
                focus = QApplication.focusWidget()
                pos = self.wall.mapFromGlobal(self.cursor().pos())
                if self.space or (isinstance(focus, GlyphCell) and focus.stage is self) or self.wall.rect().contains(pos):
                    if kind == QEvent.Type.ShortcutOverride:
                        event.accept()
                    elif not event.isAutoRepeat():
                        self.set_space(kind == QEvent.Type.KeyPress)
                    return True
        elif self.space and kind in (QEvent.Type.WindowDeactivate, QEvent.Type.ApplicationDeactivate):
            self.set_space(False)
        return super().eventFilter(watched, event)

    def set_space(self, active):
        self.space = active
        for cell in self.cells.values():
            if active:
                cell.setCursor(Qt.CursorShape.OpenHandCursor)
            else:
                cell.unsetCursor()

    def hideEvent(self, event):
        self.set_space(False)
        super().hideEvent(event)

    def load(self, project):
        self.project = project
        self.inventory_generation += 1
        self.grid_size = project.spec["width"], project.spec["height"]
        self.items, self.groups, self.all_pages, self.row_pages, self.source_rows = [], [], [], [], []
        for mapping in (self.records, self.saved, self.drafts, self.cache, self.baselines, self.past, self.future):
            mapping.clear()
        self.indices, self.mode, self.current = [0, 0, 0], 0, None
        restore = self._position_restore or {}
        from .workspace_position import position_index
        self.mode = position_index(restore.get("mode"), 3)
        self.update_list()
        self.show_page()

        def run(task):
            issues = []
            task.report(0,"正在查找已提取字形")
            excluded = project.duplicate_excluded_uids()
            glyphs = [glyph for glyph in project.glyphs(issues) if glyph.uid not in excluded]
            origins = {path.stem:path.name for path in project.originals}
            grouped, numbers, records = {}, {}, {}
            for i, glyph in enumerate(glyphs):
                if i%32==0:
                    task.report(round(i*95/max(1,len(glyphs))),"正在读取字形状态")
                group = grouped.setdefault(glyph.page,[])
                group.append(glyph)
                numbers[glyph.uid] = glyph.sequence or len(group)
                try:
                    record = project.coordinate_record(glyph)
                    if record and project.coordinated_path(glyph,record):
                        records[glyph.uid] = record
                except (ValueError,OSError,KeyError,TypeError):
                    issues.append(f"{glyph.path.name} · 统一记录不可用")
            groups = [(origins.get(group[0].path.parent.name,name),chunks(group)) for name,group in grouped.items()]
            ordered = pinyin_sorted(glyphs)
            return glyphs, records, groups, chunks(ordered), character_row_pages(ordered), numbers, issues

        self.start_task(run,self.loaded,cancellable=False)

    def loaded(self, result):
        self.items,self.records,groups,self.all_pages,self.row_pages,self.numbers,issues = result
        self.saved = set(self.records)
        for row,(name,pages) in enumerate(groups):
            self.source_rows.append((name,len(self.groups)))
            self.groups.extend((row, items) for items in pages)
        self.update_list()
        self.show_page()
        self._restore_position_after_load()
        if issues:
            self.state(f"{len(issues)} 项需要核对 · {issues[0]}")

    def set_position_restore(self, state):
        self._position_restore = state if isinstance(state, dict) else None

    def capture_position(self):
        current_uid = self.current.uid if self.current else ""
        return {"mode": self.mode, "page": self.indices[self.mode], "selected": current_uid,
                "list": self.list.currentRow(), "scroll": self.wall_scroll.verticalScrollBar().value(),
                "pan": [float(self.wall.pan.x()), float(self.wall.pan.y())]}

    def _restore_position_after_load(self):
        from .workspace_position import position_index, restore_scroll
        state, self._position_restore = self._position_restore, None
        if not state:
            return
        mode = position_index(state.get("mode"), 3)
        self.mode = mode
        self._sync_mode_controls()
        self.update_list()
        pages = self.pages()
        if pages:
            self.indices[mode] = position_index(state.get("page"), len(pages))
            self.show_page()
        selected = state.get("selected")
        if selected:
            self._select_in_mode(selected)
        pan = state.get("pan", [0, 0])
        from .workspace_position import decode_view
        position = decode_view({"zoom": 1, "pan": pan})
        if position:
            self.wall.set_pan(position[1])
        restore_scroll(self.wall_scroll, state.get("scroll", 0))

    def pages(self):
        return (self.groups, self.all_pages, self.row_pages)[self.mode]

    def shown(self):
        pages = self.pages()
        if not pages:
            return []
        page = pages[self.indices[self.mode]]
        if self.mode == 2:
            return [glyph for line in page for glyph in line]
        return page if self.mode else page[1]

    def _first_glyph(self, index):
        page = self.pages()[index]
        if self.mode == 2:
            return page[0][0]
        return page[0] if self.mode else page[1][0]

    def update_list(self):
        with QSignalBlocker(self.list):
            self.list.clear()
            if self.mode == 2:
                self.list_title.setText("按文字分行")
                self.list.addItems(["、".join(dict.fromkeys(line[0].label for line in page))
                                    for page in self.row_pages])
            elif self.mode:
                self.list_title.setText("拼音分页")
                self.list.addItems([f"第 {i+1} 页 · {a[0].label} 至 {a[-1].label}" for i,a in enumerate(self.all_pages)])
            else:
                self.list_title.setText("原图列表")
                self.list.addItems([name for name,_ in self.source_rows])
            for i in range(self.list.count()):
                item = self.list.item(i)
                item.setToolTip(item.text())

    def list_changed(self, row):
        if row >= 0:
            self.navigate(row if self.mode else self.source_rows[row][1])

    def switch_mode(self, mode):
        target_mode = 1 + self.pinyin_display.currentIndex() if mode else 0
        if self.task or not self._resolve_label():
            self._sync_mode_controls()
            return
        self.mode = target_mode
        self.update_list()
        self.show_page()

    def _pinyin_display_changed(self, *_):
        if self.mode:
            self.switch_mode(1)

    def _sync_mode_controls(self):
        self.source_button.setChecked(not self.mode)
        self.all_button.setChecked(bool(self.mode))
        self.pinyin_display.setVisible(bool(self.mode))
        if self.mode:
            with QSignalBlocker(self.pinyin_display):
                self.pinyin_display.setCurrentIndex(self.mode - 1)

    def navigate(self, index):
        if self.task:
            return
        if 0 <= index < len(self.pages()):
            anchor = self._first_glyph(index)
            if self._resolve_label():
                self.indices[self.mode] = self._page_for(anchor.uid, self.mode, index)
                self.show_page()
                return
        if self.pages():
            with QSignalBlocker(self.list):
                current = self.indices[self.mode]
                self.list.setCurrentRow(current if self.mode else self.groups[current][0])

    def _page_for(self, uid, mode, fallback):
        if mode == 0:
            pages = (page for _, page in self.groups)
        elif mode == 1:
            pages = iter(self.all_pages)
        else:
            pages = ((glyph for line in page for glyph in line) for page in self.row_pages)
        return next((i for i, page in enumerate(pages) if any(g.uid == uid for g in page)), fallback)

    def show_page(self):
        self.preview_generation += 1
        self.wall.set_pan(QPointF())
        self.wall_scroll.verticalScrollBar().setValue(0)
        for cell in self.cells.values():
            self.wall.grid.removeWidget(cell)
            cell.hide()
            cell.deleteLater()
        self.cells.clear()
        shown = self.shown()
        if shown:
            self.wall.grid.removeWidget(self.empty)
        elif self.wall.grid.indexOf(self.empty) < 0:
            self.wall.grid.addWidget(self.empty, 0, 0, self.wall.ROWS, self.wall.COLUMNS)
        self.empty.setVisible(not shown)
        self.current = self.current if self.current in shown else (shown[0] if shown else None)
        lines = (self.row_pages[self.indices[2]] if self.mode == 2 and shown else
                 [shown[i:i + self.wall.COLUMNS] for i in range(0, len(shown), self.wall.COLUMNS)])
        rows = max(self.wall.ROWS, len(lines))
        for row in range(max(rows, self._wall_rows)):
            self.wall.grid.setRowStretch(row, int(row < rows))
        self._wall_rows = rows
        minimum_height = GlyphCell.MINIMUM_SIZE[1] if rows == self.wall.ROWS else 132
        self.wall.setMinimumHeight(rows * minimum_height + (rows - 1) * self.wall.grid.spacing())
        for row, line in enumerate(lines):
            for column, glyph in enumerate(line):
                cell = self.cells[glyph.uid] = GlyphCell(self, glyph)
                self.wall.grid.addWidget(cell, row, column)
        self._sync_mode_controls()
        index = self.indices[self.mode]
        row = index if self.mode or not shown else self.groups[index][0]
        with QSignalBlocker(self.list):
            self.list.setCurrentRow(row if shown else -1)
        self.number.setText(f"{index+1 if shown else 0} / {len(self.pages())}")
        self._show_label()
        self.set_space(self.space)
        self.state()
        self.request_previews(shown)

    def request_previews(self, shown):
        pending = []
        for glyph in shown:
            if glyph.uid in self.cache:
                self.cells[glyph.uid].image = self.cache[glyph.uid][0]
                self.cache.move_to_end(glyph.uid)
            else:
                pending.append(glyph)
        self.trim_preview_cache()
        self.pending_preview = (self.inventory_generation, self.preview_generation, pending) if pending else None
        if self.preview_worker:
            self.preview_worker.requestInterruption()
        elif self.pending_preview:
            self.start_preview()

    def start_preview(self):
        inventory, generation, pending = self.pending_preview
        self.pending_preview = None

        def run(worker):
            results = []
            for glyph in pending:
                if worker.isInterruptionRequested():
                    break
                try:
                    with coordination_source(glyph.path) as source:
                        size = source.size
                        source.thumbnail((560, 560), Image.Resampling.LANCZOS)
                        results.append((glyph.uid, source.toqimage(), size, ""))
                except (OSError, ValueError) as exc:
                    results.append((glyph.uid, QImage(), None, str(exc)))
            return inventory, generation, results

        worker = self.preview_worker = CharacterTask(run, self)
        worker.completed.connect(self.previews_loaded)
        worker.failed.connect(self.preview_failed)
        worker.finished.connect(self.preview_finished)
        worker.finished.connect(worker.deleteLater)
        worker.start()

    def previews_loaded(self, result):
        inventory, generation, results = result
        if inventory != self.inventory_generation:
            return
        for uid, image, size, error in results:
            if not error:
                self.cache[uid] = image, size
                self.cache.move_to_end(uid)
            if generation == self.preview_generation and (cell := self.cells.get(uid)):
                cell.image, cell.error = image, error
                if error:
                    cell.setToolTip(error)
                cell.update()
        self.trim_preview_cache()

    def trim_preview_cache(self):
        """保留当前页绘制所需的图片和尺寸，只回收离开页面的预览。"""
        limit = max(60, len(self.cells))
        for uid in list(self.cache):
            if len(self.cache) <= limit:
                break
            if uid not in self.cells:
                del self.cache[uid]

    def preview_failed(self, error):
        if not self.task:
            self.state(f"无法载入字形预览：{error}")

    def preview_finished(self):
        self.preview_worker = None
        if self.pending_preview:
            self.start_preview()

    def select(self, glyph):
        if self.task:
            return False
        if self.current and self.current.uid == glyph.uid:
            return True
        cell = self.cells.get(glyph.uid)
        if not self._resolve_label():
            return False
        if self.cells.get(glyph.uid) is not cell or cell is None:
            self._select_in_mode(glyph.uid)
            return False
        self._set_current(cell.glyph)
        return True

    def _set_current(self, glyph):
        old, self.current = self.current, glyph
        if old and old.uid in self.cells:
            self.cells[old.uid].update()
        self.cells[glyph.uid].update()
        self._show_label()

    def _select_in_mode(self, uid):
        page = self._page_for(uid, self.mode, None)
        if page is None:
            return
        if self.indices[self.mode] != page or uid not in self.cells:
            self.indices[self.mode] = page
            self.show_page()
        self._set_current(self.cells[uid].glyph)
        self.wall_scroll.ensureWidgetVisible(self.cells[uid], 0, 0)

    def _show_label(self):
        glyph = self.current
        with QSignalBlocker(self.label_edit):
            self.label_edit.setText(glyph.label if glyph else "")
        original = glyph.original_label if glyph else None
        self.original_label.setText(f"原识别文字：{original or '未识别'}" if original is not None else "")
        self._update_label_controls()

    def _label_dirty(self):
        return self.current is not None and self.label_edit.text().strip() != self.current.label

    def _update_label_controls(self, *_):
        available = self.current is not None and not self.task
        self.label_edit.setEnabled(available)
        self.label_save.setEnabled(available and self._label_dirty())
        self.label_restore.setEnabled(available and self.current.original_label is not None)
        self.save.setEnabled(not self.task and (self._label_dirty() or any(g.uid in self.drafts for g in self.shown())))

    def save_label(self):
        if not self._label_dirty():
            return True
        return self._save_label(self.label_edit.text())

    def restore_label(self):
        if self.current is not None and self.current.original_label is not None:
            self._save_label(self.current.original_label)

    def _save_label(self, label):
        if self.task or self.dragging() or not self.current:
            return False
        try:
            glyph = self.project.save_glyph_label(self.current, label)
        except (ValueError, OSError) as exc:
            from .desktop import show_message
            show_message(self, QMessageBox.Icon.Warning, "无法保存文字", str(exc))
            self.label_edit.setFocus()
            self.label_edit.selectAll()
            return False
        uid = glyph.uid
        self.items = [glyph if item.uid == uid else item for item in self.items]
        source_page = self._page_for(uid, 0, None)
        if source_page is not None:
            row, items = self.groups[source_page]
            self.groups[source_page] = (row, [glyph if item.uid == uid else item for item in items])
        ordered = pinyin_sorted(self.items)
        self.all_pages, self.row_pages = chunks(ordered), character_row_pages(ordered)
        self.current = glyph
        if self.mode:
            self.indices[self.mode] = self._page_for(uid, self.mode, 0)
            self.update_list()
            self.show_page()
            self.wall_scroll.ensureWidgetVisible(self.cells[uid], 0, 0)
        else:
            cell = self.cells[uid]
            cell.set_glyph(glyph)
            self._show_label()
        self.state("文字校正已保存")
        return True

    def _resolve_label(self):
        if not self._label_dirty():
            return True
        dialog = QMessageBox(self)
        dialog.setIcon(QMessageBox.Icon.Question)
        dialog.setWindowTitle("文字尚未保存")
        dialog.setText("当前字形的对应汉字已修改，是否保存？")
        save = dialog.addButton("保存", QMessageBox.ButtonRole.AcceptRole)
        discard = dialog.addButton("丢弃", QMessageBox.ButtonRole.DestructiveRole)
        cancel = dialog.addButton("取消", QMessageBox.ButtonRole.RejectRole)
        dialog.setDefaultButton(save)
        dialog.setEscapeButton(cancel)
        dialog.exec()
        clicked = dialog.clickedButton()
        if clicked is save:
            return self.save_label()
        if clicked is discard:
            self._show_label()
            return True
        return False

    def _save_label_and_advance(self):
        if not self.current:
            return
        shown = self.shown()
        position = next(i for i, glyph in enumerate(shown) if glyph.uid == self.current.uid)
        if position + 1 < len(shown):
            target = shown[position + 1]
        else:
            index = self.indices[self.mode] + 1
            target = self._first_glyph(index) if index < len(self.pages()) else None
        if self.save_label() and target:
            self._select_in_mode(target.uid)
        self.label_edit.selectAll()

    def base_quad(self, glyph):
        entry = self.cache.get(glyph.uid)
        if not entry:
            return None
        record = self.records.get(glyph.uid, {})
        try:
            quad = coordination_quad(entry[1], record.get("grid", self.grid_size), glyph.margin, record.get("transform"))
            if valid_coordination_quad(quad):
                return quad
        except (TypeError, ValueError, KeyError):
            pass
        return coordination_quad(entry[1], self.grid_size, glyph.margin)

    def quad(self, glyph):
        draft = self.drafts.get(glyph.uid)
        if draft:
            return np.asarray(draft["quad"]) * self.grid_size
        return self.base_quad(glyph)

    def commit(self, glyph, points):
        old = self.quad(glyph)
        if old is None or not valid_coordination_quad(points) or np.allclose(points, old):
            return
        uid = glyph.uid
        if uid not in self.baselines:
            self.baselines[uid] = self.base_quad(glyph) / self.grid_size
        self.past.append((uid, {"quad": (old/self.grid_size).tolist()}, {"quad": (points/self.grid_size).tolist()}))
        self.future.clear()
        self.apply_edit(uid, self.past[-1][2])

    def apply_edit(self, uid, transform):
        if np.allclose(self.baselines[uid], transform["quad"]):
            self.drafts.pop(uid, None)
        else:
            self.drafts[uid] = transform
        if uid in self.cells:
            self.cells[uid].update()
            if not self._label_dirty():
                self._set_current(self.cells[uid].glyph)
        self.state()

    def dragging(self):
        return any(cell.drag for cell in self.cells.values())

    def undo(self):
        if self.past and not self.task and not self.dragging():
            edit = self.past.pop()
            self.future.append(edit)
            self.apply_edit(edit[0], edit[1])

    def redo(self):
        if self.future and not self.task and not self.dragging():
            edit = self.future.pop()
            self.past.append(edit)
            self.apply_edit(edit[0], edit[2])

    def wheel_scale(self, delta):
        if not self.current or self.task or self.dragging() or (quad := self.quad(self.current)) is None:
            return
        center = quad.mean(axis=0)
        points = center + (quad-center)*(1.06**max(-4,min(4,delta/120)))
        if (np.abs(points) <= np.array(self.grid_size)*5).all():
            self.commit(self.current, points)

    def glyph_status(self, glyph):
        if glyph.uid in self.drafts:
            return "未保存", "#ffcd8a"
        return ("已统一", "#8ed5ae") if glyph.uid in self.saved else ("待统一", "#b8c1cb")

    def state(self, message=""):
        busy = bool(self.task)
        self.board.setEnabled(not busy)
        self.sidebar.setEnabled(not busy)
        self.operations.setEnabled(not busy)
        self._update_label_controls()
        self.batch.setEnabled(not busy and bool(self.items))
        index = self.indices[self.mode]
        self.prev.setEnabled(not busy and index > 0)
        self.next.setEnabled(not busy and index+1 < len(self.pages()))
        if not busy:
            status = f"已统一 {len(self.saved)} / {len(self.items)} 个字形"
            if self.drafts:
                status += f" · {len(self.drafts)} 个字形有未保存的调整"
            self.coordination_summary.setText(status)
            self.progress.message.setText(message or status)

    def start_task(self, run, done, cancellable=True):
        self.set_space(False)
        worker = self.task = CharacterTask(run, self)
        self.progress.bar.setValue(0)
        self.progress.bar.show()
        self.cancel.setEnabled(True)
        self.cancel.setVisible(cancellable)
        self.state()

        def report(value, message):
            self.progress.bar.setValue(value)
            self.progress.message.setText(message)

        def finished(result=None, error=None):
            worker.wait()
            self.task = None
            self.progress.bar.hide()
            self.cancel.hide()
            if error is not None:
                self.state(f"任务失败：{error}")
            else:
                done(result)

        worker.progress.connect(report, Qt.ConnectionType.QueuedConnection)
        worker.completed.connect(finished, Qt.ConnectionType.QueuedConnection)
        worker.failed.connect(lambda error: finished(error=error), Qt.ConnectionType.QueuedConnection)
        worker.finished.connect(worker.deleteLater)
        worker.start()

    def cancel_task(self):
        if self.task:
            self.task.requestInterruption()
            self.cancel.setEnabled(False)

    def save_page(self):
        uids = {glyph.uid for glyph in self.shown()}
        if self.save_label():
            self.save_items([(g, self.drafts[g.uid]) for g in self.items
                             if g.uid in uids and g.uid in self.drafts], False)

    def batch_targets(self, preserve=True):
        return [(g, {"layout": 2}) for g in self.items if g.uid not in self.drafts and (not preserve or g.uid not in self.saved)]

    def start_batch(self):
        if self.task or not self.items or self.dragging() or not self._resolve_label():
            return
        dialog = QDialog(self)
        dialog.setWindowTitle("批量统一")
        layout = QVBoxLayout(dialog)
        preserve = QCheckBox("保留已保存字形", checked=True)
        count = QLabel()
        layout.addWidget(preserve)
        layout.addWidget(count)
        layout.addWidget(QLabel("跳过有未保存调整的字形。"))
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        start = buttons.button(QDialogButtonBox.StandardButton.Ok)
        start.setText("开始统一")
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("取消")
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)

        def update(*_):
            size = len(self.batch_targets(preserve.isChecked()))
            count.setText(f"本次将统一 {size} 个字形。")
            start.setEnabled(bool(size))

        preserve.toggled.connect(update)
        update()
        if dialog.exec():
            self.save_items(self.batch_targets(preserve.isChecked()), True)
        dialog.deleteLater()

    def save_items(self, items, batch):
        if self.task or not items or self.dragging():
            return
        project, grid = self.project, self.grid_size

        def run(worker):
            completed, errors = {}, []
            for i,(glyph, transform) in enumerate(items):
                if worker.isInterruptionRequested():
                    break
                worker.progress.emit(round(i*100/len(items)),f"正在{'统一' if batch else '保存'} {i+1}/{len(items)} · {glyph.label}")
                try:
                    with render_coordinated_glyph(glyph.path,grid,transform,glyph.margin) as image:
                        if worker.isInterruptionRequested():
                            break
                        project.save_coordinated(glyph,image,transform,grid)
                    completed[glyph.uid] = {"transform":transform,"grid":list(grid)}
                except (OSError,ValueError) as exc:
                    errors.append(f"{glyph.path.name} · {exc}")
            return completed,errors,worker.isInterruptionRequested()

        def done(result):
            completed, errors, stopped = result
            self.records.update(completed)
            self.saved.update(completed)
            for uid, record in completed.items():
                self.drafts.pop(uid,None)
                if "quad" in record["transform"]:
                    self.baselines[uid] = np.asarray(record["transform"]["quad"])
                else:
                    self.baselines.pop(uid,None)
                if uid in self.cells:
                    self.cells[uid].update()
            if batch:
                self.past[:] = [edit for edit in self.past if edit[0] not in completed]
                self.future[:] = [edit for edit in self.future if edit[0] not in completed]
            message = f"{'已停止' if stopped else '批量统一完成' if batch else '本页保存完成'} · 已保存 {len(completed)} 字"
            if errors:
                message += f" · 失败 {len(errors)} 字 · {errors[0]}"
            self.state(message)

        self.start_task(run,done)

    def can_leave(self):
        if self.task or not self._resolve_label():
            return False
        if not self.drafts:
            return True
        from .desktop import ask_message
        if not ask_message(self, "字形尚未保存", f"还有 {len(self.drafts)} 个字形未保存，是否丢弃？", "丢弃", "继续编辑"):
            return False
        self.drafts.clear()
        self.past.clear()
        self.future.clear()
        return True
