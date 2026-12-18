"""字库导出工作台，按页预览字形并确认实际输出清单。"""
from collections import OrderedDict
from pathlib import Path

from PIL import Image
from PySide6.QtCore import (QAbstractTableModel, QCollator, QEvent, QLocale, QModelIndex, QSignalBlocker,
                            QSize, QTimer, Qt, QUrl, Signal, Slot)
from PySide6.QtGui import QDesktopServices, QIcon, QPixmap
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QFormLayout, QHBoxLayout, QHeaderView,
    QLabel, QLineEdit, QListWidget, QListWidgetItem, QSizePolicy, QStackedWidget, QTableView, QVBoxLayout, QWidget)

from .character_workspace import CharacterTask
from .exporting import read_text_image
from .layout_widgets import PageControls, TaskProgressLine
from .library_project import write_json
from .library_render import (ExportNaming, TRANSFORM, export_relative_path, plan_library_export,
                             publish_library_export, render_glyph)
from .library_ui import button, card, heading
from .widgets import NoWheelComboBox


class ExportThumbnailTask(CharacterTask):
    """分批发送缩略图，不等待整页完成。"""

    thumbnails_ready = Signal(object)


class ExportPlanModel(QAbstractTableModel):
    """按需显示相对路径、来源和冲突，避免为每个文件创建控件。"""

    def __init__(self, parent):
        super().__init__(parent)
        self.entries = []
        self.collisions = {}

    def replace(self, entries, collisions):
        self.beginResetModel()
        self.entries, self.collisions = entries, collisions
        self.endResetModel()

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.entries)

    def columnCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else 3

    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):
        if orientation == Qt.Orientation.Horizontal and role == Qt.ItemDataRole.DisplayRole:
            return ("目标相对路径", "字形来源", "检查结果")[section]
        return super().headerData(section, orientation, role)

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if not index.isValid() or role not in (Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.ToolTipRole):
            return None
        entry = self.entries[index.row()]
        relative = str(entry.relative)
        collision = self.collisions.get(relative.casefold())
        state = "批内重名" if collision else "目标已有文件" if entry.existing else "可导出"
        if role == Qt.ItemDataRole.ToolTipRole and index.column() == 2 and collision:
            return "批内重名：\n" + "\n".join(collision)
        return (relative, "统一字形" if entry.expected_canvas else "提取字形", state)[index.column()]


class LibraryExportStage(QWidget):
    """浏览、选择和导出当前字库的字形。"""

    def __init__(self, window):
        super().__init__(window)
        self.project = self.task = self.preview_worker = self.pending_preview = None
        self.items, self.issues, self.filtered, self.eligible = [], [], [], []
        self.coordinated = {}
        self.checked = set()
        self.preview_cache = OrderedDict()
        self.page_items = {}
        self.page = 0
        self.generation = 0
        self._preview_keys = set()
        self._prefetching = False
        self._next_thumbnails = []
        self._position_restore = None
        self._prefetch_timer = QTimer(self, singleShot=True, interval=140)
        self._prefetch_timer.timeout.connect(self._prefetch_next)
        self.plan = None
        self.last_directory = None
        self._build_ui()

    @staticmethod
    def _combo(entries):
        control = NoWheelComboBox()
        for text, value in entries:
            control.addItem(text, value)
        return control

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        body = QHBoxLayout()
        body.setSpacing(8)
        self.settings_panel, controls = card()
        self.settings_panel.setFixedWidth(294)
        controls.addWidget(heading("导出设置"))
        self.destination = QLineEdit()
        self.destination.setPlaceholderText("输入或选择导出目录")
        self.destination.setAccessibleName("导出目录")
        controls.addWidget(QLabel("导出目录"))
        row = QHBoxLayout()
        row.addWidget(self.destination, 1)
        row.addWidget(button("选择目录", self.choose_destination))
        controls.addLayout(row)
        self.source = self._combo((
            ("统一优先，缺少时用提取", "mixed"), ("仅统一字形", "coordinated"), ("仅提取字形", "extracted")))
        self.layout_choice = self._combo((
            ("按原图归类", "page"), ("全部放在同一目录", "flat"), ("按文字名归类", "character")))
        self.naming_choice = self._combo((("保持现有文件名", False), ("按自定义规则", True)))
        form = QFormLayout()
        form.addRow("字形来源", self.source)
        form.addRow("目录结构", self.layout_choice)
        form.addRow("文件名", self.naming_choice)
        controls.addLayout(form)

        self.rule = QWidget()
        rules = QFormLayout(self.rule)
        rules.setContentsMargins(0, 0, 0, 0)
        options = (("空", "empty"), ("字", "character"), ("所属图片", "page"),
                   ("序号", "sequence"), ("指定文字", "literal"))
        self.fields = []
        for index, value in enumerate(("character", "page", "sequence", "empty"), 1):
            control = self._combo(options)
            control.setCurrentIndex(control.findData(value))
            control.currentIndexChanged.connect(self._update_summary)
            self.fields.append(control)
            rules.addRow(f"字段 {index}", control)
        self.separator = QLineEdit("-")
        self.literal = QLineEdit()
        rules.addRow("分隔符", self.separator)
        rules.addRow("指定文字", self.literal)
        controls.addWidget(self.rule)
        self.rule.hide()

        controls.addWidget(heading("导出范围"))
        self.scope = self._combo((("全部可用字形", "all"), ("当前筛选结果", "filtered"), ("已勾选字形", "checked")))
        controls.addWidget(self.scope)
        self.confirmed_only = QCheckBox("仅包含已确认字形")
        controls.addWidget(self.confirmed_only)
        self.counts = QLabel(wordWrap=True)
        controls.addWidget(self.counts)
        self.spec_label = QLabel(objectName="muted", wordWrap=True)
        controls.addWidget(self.spec_label)
        controls.addStretch(1)
        body.addWidget(self.settings_panel)

        self.views = QStackedWidget()
        self.browser, view = card()
        browser_top = QHBoxLayout()
        browser_top.addWidget(heading("字形浏览"))
        browser_top.addStretch(1)
        browser_top.addWidget(QLabel("缩略图"))
        self.density = self._combo((("紧凑", 72), ("标准", 96)))
        browser_top.addWidget(self.density)
        view.addLayout(browser_top)
        self.filters = QWidget()
        filters = QHBoxLayout(self.filters)
        filters.setContentsMargins(0, 0, 0, 0)
        self.search = QLineEdit()
        self.search.setPlaceholderText("输入文字或文件名")
        self.search.setAccessibleName("查找字形")
        self.page_filter = self._combo((("全部原图", None),))
        self.page_filter.setMaximumWidth(220)
        self.type_filter = self._combo((("全部来源", None), ("统一字形", True), ("提取字形", False)))
        self.sort = self._combo((("按原图和序号", False), ("按文字名", True)))
        filters.addWidget(self.search, 1)
        for control in (self.page_filter, self.type_filter, self.sort):
            filters.addWidget(control)
        view.addWidget(self.filters)
        selection = QHBoxLayout()
        self.check_page = QCheckBox("勾选本页")
        self.check_page.clicked.connect(self._check_current_page)
        self.checked_label = QLabel(objectName="muted")
        selection.addWidget(self.check_page)
        selection.addWidget(self.checked_label)
        selection.addStretch(1)
        self.clear_checks = button("清空勾选", self._clear_checked)
        selection.addWidget(self.clear_checks)
        view.addLayout(selection)
        self.grid = QListWidget()
        self.grid.setObjectName("glyphBrowser")
        self.grid.setViewMode(QListWidget.ViewMode.IconMode)
        self.grid.setMovement(QListWidget.Movement.Static)
        self.grid.setResizeMode(QListWidget.ResizeMode.Adjust)
        self.grid.setUniformItemSizes(True)
        self.grid.setWordWrap(False)
        self.grid.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.grid.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.grid.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.grid.setTextElideMode(Qt.TextElideMode.ElideRight)
        self.grid.itemChanged.connect(self._check_item)
        self.grid.setMinimumSize(350, 192)
        self.resize_timer = QTimer(self, singleShot=True, interval=45)
        self.resize_timer.timeout.connect(self._refresh_page)
        self.grid.viewport().installEventFilter(self)
        view.addWidget(self.grid, 1)
        self.navigation = PageControls(self._change_page)
        view.addWidget(self.navigation)
        self.views.addWidget(self.browser)

        self.plan_view, plan_layout = card()
        row = QHBoxLayout()
        row.addWidget(heading("导出清单"), 1)
        row.addWidget(button("返回设置", self._return_to_browser))
        plan_layout.addLayout(row)
        self.plan_summary = QLabel(wordWrap=True)
        plan_layout.addWidget(self.plan_summary)
        self.plan_model = ExportPlanModel(self)
        self.plan_table = QTableView()
        self.plan_table.setModel(self.plan_model)
        self.plan_table.verticalHeader().hide()
        self.plan_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.plan_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for column in (1, 2):
            self.plan_table.horizontalHeader().setSectionResizeMode(column, QHeaderView.ResizeMode.ResizeToContents)
        plan_layout.addWidget(self.plan_table, 1)
        row = QHBoxLayout()
        row.addWidget(QLabel("目标已有同名文件时"))
        self.conflict = self._combo((("跳过已有文件", "skip"), ("覆盖已有文件", "overwrite")))
        row.addWidget(self.conflict)
        row.addStretch(1)
        self.publish = button("开始导出", self._publish, True)
        row.addWidget(self.publish)
        plan_layout.addLayout(row)
        self.views.addWidget(self.plan_view)
        body.addWidget(self.views, 1)
        root.addLayout(body, 1)

        self.preview_panel, preview_layout = card()
        self.preview_panel.setFixedWidth(255)
        preview_layout.addWidget(heading("导出预览"))
        preview_layout.addWidget(QLabel("目标路径示例", objectName="muted"))
        self.example = QLabel("—", wordWrap=True)
        self.example.setTextFormat(Qt.TextFormat.PlainText)
        self.example.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.example.setProperty("notice", "info")
        preview_layout.addWidget(self.example)
        self.preview_counts = QLabel(wordWrap=True)
        self.preview_counts.setProperty("notice", "good")
        preview_layout.addWidget(self.preview_counts)
        preview_layout.addStretch(1)
        self.open_directory = button("打开导出目录", self._open_directory)
        self.open_directory.hide()
        preview_layout.addWidget(self.open_directory)
        self.action = button("预览导出清单", self._preview_plan, True)
        preview_layout.addWidget(self.action)
        body.addWidget(self.preview_panel)
        self.cancel = button("取消任务", self._cancel)
        self.progress = TaskProgressLine("", self.cancel)
        self.progress.hide()
        root.addWidget(self.progress)
        self.note = QLabel(wordWrap=True)
        self.note.setTextFormat(Qt.TextFormat.PlainText)
        root.addWidget(self.note)
        self.note.hide()

        for control in (self.source, self.page_filter, self.type_filter, self.sort):
            control.currentIndexChanged.connect(self._filter)
        self.confirmed_only.toggled.connect(self._filter)
        self.search.textChanged.connect(self._filter)
        self.density.currentIndexChanged.connect(self._density_changed)
        for control in (self.layout_choice, self.naming_choice, self.scope):
            control.currentIndexChanged.connect(self._update_summary)
        for control in (self.destination, self.separator, self.literal):
            control.textChanged.connect(self._update_summary)
        self._update_summary()

    def load(self, project):
        self.generation += 1
        self.project = project
        self.items, self.issues, self.filtered, self.eligible = [], [], [], []
        self.coordinated = {}
        self.checked.clear()
        self.preview_cache.clear()
        self.pending_preview = None
        self._prefetch_timer.stop()
        if self.preview_worker:
            self.preview_worker.requestInterruption()
        self.last_directory = None
        self.open_directory.hide()
        self._set_note("")
        self._return_to_browser()
        restore = self._position_restore or {}
        self.destination.setText(restore.get("destination", str(project.exported)))
        self.search.setText(restore.get("search", ""))
        self.source.setCurrentIndex(max(0, self.source.findData(restore.get("source", "mixed"))))
        self.layout_choice.setCurrentIndex(max(0, self.layout_choice.findData(restore.get("layout", "page"))))
        self.type_filter.setCurrentIndex(max(0, self.type_filter.findData(restore.get("type", None))))
        self.sort.setCurrentIndex(max(0, self.sort.findData(restore.get("sort", None))))
        self.confirmed_only.setChecked(bool(restore.get("confirmed_only", False)))
        spec = project.spec
        self.spec_label.setText(f"{spec['format'].upper()} · {spec['dpi']} DPI · {spec['width']} × {spec['height']} 像素")
        self._filter()

        def scan(task):
            issues = []
            task.report(0, "正在查找字库单字")
            excluded = project.duplicate_excluded_uids()
            glyphs = [glyph for glyph in project.glyphs(issues) if glyph.uid not in excluded]
            coordinated = {}
            available = []
            for index, glyph in enumerate(glyphs):
                if index % 32 == 0:
                    task.report(40 + round(59 * index / len(glyphs)), "正在检查统一字形")
                try:
                    path = project.coordinated_path(glyph)
                except (OSError, ValueError) as exc:
                    issues.append(f"{glyph.path.name} · 统一记录无法读取，已跳过：{exc}")
                    continue
                available.append(glyph)
                if path:
                    coordinated[glyph.uid] = path
            return available, coordinated, issues

        self._start_task(scan, self._load_done)

    def _load_done(self, result):
        self.items, self.coordinated, self.issues = result
        with QSignalBlocker(self.page_filter):
            self.page_filter.clear()
            self.page_filter.addItem("全部原图", None)
            for page in dict.fromkeys(glyph.page for glyph in self.items):
                self.page_filter.addItem(page, page)
        self._restore_position_after_load()
        if self.issues:
            self._set_note(f"有 {len(self.issues)} 个条目需要核对 · {self.issues[0]}")

    def set_position_restore(self, state):
        self._position_restore = state if isinstance(state, dict) else None

    def capture_position(self):
        return {"page": self.page, "destination": self.destination.text(), "search": self.search.text(),
                "source": self.source.currentData(), "layout": self.layout_choice.currentData(),
                "type": self.type_filter.currentData(), "sort": self.sort.currentData(),
                "confirmed_only": self.confirmed_only.isChecked(),
                "page_filter": self.page_filter.currentData(), "density": self.density.currentData(),
                "scope": self.scope.currentData(), "naming": self.naming_choice.currentData(),
                "fields": [field.currentData() for field in self.fields],
                "separator": self.separator.text(), "literal": self.literal.text(),
                "checked": list(self.checked),
                "anchor": next(iter(self.page_items), ""),
                "scroll": self.grid.verticalScrollBar().value()}

    def _restore_position_after_load(self):
        from .workspace_position import position_index, restore_scroll
        state, self._position_restore = self._position_restore, None
        if not state:
            state = {}
        for name, key in (("page_filter", "page_filter"), ("density", "density"),
                          ("scope", "scope"), ("naming_choice", "naming")):
            control = getattr(self, name)
            defaults = {"page_filter": None, "density": 72, "scope": "all", "naming": False}
            with QSignalBlocker(control):
                control.setCurrentIndex(max(0, control.findData(state.get(key, defaults[key]))))
        for field, value in zip(self.fields, state.get("fields", ["character", "page", "sequence", "empty"])):
            with QSignalBlocker(field):
                field.setCurrentIndex(max(0, field.findData(value)))
        self.separator.setText(state.get("separator", "-"))
        self.literal.setText(state.get("literal", ""))
        self.checked = set(state.get("checked", [])) & {glyph.uid for glyph in self.items}
        self._filter()
        target = position_index(state.get("page"))
        anchor = next((i for i, glyph in enumerate(self.filtered) if glyph.uid == state.get("anchor")), None)
        if anchor is not None:
            cell = self.density.currentData() + 10
            viewport = self.grid.viewport()
            capacity = max(1, viewport.width() // cell) * max(1, viewport.height() // cell)
            target = anchor // capacity
        if target != self.page:
            self.page = target
            self._refresh_page()
        restore_scroll(self.grid, state.get("scroll", 0))

    def _uses_coordinated(self, glyph):
        return self.source.currentData() != "extracted" and glyph.uid in self.coordinated

    def _filter(self, *_):
        selected_page = self.page_filter.currentData()
        kind = self.type_filter.currentData()
        query = self.search.text().strip().casefold()
        self.eligible = [glyph for glyph in self.items
                         if (not self.confirmed_only.isChecked() or glyph.status == "已确认"
                             or glyph.original_label is not None)
                         and (self.source.currentData() != "coordinated" or glyph.uid in self.coordinated)]
        self.filtered = [glyph for glyph in self.eligible
                         if (selected_page is None or glyph.page == selected_page)
                         and (kind is None or kind == self._uses_coordinated(glyph))
                         and (not query or query in f"{glyph.label} {glyph.path.name}".casefold())]
        if self.sort.currentData():
            collator = QCollator(QLocale("zh_CN"))
            self.filtered.sort(key=lambda glyph: collator.sortKey(glyph.label))
        self.page = 0
        self._refresh_page()

    def _density_changed(self, *_):
        self.page = 0
        self._refresh_page()

    def eventFilter(self, watched, event):
        if watched is self.grid.viewport() and event.type() == QEvent.Type.Resize:
            self.resize_timer.start()
        return super().eventFilter(watched, event)

    def _change_page(self, delta):
        self.page += delta
        self._refresh_page()

    def _refresh_page(self):
        cell = self.density.currentData()
        icon = cell - 24
        self.grid.setIconSize(QSize(icon, icon))
        self.grid.setGridSize(QSize(cell + 10, cell + 10))
        viewport = self.grid.viewport()
        capacity = max(1, viewport.width() // (cell + 10)) * max(1, viewport.height() // (cell + 10))
        page_count = max(1, (len(self.filtered) + capacity - 1) // capacity)
        self.page = min(max(0, self.page), page_count - 1)
        visible = self.filtered[self.page * capacity:(self.page + 1) * capacity]
        missing = []
        with QSignalBlocker(self.grid):
            self.grid.clear()
            self.page_items.clear()
            for glyph in visible:
                key, _, ready = self._thumbnail_request(glyph, icon)
                unified = ready is not None
                item = QListWidgetItem(f"{glyph.label} · {glyph.sequence:03d}")
                item.setSizeHint(QSize(cell - 5, icon + 20))
                item.setToolTip(f"{glyph.label} · {glyph.path.name}\n{'统一字形' if unified else '提取字形'}")
                item.setData(Qt.ItemDataRole.UserRole, glyph.uid)
                item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                item.setCheckState(Qt.CheckState.Checked if glyph.uid in self.checked else Qt.CheckState.Unchecked)
                self.grid.addItem(item)
                self.page_items[glyph.uid] = (item, key)
                if key in self.preview_cache:
                    picture = self.preview_cache[key]
                    self.preview_cache.move_to_end(key)
                    item.setIcon(picture)
                else:
                    missing.append((key, glyph, ready))
        self.navigation.update_page(self.page, capacity, len(self.filtered))
        self.navigation.summary.setText(f"符合筛选 {len(self.filtered)} 个字形")
        next_start = (self.page + 1) * capacity
        self._next_thumbnails = [self._thumbnail_request(glyph, icon)
                                 for glyph in self.filtered[next_start:next_start + capacity]]
        self._prefetch_timer.stop()
        self.pending_preview = missing or None
        if self.preview_worker:
            if not missing or any(key not in self._preview_keys for key, _, _ in missing):
                self.preview_worker.requestInterruption()
        elif missing:
            self._start_preview()
        else:
            self._prefetch_timer.start()
        self._update_summary()

    def _thumbnail_request(self, glyph, size):
        ready = self.coordinated.get(glyph.uid) if self._uses_coordinated(glyph) else None
        return (self.generation, glyph.uid, ready is not None, size), glyph, ready

    def _prefetch_next(self):
        if (self.preview_worker or self.task or not self.isVisible()
                or self.views.currentWidget() is not self.browser):
            return
        work = [request for request in self._next_thumbnails if request[0] not in self.preview_cache]
        if work:
            self.pending_preview = work
            self._start_preview(prefetch=True)

    def _start_preview(self, *, prefetch=False):
        work = [request for request in self.pending_preview or () if request[0] not in self.preview_cache]
        self.pending_preview = None
        if not work:
            return
        spec = self.project.spec
        canvas = (spec["width"], spec["height"])
        self._preview_keys = {key for key, _, _ in work}
        self._prefetching = prefetch

        def thumbnails(task):
            pictures = []
            batch_size = 8 if prefetch else 1
            for key, glyph, ready in work:
                if task.isInterruptionRequested():
                    break
                size = key[-1]
                try:
                    image = read_text_image(ready) if ready else render_glyph(
                        glyph.path, canvas, canvas, TRANSFORM, glyph.margin, preview_limit=size * 2)
                    with image:
                        image.thumbnail((size, size), Image.Resampling.LANCZOS)
                        with Image.new("RGBA", (size, size), "#f7f4eb") as background:
                            background.alpha_composite(image, ((size - image.width) // 2, (size - image.height) // 2))
                            pictures.append((key, background.toqimage(), ""))
                except (OSError, ValueError) as exc:
                    pictures.append((key, None, str(exc)))
                if len(pictures) >= batch_size:
                    task.thumbnails_ready.emit(pictures)
                    pictures = []
                    batch_size = 8
            if pictures:
                task.thumbnails_ready.emit(pictures)

        worker = self.preview_worker = ExportThumbnailTask(thumbnails, self)
        worker.thumbnails_ready.connect(self._show_previews)
        worker.finished.connect(self._preview_finished)
        worker.finished.connect(worker.deleteLater)
        worker.start()

    @Slot(object)
    def _show_previews(self, pictures):
        with QSignalBlocker(self.grid):
            for key, image, error in pictures:
                if key[0] != self.generation:
                    continue
                uid = key[1]
                current = self.page_items.get(uid)
                if image is not None:
                    icon = QIcon(QPixmap.fromImage(image))
                    self.preview_cache[key] = icon
                    if current and current[1] == key:
                        current[0].setIcon(icon)
                elif current and current[1] == key:
                    current[0].setToolTip(current[0].toolTip() + "\n无法预览：" + error)
        while len(self.preview_cache) > 640:
            self.preview_cache.popitem(last=False)

    @Slot()
    def _preview_finished(self):
        prefetch = self._prefetching
        self.preview_worker = None
        self._preview_keys.clear()
        if self.pending_preview:
            self._start_preview()
        if not self.preview_worker and not prefetch:
            self._prefetch_timer.start()

    def shutdown_previews(self):
        """停止空闲预载和未完成的缩略图任务。"""
        self.resize_timer.stop()
        self._prefetch_timer.stop()
        self.pending_preview = None
        self._next_thumbnails = []
        if self.preview_worker:
            self.preview_worker.requestInterruption()
            self.preview_worker.wait()

    def closeEvent(self, event):  # noqa: N802
        self.shutdown_previews()
        super().closeEvent(event)

    def _check_item(self, item):
        uid = item.data(Qt.ItemDataRole.UserRole)
        if item.checkState() == Qt.CheckState.Checked:
            self.checked.add(uid)
        else:
            self.checked.discard(uid)
        self._update_summary()

    def _check_current_page(self, checked):
        with QSignalBlocker(self.grid):
            for uid, (item, _) in self.page_items.items():
                if checked:
                    self.checked.add(uid)
                else:
                    self.checked.discard(uid)
                item.setCheckState(Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked)
        self._update_summary()

    def _clear_checked(self):
        self.checked.clear()
        self._check_current_page(False)

    def _selected(self):
        scope = self.scope.currentData()
        if scope == "filtered":
            return self.filtered
        if scope == "checked":
            return [glyph for glyph in self.eligible if glyph.uid in self.checked]
        return self.eligible

    def _naming(self):
        if not self.naming_choice.currentData():
            return ExportNaming()
        return ExportNaming(tuple(control.currentData() for control in self.fields),
                            self.separator.text(), self.literal.text())

    def _update_summary(self, *_):
        self.rule.setVisible(self.naming_choice.currentData())
        selected = self._selected()
        unified = sum(self._uses_coordinated(glyph) for glyph in selected)
        visible_checked = sum(uid in self.checked for uid in self.page_items)
        with QSignalBlocker(self.check_page):
            self.check_page.setChecked(bool(self.page_items) and visible_checked == len(self.page_items))
        self.check_page.setEnabled(bool(self.page_items))
        self.clear_checks.setEnabled(bool(self.checked))
        self.checked_label.setText(f"已勾选 {len(self.checked)} 个（含其他页）")
        self.counts.setText(f"计划导出 {len(selected)} 个\n统一 {unified} 个 · 提取 {len(selected) - unified} 个")
        self.preview_counts.setText(self.counts.text())
        path = self.destination.text().strip()
        valid = bool(path and selected and self.project)
        example = "—"
        if valid:
            try:
                example = str(Path(path) / export_relative_path(selected[0], self.project.spec["format"],
                              self.layout_choice.currentData(), self._naming()))
            except ValueError as exc:
                valid, example = False, str(exc)
        self.example.setText(example)
        self.example.setToolTip(example)
        self.action.setEnabled(valid and self.task is None)

    def choose_destination(self):
        from .desktop import choose_directory
        current = Path(self.destination.text().strip()) if self.destination.text().strip() else self.project.exported
        path = choose_directory(self, "选择字库导出目录", current)
        if path:
            self.destination.setText(str(path))

    def _preview_plan(self):
        if self.task or not self.action.isEnabled():
            return
        project = self.project
        glyphs = tuple(self._selected())
        destination = Path(self.destination.text().strip()).expanduser()
        source, layout, naming = self.source.currentData(), self.layout_choice.currentData(), self._naming()
        self._start_task(lambda task: plan_library_export(project, glyphs, destination, source, layout, naming,
                                                          task.report), self._show_plan)

    def _show_plan(self, result):
        destination, entries, collisions = result
        self.plan = destination, entries
        self.plan_model.replace(entries, collisions)
        unified = sum(entry.expected_canvas is not None for entry in entries)
        existing = sum(entry.existing is not None for entry in entries)
        summary = f"{destination}\n计划 {len(entries)} 个 · 统一 {unified} · 提取 {len(entries) - unified} · 已有同名 {existing}"
        if collisions:
            summary += f"\n本批有 {len(collisions)} 组重名，请返回调整文件名。"
        self.plan_summary.setTextFormat(Qt.TextFormat.PlainText)
        self.plan_summary.setText(summary)
        self.conflict.setCurrentIndex(0)
        self.publish.setEnabled(bool(entries) and not collisions)
        self.settings_panel.setEnabled(False)
        self.views.setCurrentWidget(self.plan_view)
        self.preview_panel.hide()
        self.action.hide()

    def _return_to_browser(self):
        self.plan = None
        self.plan_model.replace([], {})
        self.settings_panel.setEnabled(True)
        self.views.setCurrentWidget(self.browser)
        self.preview_panel.show()
        self.action.show()
        self._refresh_page()

    def _publish(self):
        if self.task or not self.plan or self.plan_model.collisions:
            return
        project = self.project
        destination, entries = self.plan
        conflict = self.conflict.currentData()

        def export(task):
            result = publish_library_export(project, destination, entries, conflict, task.report)
            try:
                write_json(project.metadata / "最近导出.json", result)
            except OSError as exc:
                result["log_error"] = str(exc)
            return result

        self._start_task(export, self._export_done, publishing=True)

    def _export_done(self, result):
        self.last_directory = Path(result["folder"])
        self.open_directory.setVisible(self.last_directory.is_dir())
        message = f"已导出 {result['count']} 个 · 跳过 {result['skipped']} 个 · 失败 0 个"
        if result.get("log_error"):
            message += "。最近导出记录写入失败。"
        self._return_to_browser()
        self._set_note(message)

    def _open_directory(self):
        if self.last_directory and self.last_directory.is_dir():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.last_directory)))

    def _set_note(self, text):
        self.note.setText(text)
        self.note.setToolTip("\n".join(self.issues) if text and getattr(self, "issues", None) else text)
        self.note.setVisible(bool(text))

    def _start_task(self, job, callback, *, publishing=False):
        self._set_note("")
        worker = self.task = CharacterTask(job, self)
        self.views.setEnabled(False)
        self.settings_panel.setEnabled(False)
        self.action.setEnabled(False)
        self.progress.bar.setValue(0)
        self.progress.bar.show()
        self.progress.message.setText("正在准备任务")
        self.cancel.setEnabled(True)
        self.progress.show()

        def progress(value, message):
            self.progress.bar.setValue(value)
            self.progress.message.setText(message)
            if value >= 98 and publishing:
                self.cancel.setEnabled(False)

        def finish(result):
            worker.wait()
            self.task = None
            self.progress.hide()
            self.views.setEnabled(True)
            self.settings_panel.setEnabled(self.views.currentWidget() is self.browser)
            self._update_summary()
            if isinstance(result, dict) and result.get("cancelled"):
                self._set_note("任务已取消。")
            elif isinstance(result, dict) and result.get("error"):
                self._set_note(result["error"])
            else:
                callback(result)

        worker.progress.connect(progress)
        worker.completed.connect(finish)
        worker.failed.connect(lambda message: finish({"error": message}))
        worker.finished.connect(worker.deleteLater)
        worker.start()

    def _cancel(self):
        if self.task:
            self.task.requestInterruption()
            self.cancel.setEnabled(False)
