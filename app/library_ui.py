
"""字库制作流程的桌面页面。"""
from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from threading import Lock
import warnings

from PIL import Image
from PySide6.QtCore import QFile, Qt, Signal, Slot, QPoint, QRect, QSignalBlocker, QSize, QTimer
from PySide6.QtGui import QImage, QPainter, QColor, QPen
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QDialog, QFormLayout, QFrame,
    QHBoxLayout, QHeaderView, QLabel, QLineEdit, QListWidget, QListWidgetItem, QProgressBar,
    QPushButton, QSizePolicy, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget, QGridLayout)

from .character_project import CharacterCancelled, load_record
from .character_workspace import CharacterTask
from .library_project import (ALGORITHMS, FORMATS, LEGACY_ALGORITHM_ALIASES, LibraryProject,
                              algorithm_info, algorithm_parameters, latest_algorithm, scan_images, validate_name, validate_spec, write_json)
from .library_render import TRANSFORM, export_library, render_glyph
from .layout_widgets import TaskProgressLine
from .widgets import NoWheelComboBox, NoWheelDoubleSpinBox, NoWheelSpinBox


def spin(low, high, value):
    field = NoWheelSpinBox()
    field.setRange(low, high)
    field.setValue(value)
    return field


def card():
    frame = QFrame(objectName="libraryCard")
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(10, 10, 10, 10)
    layout.setSpacing(8)
    return frame, layout


def heading(text):
    label = QLabel(text)
    label.setObjectName("libraryHeading")
    return label


def button(text, callback, primary=False):
    control = QPushButton(text)
    if primary:
        control.setObjectName("libraryPrimary")
    control.clicked.connect(callback)
    return control


class CreateLibraryDialog(QDialog):
    def __init__(self, parent, project=None, unavailable_names=(), embedded=False):
        super().__init__(parent)
        if embedded:
            self.setWindowFlags(Qt.WindowType.Widget)
        self.project = project
        self.unavailable_names = {name.casefold() for name in unavailable_names}
        self.setWindowTitle(f"修改字库 · {project.name}" if project else "新建字库项目")
        if not embedded:
            self.setMinimumWidth(550)
        root = QVBoxLayout(self)
        root.addWidget(heading("字库规格"))
        form = QFormLayout()
        self.name = QLineEdit()
        self.format = NoWheelComboBox()
        self.format.addItems([fmt.upper() for fmt in FORMATS])
        self.format.setToolTip("PNG 支持透明。TIFF 与 PSD 可加白底图层。JPG 使用白底。")
        self.dpi = spin(1, 4800, 300)
        self.reading_order = NoWheelComboBox()
        self.reading_order.addItem("竖排：从右到左", "vertical_rl")
        self.reading_order.addItem("横排：从左到右", "horizontal_lr")
        self.reading_order.setToolTip("决定单字提取时的排列和保存编号顺序，重新提取时生效。")
        self.white = QCheckBox("添加白底图层")
        self.white.setEnabled(False)
        self.format.currentTextChanged.connect(lambda text: self.white.setEnabled(text in ("TIF", "PSD")))
        self.pixels = [spin(1, 30000, 600), spin(1, 30000, 600)]
        self.mm = [NoWheelDoubleSpinBox(), NoWheelDoubleSpinBox()]
        self.authority = [False, False]
        for index, (label, pixels, mm) in enumerate(zip(("单字宽度", "单字高度"), self.pixels, self.mm)):
            mm.setDecimals(2)
            mm.setRange(.01, 762000)
            mm.setSuffix(" 毫米")
            pixels.setSuffix(" 像素")
            pixels.valueChanged.connect(lambda _, axis=index: self.convert(axis, False))
            mm.valueChanged.connect(lambda _, axis=index: self.convert(axis, True))
            row = QHBoxLayout()
            row.addWidget(pixels)
            row.addWidget(mm)
            if index == 0:
                form.addRow("字库名称", self.name)
                form.addRow("单字格式", self.format)
                form.addRow("图片分辨率（DPI）", self.dpi)
            form.addRow(label, row)
            self.convert(index, False)
        self.dpi.valueChanged.connect(lambda: [self.convert(i, self.authority[i]) for i in range(2)])
        form.addRow("阅读顺序", self.reading_order)
        form.addRow(self.white)
        root.addLayout(form)
        if project is None or embedded:
            root.addSpacing(6)
            root.addWidget(heading("算法选择"))
        algorithm_form = QFormLayout()
        self.algorithms = {}
        for stage, label in (("cleanup", "抠图算法"), ("characters", "分字算法"), ("ocr", "文字识别算法")):
            combo = NoWheelComboBox()
            for identity, (name, _) in ALGORITHMS[stage].items():
                combo.addItem(name, identity)
            self.algorithms[stage] = combo
            algorithm_form.addRow(label, combo)
        root.addLayout(algorithm_form)
        if project is None or embedded:
            root.addSpacing(6)
            root.addWidget(heading("导入原图"))
            source_row = QHBoxLayout()
            self.source = QLineEdit()
            self.source.setReadOnly(True)
            source_row.addWidget(self.source, 1)
            source_row.addWidget(button("浏览", self.browse))
            root.addLayout(source_row)
            self.recursive = QCheckBox("遍历子目录")
            root.addWidget(self.recursive)
            if embedded:
                self.import_actions = QHBoxLayout()
                self.import_actions.addStretch()
                root.addLayout(self.import_actions)
        if project:
            self.load_settings(project)
            if embedded:
                for field in (self.name, self.dpi, *self.pixels, *self.mm):
                    field.setReadOnly(True)
                for control in (self.format, self.white, self.reading_order, *self.algorithms.values()):
                    control.setEnabled(False)
            else:
                self.use_current_params = QCheckBox("升级到所选算法的最新版本")
                self.use_current_params.setToolTip("采用算法调整中发布的同系列最新版本，下次处理时生效。")
                self.review_threshold = NoWheelDoubleSpinBox()
                self.review_threshold.setRange(0, 1)
                self.review_threshold.setSingleStep(.05)
                current_ocr = project.data["bindings"]["ocr"]
                self.review_threshold.setValue(current_ocr["params"].get("ocr_threshold", .50))
                self.review_threshold.setToolTip("达到该置信度的识别结果显示为高置信，人工审核仍独立确认。")
                self.review_characters = QLineEdit(project.data["bindings"]["ocr"]["params"].get("review_characters", ""))
                self.review_characters.setPlaceholderText("可选，粘贴本字库的常用汉字")
                self.review_characters.setToolTip("字表之外的识别结果保留原文字并标记待校对。")
                algorithm_form.addRow("高置信阈值", self.review_threshold)
                algorithm_form.addRow("识别校对字表", self.review_characters)
                algorithm_form.addRow(self.use_current_params)
                self.algorithms["ocr"].currentIndexChanged.connect(self._update_ocr_threshold)
                self.use_current_params.toggled.connect(self._update_ocr_threshold)
        self.error = QLabel()
        self.error.setWordWrap(True)
        root.addWidget(self.error)
        if embedded:
            self.setObjectName("embeddedImportForm")
            root.addStretch(1)
        if not embedded:
            actions = QHBoxLayout()
            actions.addStretch()
            actions.addWidget(button("取消", self.reject))
            actions.addWidget(button("保存修改" if project else "创建并导入", self.validate, True))
            root.addLayout(actions)

    def _update_ocr_threshold(self):
        """更换模型或升级版本时显示相应的置信度阈值。"""
        identity = self.algorithms["ocr"].currentData()
        old = self.project.data["bindings"]["ocr"]
        if self.use_current_params.isChecked():
            params = algorithm_parameters("ocr", latest_algorithm("ocr", identity))
        elif identity != old["algorithm"]:
            params = algorithm_parameters("ocr", identity)
        else:
            params = old["params"]
        self.review_threshold.setValue(params.get("ocr_threshold", .50))

    def load_settings(self, project):
        self.name.setText(project.name)
        spec = project.spec
        self.format.setCurrentText(spec["format"].upper())
        self.dpi.setValue(spec["dpi"])
        self.pixels[0].setValue(spec["width"])
        self.pixels[1].setValue(spec["height"])
        self.white.setChecked(spec.get("white", False))
        self.reading_order.setCurrentIndex(self.reading_order.findData(project.reading_order))
        for stage, combo in self.algorithms.items():
            binding = project.data["bindings"][stage]
            identity = binding["algorithm"]
            index = combo.findData(LEGACY_ALGORITHM_ALIASES.get(identity, identity))
            if index == -1:
                combo.addItem(binding.get("display_name", identity), identity)
                index = combo.count() - 1
            else:
                combo.setItemData(index, identity)
            combo.setCurrentIndex(index)

    def convert(self, axis, from_mm):
        self.authority[axis] = from_mm
        pixels, mm = self.pixels[axis], self.mm[axis]
        target = pixels if from_mm else mm
        blocked = target.blockSignals(True)
        if from_mm:
            pixels.setValue(round(mm.value() * self.dpi.value() / 25.4))
        else:
            mm.setValue(pixels.value() * 25.4 / self.dpi.value())
        target.blockSignals(blocked)

    def browse(self):
        from .desktop import choose_directory
        path = choose_directory(self, "选择原图目录")
        if path:
            self.source.setText(path)

    def checked_name(self):
        name = validate_name(self.name.text())
        if name.casefold() in self.unavailable_names:
            raise ValueError("已有同名字库，请使用其他名称。")
        validate_spec(self.specification())
        return name

    def validate(self):
        try:
            name = self.checked_name()
            if self.project is None and not self.source.text():
                raise ValueError("请选择原图目录。")
            if self.project:
                bindings = {}
                for stage, identity in self.selected_algorithms().items():
                    old = self.project.data["bindings"][stage]
                    params = old["params"]
                    upgrade = self.use_current_params.isChecked()
                    if upgrade:
                        identity = latest_algorithm(stage, identity)
                    if upgrade or identity != old["algorithm"]:
                        params = algorithm_parameters(stage, identity)
                    if stage == "ocr":
                        from .ocr import is_single_cjk
                        characters = "".join(sorted({char for char in self.review_characters.text() if is_single_cjk(char)}))
                        params = {**params, "review_characters": characters,
                                  "ocr_threshold": self.review_threshold.value()}
                    bindings[stage] = {"algorithm": identity, "template": old["template"], "params": params,
                                       "refresh_version": upgrade}
                self.project.update_settings(name, self.specification(), bindings)
        except (OSError, ValueError) as exc:
            self.error.setText(str(exc))
            return
        self.accept()

    def specification(self):
        fmt = self.format.currentText().lower()
        return {"format": fmt, "dpi": self.dpi.value(),
                "width": self.pixels[0].value(), "height": self.pixels[1].value(),
                "reading_order": self.reading_order.currentData(),
                "white": fmt in ("tif", "psd") and self.white.isChecked()}

    def selected_algorithms(self):
        return {stage: combo.currentData() for stage, combo in self.algorithms.items()}

    def selection(self):
        return (self.name.text(), Path(self.source.text()), self.recursive.isChecked(),
                self.specification(), self.selected_algorithms())


class LibraryImportTask(CharacterTask):
    """让取消请求与正式写入字库互斥。"""

    commit_started = Signal()

    def __init__(self, job, parent):
        super().__init__(job, parent)
        self._state_lock = Lock()
        self._committing = False
        self.cancel_requested = False

    def request_cancel(self):
        with self._state_lock:
            if self._committing:
                return False
            self.cancel_requested = True
        return True

    def check_cancelled(self):
        with self._state_lock:
            if self.cancel_requested:
                raise CharacterCancelled()

    def report(self, value, message):
        self.check_cancelled()
        super().report(value, message)

    def begin_commit(self):
        with self._state_lock:
            if self.cancel_requested:
                raise CharacterCancelled()
            self._committing = True
        self.commit_started.emit()


class LibraryImportPage(QWidget):
    title_changed = Signal(str)

    def __init__(self, home):
        from .desktop import ImageView, PreviewFilenameLabel, build_preview_panel, fit_view_icon

        super().__init__(home)
        self.home = home
        self.project = None
        self.form = None
        self.scan = None
        self.page_title = "新建字库"
        self.preview_token = 0
        self.pending_preview = None
        self.preview_worker = None
        self.pending_high_res = []
        self.high_res_timer = QTimer(self, singleShot=True, interval=120)
        self.high_res_timer.timeout.connect(self.load_high_res)
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(6)
        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(4)
        self.left, self.left_layout = card()
        self.left.setFixedWidth(372)
        body.addWidget(self.left)
        right, self.scan_layout = card()
        self.comparison_panel = right
        right_layout = self.scan_layout
        top = self.scan_header = QHBoxLayout()
        top.addWidget(heading("候选图片与匹配图片"))
        top.addStretch()
        self.reset_preview_button = button("", self.reset_previews)
        self.reset_preview_button.setIcon(fit_view_icon())
        self.reset_preview_button.setIconSize(QSize(22, 22))
        self.reset_preview_button.setFixedWidth(48)
        self.reset_preview_button.setToolTip("重置视图 · 适合窗口")
        self.reset_preview_button.setAccessibleName("重置视图")
        self.reset_preview_button.setEnabled(False)
        top.addWidget(self.reset_preview_button)
        self.scan_button = button("扫描原图", self.start_scan, True)
        right_layout.addLayout(top)
        self.filter = NoWheelComboBox()
        self.filter.addItems(["全部图片", "仅看重复", "仅看读取失败"])
        self.filter.currentIndexChanged.connect(self.show_scan)
        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["候选图片", "匹配或原因", "状态"])
        self.table.setWordWrap(False)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.verticalHeader().hide()
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.table.currentCellChanged.connect(self.preview_row)
        previews = QHBoxLayout()
        previews.setSpacing(8)
        self.views = []
        self.preview_filenames = []
        for name, empty in (("候选图片", "未选择候选图片"), ("匹配图片", "暂无匹配图片")):
            view = ImageView(name, empty_message=empty)
            view.orient_preview = True
            view.show_navigation_hint = False
            view.setToolTip("Alt+滚轮缩放，空格+左键拖动平移")
            view.setMinimumHeight(140)
            filename = PreviewFilenameLabel()
            self.views.append(view)
            self.preview_filenames.append(filename)
            previews.addWidget(build_preview_panel(view, filename), 1)
        for view, peer in zip(self.views, reversed(self.views)):
            view.view_changed.connect(peer.set_view_state)
            view.zoomed_in.connect(self.queue_high_res)
            view.high_res_finished.connect(self.load_high_res)
        right_layout.addLayout(previews, 1)
        right_layout.addWidget(QLabel("滚轮平移 · 空格＋左键拖动 · Alt＋滚轮同步缩放", objectName="muted"))
        body.addWidget(right, 1)
        results, result_layout = card()
        results.setMinimumWidth(250)
        results.setMaximumWidth(340)
        results.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)
        result_header = self.result_header = QHBoxLayout()
        result_header.addWidget(heading("扫描结果"), 1)
        result_header.addWidget(self.filter)
        result_layout.addLayout(result_header)
        self.scan_summary = QLabel("等待扫描原图目录", wordWrap=True)
        self.scan_summary.setProperty("notice", "info")
        result_layout.addWidget(self.scan_summary)
        result_layout.addWidget(self.table, 1)
        duplicate_note = QLabel("完全重复的图片会跳过，同名的不同图片仍可导入。", wordWrap=True)
        duplicate_note.setProperty("notice", "warn")
        result_layout.addWidget(duplicate_note)
        body.addWidget(results)
        root.addLayout(body, 1)
        self.cancel_button = button("取消扫描", self.cancel_task)
        self.cancel_button.hide()
        footer = TaskProgressLine("", self.cancel_button)
        self.note, self.progress = footer.message, footer.bar
        self.action = button("创建并导入", self.start_import, True)
        self.action.setObjectName("save")
        root.addWidget(footer)

    def open(self, project=None):
        self.project = project
        self._position_restore = self.home.window._restore_card_position(
            project, "字库添加" if project else "新建字库")
        title = "字库添加" if project else "新建字库"
        if self.form:
            self.left_layout.removeWidget(self.form)
            self.form.deleteLater()
        self.form = CreateLibraryDialog(self.left, project=project,
                                        unavailable_names=[p.name for p in self.home.projects],
                                        embedded=True)
        self.left_layout.addWidget(self.form, 1)
        self.form.import_actions.insertWidget(0, self.scan_button)
        self.form.import_actions.addWidget(self.action)
        self.form.source.textChanged.connect(self.invalidate)
        self.form.recursive.toggled.connect(self.invalidate)
        self.filter.setCurrentIndex(0)
        self.invalidate()
        state = self._position_restore or {}
        self.form.source.setText(state.get("directory", ""))
        self.form.recursive.setChecked(bool(state.get("recursive", False)))
        from .workspace_position import position_index
        self.filter.setCurrentIndex(position_index(state.get("filter"), self.filter.count()))
        if state.get("scanned") and Path(self.form.source.text()).is_dir():
            self.start_scan()
        if self.page_title != title:
            self.page_title = title
            self.title_changed.emit(title)

    def capture_position(self):
        from .workspace_position import view_position
        if self.form is None:
            return {}
        item = self.table.item(self.table.currentRow(), 0)
        paths = item.data(Qt.ItemDataRole.UserRole) if item else None
        return {"directory": self.form.source.text(), "recursive": self.form.recursive.isChecked(),
                "filter": self.filter.currentIndex(), "scanned": self.scan is not None,
                "source": str(paths[0]) if paths else "", "row": self.table.currentRow(),
                "scroll": self.table.verticalScrollBar().value(), "view": view_position(self.views[0])}

    def invalidate(self):
        self.scan = None
        self.note.setText("选择原图目录后，点击「扫描原图」。")
        self.show_scan()

    def show_scan(self):
        self.clear_previews()
        self.table.setRowCount(0)
        if self.scan:
            mode = self.filter.currentIndex()
            rows = []
            if mode == 0:
                rows.extend((path, None, "", "可导入") for path, _ in self.scan.available)
            if mode != 2:
                rows.extend((path, match, str(match), "重复 · 跳过") for path, match in self.scan.duplicates)
            if mode != 1:
                rows.extend((path, None, reason, "读取失败") for path, reason in self.scan.failed)
            for row, (path, match, description, status) in enumerate(rows):
                self.table.insertRow(row)
                for col, caption in enumerate((path.relative_to(self.scan.source).as_posix(), description, status)):
                    item = QTableWidgetItem(caption)
                    item.setToolTip(caption)
                    if col == 2:
                        colors = {"可导入": ("#24553f", "#bdebd6"), "重复 · 跳过": ("#68461e", "#ffd590"),
                                  "读取失败": ("#65332f", "#ffc3bc")}
                        background, foreground = colors[status]
                        item.setBackground(QColor(background))
                        item.setForeground(QColor(foreground))
                    self.table.setItem(row, col, item)
                self.table.item(row, 0).setData(Qt.ItemDataRole.UserRole, (path, match))
            if rows:
                from .workspace_position import position_index, restore_scroll
                state = self._position_restore or {}
                target = next((i for i, row in enumerate(rows) if str(row[0]) == state.get("source")),
                              position_index(state.get("row"), len(rows)))
                self.table.selectRow(target)
                restore_scroll(self.table, state.get("scroll", 0))
        count = len(self.scan.available) if self.scan else 0
        self.scan_summary.setText(f"可导入 {count} 张 · 重复 {len(self.scan.duplicates)} 张 · "
                                  f"读取失败 {len(self.scan.failed)} 张" if self.scan else "等待扫描原图目录")
        self.scan_button.setEnabled(bool(self.form and self.form.source.text()) and not self.home.task)
        self.action.setEnabled(bool(count) and not self.home.task)
        action = "添加原图" if self.project else "创建并导入"
        self.action.setText(f"{action} {count} 张" if count else action)

    def preview_row(self, row, _column, previous_row, _previous_column):
        if row == previous_row:
            return
        item = self.table.item(row, 0)
        self.clear_previews()
        paths = item.data(Qt.ItemDataRole.UserRole) if item is not None else None
        if not paths:
            return
        for view, filename, path in zip(self.views, self.preview_filenames, paths):
            if path is not None:
                filename.set_filename(path.name)
                view.set_loading(True)
        self.pending_preview = (self.preview_token, paths)
        if self.preview_worker is None:
            self.load_preview()

    def clear_previews(self):
        self.preview_token += 1
        self.pending_preview = None
        self.high_res_timer.stop()
        self.pending_high_res.clear()
        self.reset_preview_button.setEnabled(False)
        for view, filename in zip(self.views, self.preview_filenames):
            with QSignalBlocker(view):
                view.set_loading(False)
                view.clear_image()
                view.empty_message = "暂无匹配图片" if view is self.views[1] else "未选择候选图片"
            filename.set_filename("")

    def load_preview(self):
        from .desktop import _decode_preview, _open_preview_image, _read_dpi

        token, paths = self.pending_preview
        self.pending_preview = None

        def run(task):
            previews = []
            for path in paths:
                if path is None:
                    previews.append(None)
                    continue
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", Image.DecompressionBombWarning)
                        with _open_preview_image(path, False) as opened:
                            image = _decode_preview(opened, 1600, False, orient=True)
                            orientation = opened.getexif().get(274, 1)
                            size = opened.size[::-1] if orientation in (5, 6, 7, 8) else opened.size
                    previews.append((image, size, _read_dpi(path)))
                except (OSError, ValueError, Image.DecompressionBombError, SyntaxError):
                    previews.append(None)
            return token, paths, previews

        worker = self.preview_worker = CharacterTask(run, self)
        worker.completed.connect(self.show_preview)
        worker.failed.connect(lambda _: self.show_preview((token, paths, (None, None))))
        worker.finished.connect(self.preview_finished)
        worker.finished.connect(worker.deleteLater)
        worker.start()

    def show_preview(self, result):
        token, paths, previews = result
        if token != self.preview_token:
            return
        for view, path, preview in zip(self.views, paths, previews):
            view.set_loading(False)
            if preview is not None:
                image, size, dpi = preview
                with QSignalBlocker(view):
                    view.set_preview_image(image, path)
                    view.set_coordinate_size(*size, dpi)
            elif path is not None:
                view.empty_message = "无法预览图片"
        self.reset_previews()
        state = getattr(self, "_position_restore", None)
        if state:
            from .workspace_position import restore_view
            for view in self.views:
                restore_view(view, state.get("view"))
            self._position_restore = None

    def preview_finished(self):
        self.preview_worker = None
        if self.pending_preview is not None:
            self.load_preview()

    def reset_previews(self):
        loaded = [view for view in self.views if not view.pixmap.isNull()]
        self.reset_preview_button.setEnabled(bool(loaded))
        if loaded:
            scale = min(view.fit_scale() for view in loaded)
            for view in self.views:
                with QSignalBlocker(view):
                    view.reset_view(scale)
            self.queue_high_res()

    def queue_high_res(self):
        self.pending_high_res = list(self.views)
        self.high_res_timer.start()

    def load_high_res(self):
        if not self.isVisible() or self.high_res_timer.isActive() or any(view._loaders for view in self.views):
            return
        while self.pending_high_res:
            if self.pending_high_res.pop(0).request_high_res():
                return

    def hideEvent(self, event):  # noqa: N802
        for view in self.views:
            view.set_space_pan_active(False)
        super().hideEvent(event)

    def shutdown_previews(self):
        self.clear_previews()
        workers = [self.preview_worker, *(loader for view in self.views for loader in view._loaders)]
        for worker in workers:
            if worker is not None:
                worker.wait()

    def start_scan(self):
        path = self.form.source.text()
        if not path or self.home.task:
            return
        source = Path(path)
        recursive = self.form.recursive.isChecked()
        self.scan = None
        self.show_scan()
        project, libraries = self.project, self.home.libraries

        def run(task):
            if project:
                return project.scan_images(source, recursive, task.report, check_cancelled=task.check_cancelled)
            return scan_images(source, recursive, task.report, exclude=libraries, check_cancelled=task.check_cancelled)

        self.start_task("扫描", run, self.scan_done)

    def scan_done(self, scan):
        self.scan = scan
        self.note.setText(f"可导入 {len(scan.available)} 张 · 重复 {len(scan.duplicates)} 张 · "
                          f"读取失败 {len(scan.failed)} 张")
        if not scan.available and not scan.duplicates and not scan.failed:
            self.note.setText("所选目录中没有可识别的图片。")

    def start_import(self):
        if self.home.task or not self.scan or not self.scan.available:
            return
        scan, project = self.scan, self.project
        recursive = self.form.recursive.isChecked()
        if project:
            run = lambda task: (project, project.add_images(scan.source, recursive, task.report, scan,
                check_cancelled=task.check_cancelled, begin_commit=task.begin_commit))
        else:
            try:
                name = self.form.checked_name()
            except ValueError as exc:
                self.note.setText(str(exc))
                return
            spec = self.form.specification()
            bindings = {stage: {"algorithm": identity, "template": "建库默认参数",
                                "params": algorithm_parameters(stage, identity)}
                        for stage, identity in self.form.selected_algorithms().items()}
            def run(task):
                created = LibraryProject.create(self.home.libraries, name, scan.source, recursive,
                                                spec, bindings, task.report, scan, begin_commit=task.begin_commit)
                return created, len(created.originals)
        self.start_task("导入", run, self.import_done)

    def start_task(self, action, run, completed):
        task = self.home.task = LibraryImportTask(run, self)
        self.form.setEnabled(False)
        self.scan_button.setEnabled(False)
        self.action.setEnabled(False)
        self.progress.setValue(0)
        self.note.setText(f"正在{action}原图…")
        self.progress.show()
        self.cancel_button.setText(f"取消{action}")
        self.cancel_button.setEnabled(True)
        self.cancel_button.show()
        task.progress.connect(self.update_progress)
        task.commit_started.connect(self.show_import_commit)
        task.completed.connect(lambda result: self.complete_task(action, completed, result))
        task.failed.connect(lambda error: self.finish_task(self.note.setText, error))
        task.finished.connect(task.deleteLater)
        task.start()

    def update_progress(self, value, message):
        if self.home.task and self.home.task.cancel_requested:
            return
        self.progress.setValue(value)
        self.note.setText(message)

    def cancel_task(self):
        task = self.home.task
        if not isinstance(task, LibraryImportTask):
            return
        if task.request_cancel():
            self.cancel_button.setEnabled(False)
            self.note.setText("正在取消…")
        else:
            self.show_import_commit()

    def show_import_commit(self):
        self.cancel_button.setEnabled(False)
        self.progress.setValue(99)
        self.note.setText("正在写入字库…")

    def complete_task(self, action, handler, result):
        if self.home.task.cancel_requested or (isinstance(result, dict) and result.get("cancelled")):
            self.finish_task(self.note.setText, f"已取消{action}。")
        else:
            self.finish_task(handler, result)

    def finish_task(self, handler, value):
        self.home.task.wait()
        self.home.task = None
        self.form.setEnabled(True)
        self.progress.hide()
        self.cancel_button.hide()
        handler(value)
        self.show_scan()

    def import_done(self, result):
        project, count = result
        self.scan = None
        self.home.refresh()
        self.home.window.show_library_home()
        for row, item in enumerate(self.home.projects):
            if item.directory == project.directory:
                self.home.table.selectRow(row)
                break
        self.home.note.setText(f"「{project.name}」已导入 {count} 张原图。")


class ProjectHome(QWidget):
    ORIGINAL_COLUMN = 4
    INITIALIZED_COLUMN = 5
    EXTRACTED_COLUMN = 6
    ACTION_COLUMN = 8

    def __init__(self, window, libraries):
        super().__init__(window)
        self.window = window
        self.libraries = libraries
        self.task = None
        self._statistics_task = None
        self._statistics_pending = {}
        self._statistics_versions = {}
        self._page_counts = {}
        self._statistics_ready = set()
        self._listed_root = None
        self.import_page = LibraryImportPage(self)
        root = QVBoxLayout(self)
        root.setSpacing(12)
        header = QHBoxLayout()
        header.addWidget(heading("字库项目"))
        header.addStretch()
        root.addLayout(header)
        self.table = QTableWidget(0, 9)
        self.table.setHorizontalHeaderLabels([
            "字库名称", "默认抠图算法", "默认分字算法", "默认文字识别",
            "原图", "已初始化", "已提取", "总单字数", "操作",
        ])
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().hide()
        table_header = self.table.horizontalHeader()
        table_header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        table_header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        table_header.setSectionResizeMode(self.ACTION_COLUMN, QHeaderView.ResizeMode.Fixed)
        table_header.resizeSection(self.ACTION_COLUMN, 118)
        table_header.setMinimumSectionSize(56)
        self.table.horizontalHeaderItem(self.EXTRACTED_COLUMN).setToolTip("已有有效分字记录的图片张数")
        self.table.horizontalHeaderItem(7).setToolTip("有效分字记录中的单字总数，包含待校对项")
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().setDefaultSectionSize(34)
        self.table.itemSelectionChanged.connect(self.update_selected)
        self.table.cellDoubleClicked.connect(self._open_project_row)
        root.addWidget(self.table, 1)
        self.projects = []
        entry_row = QHBoxLayout()
        entry_row.setSpacing(10)
        self.stage_buttons = []
        algorithm_frame, algorithm_layout = card()
        algorithm_frame.setObjectName("libraryAlgorithmCard")
        algorithm_layout.addWidget(heading("算法调整"))
        algorithm_layout.addWidget(QLabel("调整抠图、分字和文字识别算法", objectName="muted", wordWrap=True), 1)
        algorithm_button = button("算法调整", self.adjust_algorithms, True)
        algorithm_button.setObjectName("algorithmPrimary")
        algorithm_layout.addWidget(algorithm_button)
        create_frame, create_layout = card()
        create_frame.setObjectName("libraryCreateCard")
        create_layout.addWidget(heading("新建字库"))
        create_layout.addWidget(QLabel("创建新的字库项目", objectName="muted", wordWrap=True), 1)
        self.create_button = button("新建字库", self.create, True)
        create_layout.addWidget(self.create_button)
        entry_row.addWidget(create_frame, 1)

        workflow_frame = QFrame(objectName="libraryWorkflowGroup")
        workflow_layout = QVBoxLayout(workflow_frame)
        workflow_layout.setContentsMargins(12, 10, 12, 12)
        workflow_layout.setSpacing(8)
        stages = QHBoxLayout()
        stages.setSpacing(8)
        for index, title, description in (
                (0, "字库添加", "向当前字库增加原图批次"),
                (1, "原图初始化", "去背景、去杂与人工修正"),
                (2, "单字提取", "分字、调框并保存单字图片"),
                ("ocr", "OCR识别", "识别已提取字形、经文核对与审核"),
                (None, "重复字形检查", "检查复制后相同或仅有微小差异的字形"),
                (3, "字形统一", "田字格与几何调整 · 可选"),
                (4, "字库导出", "检查并生成成品字图")):
            frame, layout = card()
            frame.setMinimumHeight(115)
            layout.addWidget(heading(title))
            layout.addWidget(QLabel(description, objectName="muted", wordWrap=True), 1)
            if index is None:
                self.duplicate_button = action = button("进入查重", self.open_duplicate)
            else:
                action = button(f"进入{title}", lambda _, stage=index: self.open_stage(stage), index == 0)
                self.stage_buttons.append(action)
            action.setToolTip(description)
            layout.addWidget(action)
            stages.addWidget(frame, 1)
        workflow_layout.addLayout(stages)
        entry_row.addWidget(workflow_frame, 6)
        entry_row.addWidget(algorithm_frame, 1)
        root.addLayout(entry_row)
        self.note = QLabel()
        root.addWidget(self.note)

    def refresh(self):
        current = self.selected()
        self.projects = []
        self.table.setRowCount(0)
        errors = []
        libraries = self.libraries.resolve()
        self._listed_root = libraries
        if libraries.is_dir():
            for path in sorted(libraries.iterdir(), key=lambda item: item.name.casefold()):
                if path.name.startswith(".") or not (path / "项目数据" / "项目.json").is_file():
                    continue
                try:
                    if path.resolve() != path:
                        continue
                    project = LibraryProject(path)
                    values = (project.name, self._algorithm_name(project, "cleanup"),
                              self._algorithm_name(project, "characters"), self._algorithm_name(project, "ocr"),
                              len(project.originals), 0, 0, 0)
                    self.projects.append(project)
                    row = self.table.rowCount()
                    self.table.insertRow(row)
                    for col, value in enumerate(values):
                        self.table.setItem(row, col, QTableWidgetItem(str(value)))
                    self.table.setCellWidget(row, self.ACTION_COLUMN, self._row_actions(project))
                    self._show_counts(row, project.directory)
                    if project.directory not in self._statistics_ready:
                        self._statistics_pending[project.directory] = project
                except (ValueError, KeyError, OSError) as exc:
                    errors.append(f"{path.name} · {exc}")
        if self.projects:
            self.table.selectRow(next((i for i, item in enumerate(self.projects)
                                      if current and current.directory == item.directory), 0))
        self.note.setText("\n".join(errors))
        self.update_selected()
        self._start_statistics()

    def resume(self):
        if self._listed_root != self.libraries.resolve():
            self.refresh()

    def update_page_counts(self, project, changes, *, removed=()):
        """提交成功后立即更新对应页，并使较早的后台统计失效。"""
        key = project.directory
        counts = self._page_counts.setdefault(key, {})
        counts.update(changes)
        for stem in removed:
            counts.pop(stem, None)
        self._statistics_versions[key] = self._statistics_versions.get(key, 0) + 1
        if key not in self._statistics_ready:
            self._statistics_pending[key] = project
        for row, listed in enumerate(self.projects):
            if listed.directory == key:
                self.table.item(row, self.ORIGINAL_COLUMN).setText(str(len(project.originals)))
                self._show_counts(row, key)
                break
        self.update_selected()
        self._start_statistics()

    def _show_counts(self, row, key):
        counts = self._page_counts.get(key, {})
        sizes = [count for count in counts.values() if count is not None]
        for col, value in enumerate((len(counts), len(sizes), sum(sizes)), self.INITIALIZED_COLUMN):
            item = self.table.item(row, col)
            item.setText(str(value) if key in self._statistics_ready or value else "…")

    def _start_statistics(self):
        if self._statistics_task or not self._statistics_pending:
            return
        selected = self.selected()
        key = selected.directory if selected and selected.directory in self._statistics_pending else next(iter(self._statistics_pending))
        project = self._statistics_pending.pop(key)
        version = self._statistics_versions.get(key, 0)

        def read_counts(task):
            counts = {}
            for original in project.originals:
                if task.isInterruptionRequested():
                    return None
                try:
                    page = project.working_result(original)
                    if not page.is_file():
                        continue
                except (OSError, ValueError):
                    continue
                try:
                    record = load_record(project.characters, page)
                except (OSError, ValueError):
                    record = None
                regions = record.get("regions") if record else None
                counts[original.stem] = len(regions) if isinstance(regions, list) else None
            return key, version, counts

        task = self._statistics_task = CharacterTask(read_counts, self)
        task.completed.connect(self._statistics_loaded)
        task.finished.connect(self._finish_statistics)
        task.start()

    @Slot(object)
    def _statistics_loaded(self, result):
        if result is not None:
            self._accept_statistics(*result)

    def _accept_statistics(self, key, version, counts):
        if counts is None or version != self._statistics_versions.get(key, 0):
            return
        for row, project in enumerate(self.projects):
            if project.directory == key:
                self._page_counts[key] = counts
                self._statistics_ready.add(key)
                self._show_counts(row, key)
                self.update_selected()
                break

    def _finish_statistics(self):
        task, self._statistics_task = self._statistics_task, None
        if task:
            task.deleteLater()
        self._start_statistics()

    def shutdown_statistics(self):
        self._statistics_pending.clear()
        if self._statistics_task:
            self._statistics_task.requestInterruption()
            self._statistics_task.wait()

    @staticmethod
    def _algorithm_name(project, stage):
        binding = project.data["bindings"][stage]
        try:
            return algorithm_info(stage, binding["algorithm"])[0]
        except ValueError:
            return binding.get("display_name", binding["algorithm"])

    def selected(self):
        row = self.table.currentRow()
        return self.projects[row] if 0 <= row < len(self.projects) else None

    def adjust_algorithms(self):
        self.window.show_algorithm_adjustment()

    def _row_actions(self, project):
        actions = QWidget()
        actions.setStyleSheet("QPushButton { min-height: 22px; padding: 0 6px; }")
        layout = QHBoxLayout(actions)
        layout.setContentsMargins(4, 2, 4, 2)
        layout.setSpacing(4)
        layout.addWidget(button("修改", lambda: self.edit_project(project)))
        layout.addWidget(button("删除", lambda: self.delete_project(project)))
        return actions

    def _open_project_row(self, row, column):
        if column != self.ACTION_COLUMN:
            self.open_stage(1, row)

    def update_selected(self):
        project = self.selected()
        available = (False, False, False, False, False, False)
        if project:
            row = self.table.currentRow()
            total = int(self.table.item(row, self.ORIGINAL_COLUMN).text())
            counts = self._page_counts.get(project.directory, {})
            ready = bool(counts)
            extracted = any(count is not None for count in counts.values())
            available = (True, bool(total), bool(ready), bool(extracted), bool(extracted), bool(extracted))
        for control, enabled in zip(self.stage_buttons, available):
            control.setEnabled(enabled and not self.task)
        self.duplicate_button.setEnabled(bool(project and extracted) and not self.task)
        self.create_button.setEnabled(self.task is None)
        for row in range(self.table.rowCount()):
            actions = self.table.cellWidget(row, self.ACTION_COLUMN)
            if actions:
                actions.setEnabled(self.task is None)

    def edit_project(self, project):
        if self.window.library_busy():
            return
        self.table.selectRow(self.projects.index(project))
        names = [item.name for item in self.projects if item is not project]
        dialog = CreateLibraryDialog(self, project=project, unavailable_names=names)
        if dialog.exec():
            self.refresh()
            self.note.setText(f"已保存「{project.name}」的设置。")

    def delete_project(self, project):
        if self.window.library_busy():
            return
        from .desktop import ask_message
        project_dir = project.directory
        self.table.selectRow(self.projects.index(project))
        if not ask_message(self, "删除字库",
                           f"将「{project.name}」的项目目录移入回收站？\n\n"
                           "目录中的原图副本、初始化图、单字和项目数据将一并移入回收站。",
                           "移入回收站", "取消"):
            return
        if (project_dir.resolve() != project_dir or project_dir.parent != self.libraries.resolve()
                or not (project.metadata / "项目.json").is_file()):
            self.note.setText("无法删除字库，项目目录已改变。")
            return
        directory = QFile(str(project_dir))
        if not directory.moveToTrash():
            self.note.setText("无法将字库移入回收站，请检查回收站和目录权限。")
            return
        self._statistics_pending.pop(project_dir, None)
        self._statistics_versions[project_dir] = self._statistics_versions.get(project_dir, 0) + 1
        self._statistics_ready.discard(project_dir)
        self._page_counts.pop(project_dir, None)
        self.refresh()
        self.note.setText(f"「{project.name}」已移入回收站。")

    def open_stage(self, stage, row=None):
        if self.task:
            return
        project = self.projects[row] if row is not None else self.selected()
        if project:
            if stage == "ocr":
                self.window.open_library_stage(project, "ocr")
            elif stage == 0:
                self.add_images(project)
            else:
                self.window.open_library_stage(project, stage - 1)

    def add_images(self, project=None):
        project = project or self.selected()
        if project and not self.task:
            self.open_import(project)

    def open_duplicate(self):
        project = self.selected()
        if project and not self.task:
            self.window.open_library_stage(project, 4)

    def create(self):
        if not self.task:
            self.open_import()

    def open_import(self, project=None):
        self.window._save_card_position()
        self.import_page.open(project)
        self.window.library_title.setVisible(project is not None)
        if project:
            self.window.library_title.setText(f"·  {project.name}")
        self.window.workspace_stack.setCurrentWidget(self.import_page)


class GlyphCanvas(QLabel):
    moved = Signal(float, float)
    clicked = Signal()

    def __init__(self):
        super().__init__("请选择字形")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(200, 170)
        self.setStyleSheet("background:#111820; color:#acbacb;")
        self.image = QImage()
        self.grid = None
        self.drag_start = None
        self.draggable = False

    def display(self, image, grid=None):
        with image.convert("RGBA") as rgba:
            rgba.thumbnail((1000, 1000), Image.Resampling.LANCZOS)
            self.image = QImage(rgba.tobytes(), rgba.width, rgba.height, rgba.width * 4,
                                QImage.Format.Format_RGBA8888).copy()
        self.grid = grid
        self.update()

    def paintEvent(self, event):
        if self.image.isNull():
            super().paintEvent(event)
            return
        size = self.image.size().scaled(self.width() - 18, self.height() - 18, Qt.AspectRatioMode.KeepAspectRatio)
        rect = QRect(QPoint((self.width()-size.width())//2, (self.height()-size.height())//2), size)
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#111820"))
        painter.fillRect(rect, QColor("#fbfaf7"))
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.drawImage(rect, self.image)
        if self.grid:
            width, height = round(rect.width() * self.grid[0]), round(rect.height() * self.grid[1])
            cell = QRect(QPoint(rect.center().x()-width//2, rect.center().y()-height//2), QSize(width, height))
            painter.setPen(QPen(QColor("#c87979"), 1))
            painter.drawRect(cell)
            painter.setPen(QPen(QColor("#c87979"), 1, Qt.PenStyle.DashLine))
            painter.drawLine(cell.left(), cell.center().y(), cell.right(), cell.center().y())
            painter.drawLine(cell.center().x(), cell.top(), cell.center().x(), cell.bottom())
            painter.drawLine(cell.topLeft(), cell.bottomRight())
            painter.drawLine(cell.topRight(), cell.bottomLeft())
        painter.end()

    def mousePressEvent(self, event):
        if self.grid and self.draggable and event.button() == Qt.MouseButton.LeftButton:
            self.drag_start = event.position()
            self.clicked.emit()
        elif event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()
            event.accept()
            return

    def mouseReleaseEvent(self, event):
        if self.drag_start is not None and self.grid and not self.image.isNull():
            delta = event.position() - self.drag_start
            self.drag_start = None
            size = self.image.size().scaled(self.width()-18, self.height()-18, Qt.AspectRatioMode.KeepAspectRatio)
            self.moved.emit(delta.x() * 100 / max(1, size.width()*self.grid[0]),
                            delta.y() * 100 / max(1, size.height()*self.grid[1]))


class GlyphCompareCard(QFrame):
    """整体比较区中使用统一画布的紧凑字形卡片。"""

    selected = Signal(object)

    def __init__(self, glyph, parent=None):
        super().__init__(parent)
        self.glyph = glyph
        self.setObjectName("glyphCompareCard")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(4)
        self.canvas = GlyphCanvas()
        self.canvas.setMinimumSize(112, 90)
        self.canvas.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.canvas.setCursor(Qt.CursorShape.PointingHandCursor)
        self.canvas.clicked.connect(lambda: self.selected.emit(self.glyph))
        layout.addWidget(self.canvas, 1)
        self.title = QLabel(glyph.label)
        self.setToolTip(glyph.path.name)
        self.title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.title.setWordWrap(True)
        self.title.setObjectName("muted")
        layout.addWidget(self.title)
        self.set_selected(False)

    def set_selected(self, selected):
        self.setProperty("selected", bool(selected))
        self.style().unpolish(self)
        self.style().polish(self)

    def display(self, image, grid):
        self.canvas.display(image, grid)


class GlyphStage(QWidget):
    def __init__(self, window, export=False):
        super().__init__(window)
        self.window = window
        self.project = None
        self.export = export
        self.task = None
        self.preview_worker = None
        self.pending_preview = None
        self.preview_cache = OrderedDict()
        self.items = []
        self.visible_glyphs = []
        self.issues = []
        self.current = None
        self.last_saved = None
        self.undo = []
        self.group = 0
        self.cards = {}
        self.coordinated_ids = set()
        root = QVBoxLayout(self)
        body = QHBoxLayout()
        settings, controls = card()
        settings.setFixedWidth(292)
        controls.addWidget(heading("导出设置" if export else "字形调整"))
        self.form = QFormLayout()
        self.form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        controls.addLayout(self.form)
        self.fields = {}
        self.timer = QTimer(self, singleShot=True, interval=75)
        self.timer.timeout.connect(self.update_current_preview)
        if export:
            self.destination = QLineEdit(readOnly=True)
            self.form.addRow("目标目录", self.destination)
            controls.addWidget(button("更改导出目录", self.choose_destination))
            self.coordinated = NoWheelComboBox()
            self.coordinated.addItem("已统一字形优先", True)
            self.coordinated.addItem("原提取字形", False)
            self.coordinated.currentIndexChanged.connect(self.filter_items)
            self.form.addRow("字形来源", self.coordinated)
            self.scope = NoWheelComboBox()
            self.scope.addItem("全字库 · 已确认", True)
            self.scope.addItem("全字库 · 所有单字", False)
            self.scope.currentIndexChanged.connect(self.filter_items)
            self.form.addRow("导出范围", self.scope)
            self.conflict = NoWheelComboBox()
            for label, value in (("询问是否覆盖", "ask"), ("跳过同名", "skip"), ("覆盖同名", "overwrite")):
                self.conflict.addItem(label, value)
            self.form.addRow("遇到同名文件", self.conflict)
        else:
            self.current_label = QLabel()
            controls.addWidget(self.current_label)
            self.grid_w, self.grid_h = spin(1, 30000, 600), spin(1, 30000, 600)
            basics = ("scale", "rotation", "x", "y")
            advanced = QWidget()
            advanced_form = QFormLayout(advanced)
            advanced_form.setContentsMargins(0, 0, 0, 0)
            for key, label, low, high in (
                ("scale", "等比缩放（%）", 5, 500), ("rotation", "旋转（°）", -180, 180),
                ("x", "水平移动（%）", -100, 100), ("y", "垂直移动（%）", -100, 100),
                ("stretch_x", "水平拉伸（%）", 5, 500), ("stretch_y", "垂直拉伸（%）", 5, 500),
                ("shear", "斜切（%）", -80, 80), ("perspective", "透视（%）", -80, 80)):
                control = self.fields[key] = spin(low, high, TRANSFORM[key])
                control.valueChanged.connect(self.update_timer)
                (self.form if key in basics else advanced_form).addRow(label, control)
            for label, field in (("田字格宽度（像素）", self.grid_w), ("田字格高度（像素）", self.grid_h)):
                advanced_form.addRow(label, field)
                field.valueChanged.connect(self.update_timer)
            toggle = button("变形与田字格设置", advanced.setVisible)
            toggle.setCheckable(True)
            controls.addWidget(toggle)
            controls.addWidget(advanced)
            advanced.hide()
            self.adjustment_panel = advanced
            row = QHBoxLayout()
            row.addWidget(button("撤销", self.undo_adjustment))
            row.addWidget(button("恢复原字形", self.reset_adjustment))
            controls.addLayout(row)
            self.undo_shortcut = QShortcut(QKeySequence.Undo, self)
            self.undo_shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            self.undo_shortcut.activated.connect(self.undo_adjustment)
            controls.addWidget(button("批量统一剩余字形", self.start_coordination))
        self.summary = QLabel(wordWrap=True)
        controls.addWidget(self.summary)
        controls.addStretch(1)
        self.action = button("导出单字" if export else "保存调整",
                             self.start_export if export else self.save_glyph, True)
        controls.addWidget(self.action)
        if not export:
            controls.addWidget(button("前往字库导出", self.open_export))
        self.settings_panel = settings
        body.addWidget(settings)
        center, view = card()
        bar = QHBoxLayout()
        bar.addWidget(heading("导出预览" if export else "字形对照"))
        bar.addStretch()
        self.search = QLineEdit()
        self.search.setPlaceholderText("查找文字或文件名")
        self.search.textChanged.connect(self.filter_items)
        if not export:
            bar.addWidget(self.search)
        view.addLayout(bar)
        self.grid = QGridLayout()
        self.grid.setSpacing(8)
        view.addLayout(self.grid, 1)
        self.export_counts = QLabel(wordWrap=True)
        if export:
            view.addWidget(self.export_counts)
        navigation = QHBoxLayout()
        self.prev = button("上一组", lambda: self.change_group(-1))
        self.next = button("下一组", lambda: self.change_group(1))
        self.group_label = QLabel()
        navigation.addWidget(self.prev)
        navigation.addWidget(self.next)
        navigation.addWidget(self.group_label)
        navigation.addStretch()
        view.addLayout(navigation)
        body.addWidget(center, 1)
        root.addLayout(body, 1)
        footer = QHBoxLayout()
        self.note = QLabel(wordWrap=True)
        footer.addWidget(self.note, 1)
        self.progress = QProgressBar()
        self.cancel = button("取消任务", self.cancel_export)
        for widget in (self.progress, self.cancel):
            widget.hide()
            footer.addWidget(widget)
        root.addLayout(footer)

    def load(self, project):
        self.project = project
        self.current = None
        self.pending_preview = None
        self.items = []
        self.visible_glyphs = []
        self.issues = []
        self.group = 0
        self.preview_cache.clear()
        self.refresh_group()
        spec = project.spec
        self.summary.setText(f"{spec['format'].upper()} · {spec['dpi']} DPI\n{spec['width']} × {spec['height']} 像素")
        if self.export:
            self.destination.setText(str(project.exported))
        else:
            self.grid_w.setMaximum(spec["width"])
            self.grid_h.setMaximum(spec["height"])

        def run(task):
            issues = []
            task.report(0, "正在查找字库单字")
            glyphs = list(project.glyphs(issues))
            task.report(70, "正在读取字形状态")
            coordinated = {glyph.uid for glyph in glyphs if project.coordinated_path(glyph)}
            return {"glyphs": glyphs, "issues": issues, "coordinated": coordinated}

        self.start_task(run, self.load_done)

    def load_done(self, result):
        self.finish_task()
        if "error" in result:
            self.note.setText(result["error"])
            return
        self.items, self.issues = result["glyphs"], result["issues"]
        self.coordinated_ids = result["coordinated"]
        self.filter_items()

    def settings(self):
        return ({key: value.value() for key, value in self.fields.items()},
                (self.grid_w.value(), self.grid_h.value()))

    def can_leave(self):
        if self.task:
            return False
        if self.export or self.current is None or self.settings() == self.last_saved:
            return True
        from .desktop import ask_message
        if ask_message(self, "字形尚未保存", "当前调整尚未保存，是否丢弃？", "丢弃调整", "继续编辑"):
            self.apply_settings(*self.last_saved)
            return True
        return False

    def filter_items(self, *_):
        if not self.project or self.task:
            return
        query = self.search.text().strip().casefold()
        visible = ([glyph for glyph in self.items if not self.scope.currentData() or glyph.status == "已确认"]
                   if self.export else [glyph for glyph in self.items
                       if query in f"{glyph.label} {glyph.path.name}".casefold()])
        if not self.export and self.current not in visible and not self.can_leave():
            return
        self.visible_glyphs = visible
        self.group = visible.index(self.current) // self.group_size if self.current in visible else 0
        self.refresh_group()

    @property
    def group_size(self):
        return 4 if self.export else 6

    def change_group(self, delta):
        if not self.can_leave():
            return
        self.current = None
        self.group += delta
        self.refresh_group()

    def refresh_group(self):
        self.timer.stop()
        for tile in self.cards.values():
            self.grid.removeWidget(tile)
            tile.hide()
            tile.deleteLater()
        self.cards.clear()
        start = self.group * self.group_size
        shown = self.visible_glyphs[start:start + self.group_size]
        columns = 4 if self.export else 3
        for col in range(columns):
            self.grid.setColumnStretch(col, 1)
        for row in range(1 if self.export else 2):
            self.grid.setRowStretch(row, 1)
        for index, glyph in enumerate(shown):
            tile = GlyphCompareCard(glyph)
            if self.export:
                tile.title.setText(f"{glyph.path.stem}.{self.project.spec['format']}")
            else:
                tile.selected.connect(self.select_glyph)
                tile.canvas.moved.connect(lambda x, y, item=glyph: self.move_glyph(item, x, y))
            self.grid.addWidget(tile, index // columns, index % columns)
            self.cards[glyph.uid] = tile
        groups = (len(self.visible_glyphs) + self.group_size - 1) // self.group_size
        self.prev.setEnabled(self.group > 0)
        self.next.setEnabled(self.group + 1 < groups)
        self.group_label.setText(f"第 {self.group + 1} 组 / 共 {groups} 组" if groups else "暂无可预览的单字")
        self.action.setEnabled(bool(shown) and self.task is None)
        if self.export:
            unified = sum(glyph.uid in self.coordinated_ids for glyph in self.visible_glyphs) if self.coordinated.currentData() else 0
            total = len(self.visible_glyphs)
            self.export_counts.setText(f"将导出 {total} 字        使用统一字形 {unified} 字        "
                                       f"使用原提取字形 {total - unified} 字        "
                                       f"跳过待校对 {len(self.items) - total} 字")
        else:
            self.current = self.current if self.current in shown else None
            if shown and not self.current:
                self.select_glyph(shown[0], redraw=False)
            elif self.current:
                self.highlight_current()
            else:
                self.current_label.clear()
        self.request_previews(shown)

    def highlight_current(self):
        for tile in self.cards.values():
            selected = tile.glyph == self.current
            tile.set_selected(selected)
            tile.canvas.draggable = selected

    def select_glyph(self, glyph, redraw=True):
        if glyph == self.current or not self.can_leave():
            return
        previous = self.current
        self.current = glyph
        spec = self.project.spec
        saved = self.project.coordinate_record(glyph)
        self.last_saved = (saved.get("transform", TRANSFORM),
                           tuple(saved.get("grid", [spec["width"], spec["height"]])))
        self.apply_settings(*self.last_saved)
        self._displayed_adjustment = self.last_saved
        self.undo.clear()
        self.current_label.setText(f"当前字 · {glyph.label}")
        self.highlight_current()
        if redraw:
            self.request_previews([item for item in (previous, glyph) if item and item.uid in self.cards])

    def apply_settings(self, transform, grid):
        for key, control in self.fields.items():
            control.setValue(transform[key])
        self.grid_w.setValue(grid[0])
        self.grid_h.setValue(grid[1])
        self.timer.stop()

    def reset_adjustment(self):
        if self.current:
            self.apply_settings(TRANSFORM, (self.project.spec["width"], self.project.spec["height"]))
            self.update_current_preview()

    def move_glyph(self, glyph, x, y):
        if glyph == self.current and not self.task:
            self.fields["x"].setValue(round(self.fields["x"].value() + x))
            self.fields["y"].setValue(round(self.fields["y"].value() + y))

    def update_timer(self):
        if self.current and not self.task:
            self.timer.start()

    def undo_adjustment(self):
        if self.undo and not self.task:
            transform, grid = self.undo.pop()
            self.apply_settings(transform, grid)
            self._displayed_adjustment = (transform, grid)
            self.update_current_preview()

    def update_current_preview(self):
        if self.current and not self.task:
            values = self.settings()
            if values != self._displayed_adjustment:
                self.undo.append(self._displayed_adjustment)
                self._displayed_adjustment = values
            self.request_previews([self.current])

    def request_previews(self, glyphs):
        pending = {item[0].uid: item for item in self.pending_preview or ()}
        use_coordinated = not self.export or self.coordinated.currentData()
        for glyph in glyphs:
            tile = self.cards[glyph.uid]
            adjustment = self.settings() if not self.export and glyph == self.current else None
            key = (glyph.uid, use_coordinated, repr(adjustment))
            tile.preview_key = key
            if key in self.preview_cache:
                image, grid = self.preview_cache[key]
                tile.canvas.image, tile.canvas.grid = image, grid
                tile.canvas.update()
                self.preview_cache.move_to_end(key)
                pending.pop(glyph.uid, None)
            else:
                pending[glyph.uid] = (glyph, key, adjustment, use_coordinated)
        pending = [item for uid, item in pending.items() if uid in self.cards]
        self.pending_preview = pending or None
        if self.pending_preview and not self.preview_worker:
            self.start_preview()

    def start_preview(self):
        from .exporting import read_text_image
        pending = self.pending_preview
        self.pending_preview = None
        project, export = self.project, self.export
        size = (project.spec["width"], project.spec["height"])

        def run(task):
            results = []
            for glyph, key, adjustment, use_coordinated in pending:
                if adjustment:
                    transform, grid = adjustment
                else:
                    saved = project.coordinate_record(glyph) if use_coordinated else {}
                    transform, grid = saved.get("transform", TRANSFORM), tuple(saved.get("grid", size))
                try:
                    ready = project.coordinated_path(glyph) if use_coordinated and adjustment is None else None
                    image = read_text_image(ready) if ready else render_glyph(
                        glyph.path, size, grid, transform, glyph.margin, preview_limit=520)
                    with image:
                        image.thumbnail((520, 520), Image.Resampling.LANCZOS)
                        preview = image.toqimage()
                    ratio = None if export else (grid[0] / size[0], grid[1] / size[1])
                    results.append((glyph.uid, key, preview, ratio, ""))
                except (OSError, ValueError) as exc:
                    results.append((glyph.uid, key, QImage(), None, str(exc)))
            return project.directory, results

        worker = self.preview_worker = CharacterTask(run, self)
        worker.completed.connect(self.show_previews)
        worker.failed.connect(self.note.setText)
        worker.finished.connect(self.preview_finished)
        worker.finished.connect(worker.deleteLater)
        worker.start()

    def show_previews(self, result):
        directory, results = result
        if self.project.directory != directory:
            return
        for uid, key, image, grid, error in results:
            tile = self.cards.get(uid)
            if not tile or getattr(tile, "preview_key", None) != key:
                continue
            tile.canvas.image, tile.canvas.grid = image, grid
            tile.canvas.setText("无法预览" if error else "")
            tile.canvas.setToolTip(error)
            tile.canvas.update()
            if not error:
                self.preview_cache[key] = image, grid
        while len(self.preview_cache) > 36:
            self.preview_cache.popitem(last=False)

    def preview_finished(self):
        self.preview_worker = None
        if self.pending_preview:
            self.start_preview()

    def open_export(self):
        if self.can_leave():
            self.window.open_library_stage(self.project, 3)

    def save_glyph(self):
        if not self.current or self.task:
            return
        glyph, project = self.current, self.project
        transform, grid = self.settings()
        size = (project.spec["width"], project.spec["height"])

        def run(task):
            task.report(10, "正在渲染当前字形")
            with render_glyph(glyph.path, size, grid, transform, glyph.margin) as image:
                task.report(80, "正在保存当前字形")
                project.save_coordinated(glyph, image, transform, grid)
            return {"saved": True}

        def done(result):
            self.finish_task()
            if result.get("saved"):
                self.last_saved = transform, grid
                self.coordinated_ids.add(glyph.uid)
                self.preview_cache.pop((glyph.uid, True, "None"), None)
                self._displayed_adjustment = self.last_saved
                self.request_previews([glyph])
                self.note.setText("已保存当前字形。")
            elif "error" in result:
                self.note.setText(result["error"])

        self.start_task(run, done)

    def start_coordination(self):
        if not self.project or self.task or not self.current:
            return
        project = self.project
        work = [glyph for glyph in self.items if glyph.uid not in self.coordinated_ids]
        if not work:
            self.note.setText("所有字形均已有统一稿。")
            return
        from .desktop import ask_message
        transform, grid = self.settings()
        if not ask_message(self, "批量统一字形",
                           f"用当前田字格和变换参数处理剩余 {len(work)} 个字形？", "开始统一", "取消"):
            return
        size = (project.spec["width"], project.spec["height"])
        def run(task):
            completed, errors = [], []
            for index, glyph in enumerate(work):
                if task.isInterruptionRequested():
                    break
                task.progress.emit(round(index * 100 / len(work)), f"统一 {index + 1}/{len(work)} · {glyph.path.name}")
                try:
                    with render_glyph(glyph.path, size, grid, transform, glyph.margin) as pixels:
                        if task.isInterruptionRequested():
                            break
                        project.save_coordinated(glyph, pixels, transform, grid)
                    completed.append(glyph.uid)
                except (OSError, ValueError) as exc:
                    errors.append(f"{glyph.path.name} · {exc}")
            return {"count": len(completed), "completed": completed, "errors": errors,
                    "cancelled": task.isInterruptionRequested()}
        self.start_task(run, self.coordination_done)

    def coordination_done(self, result):
        self.finish_task()
        self.coordinated_ids.update(result.get("completed", ()))
        self.preview_cache.clear()
        self.refresh_group()
        self.note.setText(result.get("error") or
                          f"{'已停止' if result.get('cancelled') else '统一完成'} · 保存 {result['count']} 字 · "
                          f"失败 {len(result['errors'])} 字")
        if result.get("errors"):
            from .desktop import show_message
            from PySide6.QtWidgets import QMessageBox
            show_message(self, QMessageBox.Icon.Warning, "部分字形未完成", "\n".join(result["errors"][:12]))

    def choose_destination(self):
        from .desktop import choose_directory
        path = choose_directory(self, "选择字库导出目录", Path(self.destination.text()))
        if path:
            self.destination.setText(path)

    def start_export(self):
        if self.task:
            return
        if self.issues:
            from .desktop import ask_message
            if not ask_message(self, "部分字形需要核对",
                    "\n".join(self.issues[:10]) + "\n\n是否导出其余可用字形？", "导出可用字形", "返回核对"):
                return
        selected = list(self.visible_glyphs)
        if not selected:
            self.note.setText("当前范围没有可导出的字形。")
            return
        project, destination = self.project, Path(self.destination.text())
        coordinated, conflict = self.coordinated.currentData(), self.conflict.currentData()
        if conflict == "ask":
            from .desktop import ask_message
            existing = sum((destination / f"{glyph.path.stem}.{project.spec['format']}").is_file()
                           for glyph in selected)
            if existing and not ask_message(self, "导出文件已存在",
                                              f"目标目录有 {existing} 个同名文件，是否覆盖？",
                                              "覆盖同名文件", "取消"):
                return
            conflict = "overwrite" if existing else "stop"
        def run(task):
            result = export_library(project, selected, destination, coordinated, conflict, task.report)
            write_json(project.metadata / "最近导出.json", result)
            return result
        self.start_task(run, self.export_done)

    def start_task(self, run, finished):
        self.task = CharacterTask(run, self)
        self.task.progress.connect(lambda value, message: (self.progress.setValue(value), self.note.setText(message)))
        self.task.completed.connect(finished)
        self.task.failed.connect(lambda error: finished({"error": error}))
        self.task.finished.connect(self.task.deleteLater)
        self.timer.stop()
        self.action.setEnabled(False)
        if self.export:
            self.action.setText("正在导出" if self.items else "正在读取")
        self.settings_panel.setEnabled(False)
        self.search.setEnabled(False)
        self.prev.setEnabled(False)
        self.next.setEnabled(False)
        for card in self.cards.values():
            card.setEnabled(False)
        self.progress.setValue(0)
        self.progress.show()
        self.cancel.show()
        self.task.start()

    def finish_task(self):
        self.task.wait()
        self.task = None
        self.progress.hide()
        self.cancel.hide()
        self.action.setEnabled(bool(self.visible_glyphs))
        if self.export:
            self.action.setText("导出单字")
        self.settings_panel.setEnabled(True)
        self.search.setEnabled(True)
        self.prev.setEnabled(self.group > 0)
        self.next.setEnabled((self.group + 1) * self.group_size < len(self.visible_glyphs))
        for card in self.cards.values():
            card.setEnabled(True)

    def export_done(self, result):
        self.finish_task()
        if result.get("cancelled"):
            self.note.setText("导出已取消")
        elif "error" in result:
            self.note.setText(result["error"])
        else:
            self.note.setText(f"已导出 {result['count']} 张 · 跳过 {result['skipped']} 张 · {result['folder']}")

    def cancel_export(self):
        if self.task:
            self.task.requestInterruption()
