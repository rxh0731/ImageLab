
"""字库制作流程的桌面页面。"""
from __future__ import annotations

from pathlib import Path

from PIL import Image
from PySide6.QtCore import QFile, Qt, Signal, QPoint, QRect, QSize, QTimer
from PySide6.QtGui import QImage, QPainter, QColor, QPen
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QDialog, QFormLayout, QFrame,
    QHBoxLayout, QHeaderView, QLabel, QLineEdit, QListWidget, QListWidgetItem, QProgressBar,
    QPushButton, QScrollArea, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget, QGridLayout)

from .character_workspace import CharacterTask
from .library_project import (ALGORITHMS, FORMATS, LEGACY_ALGORITHM_ALIASES, LibraryProject,
                              algorithm_info, algorithm_parameters, validate_name, validate_spec, write_json)
from .library_render import TRANSFORM, export_library, render_glyph
from .widgets import NoWheelComboBox, NoWheelDoubleSpinBox, NoWheelSpinBox


def spin(low, high, value):
    field = NoWheelSpinBox()
    field.setRange(low, high)
    field.setValue(value)
    return field


def card():
    frame = QFrame(objectName="libraryCard")
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(14, 12, 14, 12)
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
    def __init__(self, parent, project=None, unavailable_names=()):
        super().__init__(parent)
        self.project = project
        self.unavailable_names = {name.casefold() for name in unavailable_names}
        self.setWindowTitle(f"修改字库 · {project.name}" if project else "新建字库项目")
        self.setMinimumWidth(550)
        root = QVBoxLayout(self)
        root.addWidget(heading("字库规格"))
        form = QFormLayout()
        self.name = QLineEdit()
        self.format = NoWheelComboBox()
        self.format.addItems([fmt.upper() for fmt in FORMATS])
        self.format.setToolTip("PNG 支持透明。TIFF 与 PSD 可加白底图层。JPG 使用白底。")
        self.dpi = spin(1, 4800, 300)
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
        form.addRow(self.white)
        root.addLayout(form)
        if project is None:
            root.addWidget(heading("导入原图"))
            source_row = QHBoxLayout()
            self.source = QLineEdit()
            self.source.setReadOnly(True)
            source_row.addWidget(self.source, 1)
            source_row.addWidget(button("浏览", self.browse))
            root.addLayout(source_row)
            self.recursive = QCheckBox("遍历子目录")
            root.addWidget(self.recursive)
        algorithm_form = QFormLayout()
        self.algorithms = {}
        for stage, label in (("cleanup", "抠图算法"), ("characters", "分字算法")):
            combo = NoWheelComboBox()
            for identity, (name, _) in ALGORITHMS[stage].items():
                combo.addItem(name, identity)
            self.algorithms[stage] = combo
            algorithm_form.addRow(label, combo)
        root.addLayout(algorithm_form)
        if project:
            self.load_settings(project)
            self.use_current_character_params = QCheckBox("采用所选分字算法的当前参数")
            self.use_current_character_params.setToolTip("从“算法调整”载入已保存的分字参数，用于下次分字。")
            algorithm_form.addRow(self.use_current_character_params)
        self.error = QLabel()
        self.error.setWordWrap(True)
        root.addWidget(self.error)
        actions = QHBoxLayout()
        actions.addStretch()
        actions.addWidget(button("取消", self.reject))
        actions.addWidget(button("保存修改" if project else "创建并导入", self.validate, True))
        root.addLayout(actions)

    def load_settings(self, project):
        self.name.setText(project.name)
        spec = project.spec
        self.format.setCurrentText(spec["format"].upper())
        self.dpi.setValue(spec["dpi"])
        self.pixels[0].setValue(spec["width"])
        self.pixels[1].setValue(spec["height"])
        self.white.setChecked(spec.get("white", False))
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

    def validate(self):
        try:
            name = validate_name(self.name.text())
            if name.casefold() in self.unavailable_names:
                raise ValueError("已有同名字库，请使用其他名称。")
            if self.project is None and not self.source.text():
                raise ValueError("请选择原图目录。")
            if self.project:
                bindings = {
                    stage: {**self.project.data["bindings"][stage], "algorithm": identity}
                    for stage, identity in self.selected_algorithms().items()
                }
                if self.use_current_character_params.isChecked():
                    characters = bindings["characters"]
                    defaults = algorithm_parameters("characters", characters["algorithm"])
                    characters["params"] = {**characters["params"], **defaults}
                self.project.update_settings(name, self.specification(), bindings)
            else:
                validate_spec(self.specification())
        except (OSError, ValueError) as exc:
            self.error.setText(str(exc))
            return
        self.accept()

    def specification(self):
        fmt = self.format.currentText().lower()
        return {"format": fmt, "dpi": self.dpi.value(),
                "width": self.pixels[0].value(), "height": self.pixels[1].value(),
                "white": fmt in ("tif", "psd") and self.white.isChecked()}

    def selected_algorithms(self):
        return {stage: combo.currentData() for stage, combo in self.algorithms.items()}

    def selection(self):
        return (self.name.text(), Path(self.source.text()), self.recursive.isChecked(),
                self.specification(), self.selected_algorithms())


class AddImagesDialog(QDialog):
    def __init__(self, parent, project):
        super().__init__(parent)
        self.setWindowTitle(f"字库添加 · {project.name}")
        root = QVBoxLayout(self)
        root.addWidget(heading("向当前字库添加原图"))
        row = QHBoxLayout()
        self.source = QLineEdit()
        self.source.setReadOnly(True)
        row.addWidget(self.source, 1)
        row.addWidget(button("浏览", self.browse))
        root.addLayout(row)
        self.recursive = QCheckBox("遍历子目录")
        root.addWidget(self.recursive)
        self.note = QLabel("新增图片只进入“原图”目录，后续从“原图初始化”阶段处理。")
        self.note.setWordWrap(True)
        root.addWidget(self.note)
        actions = QHBoxLayout()
        actions.addStretch()
        actions.addWidget(button("取消", self.reject))
        actions.addWidget(button("添加原图", self.accept, True))
        root.addLayout(actions)

    def browse(self):
        from .desktop import choose_directory
        path = choose_directory(self, "选择需要添加的原图目录")
        if path:
            self.source.setText(path)

    def selection(self):
        return Path(self.source.text()), self.recursive.isChecked()


class ProjectHome(QWidget):
    DIMENSION_COLUMN = 3
    ORIGINAL_COLUMN = 6
    INITIALIZED_COLUMN = 7
    EXTRACTED_COLUMN = 8
    ACTION_COLUMN = 10

    def __init__(self, window, libraries):
        super().__init__(window)
        self.window = window
        self.libraries = libraries
        self.task = None
        root = QVBoxLayout(self)
        root.setSpacing(12)
        header = QHBoxLayout()
        header.addWidget(heading("字库项目"))
        header.addStretch()
        header.addWidget(button("算法调整", self.adjust_algorithms))
        root.addLayout(header)
        self.table = QTableWidget(0, 11)
        self.dimension_unit = "mm"
        self.table.setHorizontalHeaderLabels([
            "字库名称", "抠图算法", "分字算法", "单字尺寸（毫米）", "单字格式",
            "DPI", "原图", "已初始化", "单字提取", "总单字数", "操作",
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
        table_header.setSectionsClickable(True)
        table_header.sectionClicked.connect(self._header_clicked)
        self.table.horizontalHeaderItem(self.DIMENSION_COLUMN).setToolTip("点击切换毫米和像素")
        self.table.horizontalHeaderItem(self.EXTRACTED_COLUMN).setToolTip("已有有效分字记录的图片张数")
        self.table.horizontalHeaderItem(9).setToolTip("有效分字记录中的单字总数，包含待校对项")
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().setDefaultSectionSize(34)
        self.table.itemSelectionChanged.connect(self.update_selected)
        self.table.cellDoubleClicked.connect(self._open_project_row)
        root.addWidget(self.table, 1)
        self.projects = []
        stages = QHBoxLayout()
        self.stage_buttons = []
        create_frame, create_layout = card()
        create_frame.setObjectName("libraryCreateCard")
        create_layout.addWidget(heading("新建字库"))
        create_layout.addWidget(QLabel("创建新的字库项目"))
        self.create_button = button("新建字库", self.create, True)
        create_layout.addWidget(self.create_button)
        stages.addWidget(create_frame, 1)
        for index, (title, description) in enumerate((
                ("字库添加", "向当前字库增加原图批次"), ("原图初始化", "去背景、去杂与人工修正"),
                ("单字提取", "分字、识别与校对"), ("字形统一", "田字格与几何调整 · 可选"),
                ("字库导出", "检查并生成成品字图"))):
            frame, layout = card()
            frame.setMinimumHeight(115)
            layout.addWidget(heading(title))
            layout.addWidget(QLabel(description))
            action = button(f"进入{title}", lambda _, stage=index: self.open_stage(stage), index == 0)
            layout.addWidget(action)
            self.stage_buttons.append(action)
            stages.addWidget(frame, 1)
        root.addLayout(stages)
        self.progress = QProgressBar()
        self.progress.hide()
        root.addWidget(self.progress)
        self.note = QLabel()
        root.addWidget(self.note)

    def refresh(self):
        current = self.selected()
        self.projects = []
        self.table.setRowCount(0)
        errors = []
        libraries = self.libraries.resolve()
        if libraries.is_dir():
            for path in sorted(libraries.iterdir(), key=lambda item: item.name.casefold()):
                if path.name.startswith(".") or not (path / "项目数据" / "项目.json").is_file():
                    continue
                try:
                    if path.resolve() != path:
                        continue
                    project = LibraryProject(path)
                    spec = project.spec
                    pages = project.cleanup_inputs()
                    extracted_pages, character_count = project.extraction_counts(pages)
                    values = (project.name, self._algorithm_name(project, "cleanup"),
                              self._algorithm_name(project, "characters"), self._format_dimension(spec),
                              spec["format"].upper(), spec["dpi"], len(project.originals), len(pages),
                              extracted_pages, character_count)
                    self.projects.append(project)
                    row = self.table.rowCount()
                    self.table.insertRow(row)
                    for col, value in enumerate(values):
                        self.table.setItem(row, col, QTableWidgetItem(str(value)))
                    self.table.setCellWidget(row, self.ACTION_COLUMN, self._row_actions(project))
                except (ValueError, KeyError, OSError) as exc:
                    errors.append(f"{path.name} · {exc}")
        if self.projects:
            self.table.selectRow(next((i for i, item in enumerate(self.projects)
                                      if current and current.directory == item.directory), 0))
        self.note.setText("；".join(errors) if errors else str(self.libraries))
        self.update_selected()

    @staticmethod
    def _algorithm_name(project, stage):
        binding = project.data["bindings"][stage]
        try:
            return algorithm_info(stage, binding["algorithm"])[0]
        except ValueError:
            return binding.get("display_name", binding["algorithm"])

    def _format_dimension(self, spec):
        """按当前表头单位格式化字库单字尺寸。"""
        width, height = spec["width"], spec["height"]
        if self.dimension_unit == "px":
            return f"{width} × {height} 像素"
        dpi = spec["dpi"]
        return f"{width * 25.4 / dpi:.2f} × {height * 25.4 / dpi:.2f} 毫米"

    def _header_clicked(self, section):
        if section != self.DIMENSION_COLUMN:
            return
        self.dimension_unit = "px" if self.dimension_unit == "mm" else "mm"
        unit = "像素" if self.dimension_unit == "px" else "毫米"
        self.table.horizontalHeaderItem(section).setText(f"单字尺寸（{unit}）")
        for row, project in enumerate(self.projects):
            self.table.item(row, section).setText(self._format_dimension(project.spec))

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
        available = (False, False, False, False, False)
        if project:
            row = self.table.currentRow()
            total = int(self.table.item(row, self.ORIGINAL_COLUMN).text())
            ready = int(self.table.item(row, self.INITIALIZED_COLUMN).text())
            extracted = int(self.table.item(row, self.EXTRACTED_COLUMN).text())
            available = (True, bool(total), bool(ready), bool(extracted), bool(extracted))
        for control, enabled in zip(self.stage_buttons, available):
            control.setEnabled(enabled and not self.task)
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
        self.refresh()
        self.note.setText(f"「{project.name}」已移入回收站。")

    def open_stage(self, stage, row=None):
        if self.task:
            return
        project = self.projects[row] if row is not None else self.selected()
        if project:
            if stage == 0:
                self.add_images(project)
            else:
                self.window.open_library_stage(project, stage - 1)

    def add_images(self, project=None):
        project = project or self.selected()
        if not project or self.task:
            return
        dialog = AddImagesDialog(self, project)
        if not dialog.exec():
            return
        source, recursive = dialog.selection()
        if not str(source):
            return
        def add_job(task):
            return project.add_images(source, recursive, task.report)
        self.progress.setValue(0)
        self.progress.show()
        self.task = CharacterTask(add_job, self)
        self.task.progress.connect(lambda value, message: (self.progress.setValue(value), self.note.setText(message)))
        self.task.completed.connect(lambda count: self.add_done(project, count))
        self.task.failed.connect(self.import_failed)
        self.task.finished.connect(self.task.deleteLater)
        self.update_selected()
        self.task.start()

    def add_done(self, project, count):
        self.task = None
        self.progress.hide()
        self.refresh()
        self.note.setText(f"已向 {project.name} 添加 {count} 张原图，请进入原图初始化。")

    def create(self):
        if self.task:
            return
        dialog = CreateLibraryDialog(self, unavailable_names=[p.name for p in self.projects])
        if not dialog.exec():
            return
        name, source, recursive, spec, algorithms = dialog.selection()
        bindings = {}
        for stage, identity in algorithms.items():
            params = algorithm_parameters(stage, identity)
            template = "算法默认参数"
            bindings[stage] = {"algorithm": identity, "template": template, "params": params}

        def import_job(task):
            return LibraryProject.create(self.libraries, name, source, recursive, spec, bindings, task.report)
        self.progress.setValue(0)
        self.progress.show()
        self.task = CharacterTask(import_job, self)
        self.task.progress.connect(lambda value, message: (self.progress.setValue(value), self.note.setText(message)))
        self.task.completed.connect(self.import_done)
        self.task.failed.connect(self.import_failed)
        self.task.finished.connect(self.task.deleteLater)
        self.update_selected()
        self.task.start()

    def import_done(self, project):
        self.task = None
        self.progress.hide()
        self.refresh()
        if isinstance(project, LibraryProject):
            self.window.open_library_stage(project, 0)

    def import_failed(self, message):
        self.task = None
        self.progress.hide()
        self.update_selected()
        self.note.setText(message)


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
        if self.grid and event.button() == Qt.MouseButton.LeftButton:
            self.drag_start = event.position()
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
        self.canvas.setFixedSize(176, 176)
        self.canvas.setCursor(Qt.CursorShape.PointingHandCursor)
        self.canvas.clicked.connect(lambda: self.selected.emit(self.glyph))
        layout.addWidget(self.canvas, 0, Qt.AlignmentFlag.AlignCenter)
        self.title = QLabel(f"{glyph.label} · {glyph.page}")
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
        self.project = None
        self.export = export
        self.task = None
        self.items = []
        self.issues = []
        self.last_saved = None
        self.current = None
        self.undo = []
        root = QVBoxLayout(self)
        self.title = heading("字库导出" if export else "字形统一")
        root.addWidget(self.title)
        body = QHBoxLayout()
        left, left_box = card()
        left_box.addWidget(heading("字形列表"))
        self.search = QLineEdit()
        self.search.setPlaceholderText("查找文字或文件名")
        self.search.textChanged.connect(self.filter_items)
        left_box.addWidget(self.search)
        self.list = QListWidget()
        self.list.currentItemChanged.connect(self.select)
        left_box.addWidget(self.list)
        left.setMaximumWidth(275)
        body.addWidget(left, 1)
        center, center_box = card()
        center_toolbar = QHBoxLayout()
        center_toolbar.addWidget(heading("成品预览" if export else "田字格预览"))
        center_toolbar.addStretch()
        self.compare = QCheckBox("并排显示提取稿")
        self.compare.toggled.connect(self.preview)
        center_toolbar.addWidget(self.compare)
        center_box.addLayout(center_toolbar)
        preview_row = QHBoxLayout()
        self.reference = GlyphCanvas()
        self.reference.hide()
        preview_row.addWidget(self.reference, 1)
        self.canvas = GlyphCanvas()
        self.canvas.clicked.connect(lambda: self.select_current_from_canvas())
        preview_row.addWidget(self.canvas, 1)
        if export:
            center_box.addLayout(preview_row, 1)
        else:
            compare_title = heading("同尺寸字形比较")
            center_box.addWidget(compare_title)
            self.compare_scroll = QScrollArea()
            self.compare_scroll.setWidgetResizable(True)
            self.compare_scroll.setFrameShape(QFrame.Shape.NoFrame)
            self.compare_container = QWidget()
            self.compare_grid = QGridLayout(self.compare_container)
            self.compare_grid.setContentsMargins(4, 4, 4, 4)
            self.compare_grid.setSpacing(8)
            self.compare_scroll.setWidget(self.compare_container)
            center_box.addWidget(self.compare_scroll, 3)
            self.compare_cards = []
            center_box.addWidget(QLabel("当前字形精调"), 0)
            center_box.addLayout(preview_row, 2)
        body.addWidget(center, 4)
        right, right_box = card()
        right.setMaximumWidth(380)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        right_box.addWidget(self.summary)
        form = QFormLayout()
        right_box.addLayout(form)
        self.fields = {}
        self.timer = QTimer(self, singleShot=True, interval=100)
        self.timer.timeout.connect(self.preview)
        if export:
            self.destination = QLineEdit()
            self.destination.setReadOnly(True)
            form.addRow("保存位置", self.destination)
            right_box.addWidget(button("选择导出目录", self.choose_destination))
            self.coordinated = QCheckBox("已有统一稿时使用统一稿")
            self.coordinated.setChecked(True)
            self.coordinated.toggled.connect(self.update_timer)
            right_box.addWidget(self.coordinated)
            self.confirmed = QCheckBox("只导出已确认字形")
            self.confirmed.setChecked(True)
            right_box.addWidget(self.confirmed)
            self.conflict = NoWheelComboBox()
            for label, value in (("遇到同名时停止", "stop"), ("跳过同名", "skip"), ("覆盖同名", "overwrite")):
                self.conflict.addItem(label, value)
            form.addRow("同名文件", self.conflict)
        else:
            self.grid_w, self.grid_h = spin(1, 30000, 600), spin(1, 30000, 600)
            for text, control in (("田字格宽度（像素）", self.grid_w), ("田字格高度（像素）", self.grid_h)):
                form.addRow(text, control)
                control.valueChanged.connect(self.update_timer)
            for key, label, low, high in (
                ("scale", "缩放（%）", 5, 500), ("stretch_x", "水平拉伸（%）", 5, 500),
                ("stretch_y", "垂直拉伸（%）", 5, 500), ("rotation", "旋转（°）", -180, 180),
                ("x", "水平移动（%）", -100, 100), ("y", "垂直移动（%）", -100, 100),
                ("shear", "斜切（%）", -80, 80), ("perspective", "透视扭曲（%）", -80, 80)):
                self.fields[key] = spin(low, high, TRANSFORM[key])
                self.fields[key].valueChanged.connect(self.update_timer)
                form.addRow(label, self.fields[key])
            self.canvas.moved.connect(self.move_glyph)
            adjustments = QHBoxLayout()
            adjustments.addWidget(button("撤销", self.undo_adjustment))
            adjustments.addWidget(button("重置变换", lambda: self.set_transform(TRANSFORM)))
            right_box.addLayout(adjustments)
            self.undo_shortcut = QShortcut(QKeySequence.Undo, self)
            self.undo_shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            self.undo_shortcut.activated.connect(self.undo_adjustment)
            right_box.addWidget(button("批量统一剩余字形", self.start_coordination))
        right_box.addStretch(1)
        self.action = button("开始导出" if export else "保存当前字形",
                             self.start_export if export else self.save_glyph, True)
        right_box.addWidget(self.action)
        body.addWidget(right, 2)
        root.addLayout(body, 1)
        footer = QHBoxLayout()
        self.note = QLabel()
        self.note.setWordWrap(True)
        footer.addWidget(self.note, 1)
        self.progress = QProgressBar()
        self.cancel = button("停止任务", self.cancel_export)
        for widget in (self.progress, self.cancel):
            widget.hide()
            footer.addWidget(widget)
        root.addLayout(footer)

    def load(self, project):
        self.project = project
        self.current = None
        self._displayed_adjustment = None
        self.issues = []
        self.items = list(project.glyphs(self.issues))
        self.title.setText(f"{'字库导出' if self.export else '字形统一'}  ·  {project.name}")
        spec = project.spec
        self.summary.setText(f"{len(self.items)} 个已保存字形\n"
                             f"{spec['width']} × {spec['height']} 像素  ·  {spec['dpi']} DPI  ·  {spec['format'].upper()}")
        if self.issues:
            self.summary.setText(self.summary.text() + f"\n{len(self.issues)} 项需核对")
        self.summary.setToolTip("\n".join(self.issues[:12]))
        if self.export:
            self.destination.setText(str(project.directory / "导出"))
        else:
            self.grid_w.setMaximum(spec["width"])
            self.grid_h.setMaximum(spec["height"])
        self.filter_items()
        if self.list.count() and not self.current:
            self.list.setCurrentRow(0)
        self.preview()
        self.action.setEnabled(bool(self.items))
        self._refresh_compare_wall()

    def select_current_from_canvas(self):
        if self.current:
            self._select_glyph_in_list(self.current)

    def _select_glyph_in_list(self, glyph):
        for row in range(self.list.count()):
            if self.list.item(row).data(Qt.ItemDataRole.UserRole) == glyph:
                self.list.setCurrentRow(row)
                return

    def _clear_compare_wall(self):
        if not hasattr(self, "compare_grid"):
            return
        for card in getattr(self, "compare_cards", []):
            self.compare_grid.removeWidget(card)
            card.setParent(None)
            card.deleteLater()
        self.compare_cards = []
        while self.compare_grid.count():
            item = self.compare_grid.takeAt(0)
            widget = item.widget()
            if widget:
                widget.deleteLater()

    def _render_compare_glyph(self, glyph):
        from .exporting import read_text_image
        spec = self.project.spec
        size = (spec["width"], spec["height"])
        ready = self.project.coordinated_path(glyph)
        if ready:
            return read_text_image(ready)
        saved = self.project.coordinate_record(glyph)
        transform = saved.get("transform", TRANSFORM)
        grid = tuple(saved.get("grid", size))
        return render_glyph(glyph.path, size, grid, transform, glyph.margin)

    def _refresh_compare_wall(self):
        if self.export or not hasattr(self, "compare_grid") or not self.project:
            return
        self._clear_compare_wall()
        spec = self.project.spec
        grid = (spec["width"] / max(1, spec["width"]),
                spec["height"] / max(1, spec["height"]))
        # 限制一次生成的卡片数，兼顾大字库的响应速度和相邻字形的比较范围。
        visible = self.items[:96]
        for index, glyph in enumerate(visible):
            card = GlyphCompareCard(glyph)
            self.compare_cards.append(card)
            card.set_selected(glyph == self.current)
            card.selected.connect(self._select_glyph_in_list)
            try:
                with self._render_compare_glyph(glyph) as image:
                    card.display(image, grid)
            except (OSError, ValueError) as exc:
                card.title.setText(f"{glyph.label} · 无法预览")
                card.canvas.setText(str(exc))
            self.compare_grid.addWidget(card, index // 4, index % 4)
        self.compare_container.adjustSize()

    def filter_items(self):
        filter_text = self.search.text().strip().casefold()
        current = self.current
        self.list.blockSignals(True)
        self.list.clear()
        selected = None
        for glyph in self.items:
            if filter_text in f"{glyph.label} {glyph.path.name}".casefold():
                item = QListWidgetItem(f"{glyph.label}    ·    {glyph.page}")
                item.setToolTip(glyph.path.name)
                item.setData(Qt.ItemDataRole.UserRole, glyph)
                self.list.addItem(item)
                if glyph == current:
                    selected = item
        self.list.setCurrentItem(selected)
        self.list.blockSignals(False)
        if selected is None and current is None and self.list.count():
            self.list.setCurrentRow(0)

    def settings(self):
        return ({key: value.value() for key, value in self.fields.items()},
                (self.grid_w.value(), self.grid_h.value()))

    def can_leave(self):
        if self.task:
            return False
        if self.export or self.current is None or self.settings() == self.last_saved:
            return True
        from .desktop import ask_message
        if ask_message(self, "字形尚未保存", "当前调整尚未保存。丢弃这次调整？", "丢弃调整", "继续编辑"):
            self.restore()
            return True
        return False

    def select(self, item, previous):
        if not item:
            return
        if not self.can_leave():
            blocked = self.list.blockSignals(True)
            self.list.setCurrentItem(previous)
            self.list.blockSignals(blocked)
            return
        self.current = item.data(Qt.ItemDataRole.UserRole)
        if not self.export:
            spec = self.project.spec
            saved = self.project.coordinate_record(self.current)
            self.last_saved = (saved.get("transform", TRANSFORM),
                               tuple(saved.get("grid", [spec["width"], spec["height"]])))
            self.restore()
            self.undo = []
            self._displayed_adjustment = self.last_saved
        self.preview()
        self._refresh_compare_wall()

    def set_transform(self, values):
        for key, control in self.fields.items():
            control.setValue(values[key])

    def restore(self):
        if self.last_saved:
            transform, grid = self.last_saved
            self.set_transform(transform)
            self.grid_w.setValue(grid[0])
            self.grid_h.setValue(grid[1])

    def move_glyph(self, x, y):
        if not self.export:
            self.fields["x"].setValue(round(self.fields["x"].value() + x))
            self.fields["y"].setValue(round(self.fields["y"].value() + y))

    def update_timer(self):
        if self.current:
            self.timer.start()

    def undo_adjustment(self):
        if not self.undo or self.task:
            return
        transform, grid = self.undo.pop()
        self.set_transform(transform)
        self.grid_w.setValue(grid[0])
        self.grid_h.setValue(grid[1])
        self._displayed_adjustment = (transform, grid)
        self.preview()

    def render(self):
        from .exporting import read_text_image
        spec = self.project.spec
        size = (spec["width"], spec["height"])
        if self.export:
            ready = self.project.coordinated_path(self.current) if self.coordinated.isChecked() else None
            if ready:
                return read_text_image(ready), None
            transform, grid = TRANSFORM, size
        else:
            transform, grid = self.settings()
        return render_glyph(self.current.path, size, grid, transform, self.current.margin), (
                            None if self.export else (grid[0]/size[0], grid[1]/size[1]))

    def preview(self):
        from .exporting import read_text_image
        if not self.current:
            self.canvas.image = QImage()
            self.canvas.update()
            self.note.setText("请先在单字提取阶段保存单字图片。")
            return
        if not self.export:
            current = self.settings()
            previous = getattr(self, "_displayed_adjustment", self.last_saved)
            if isinstance(previous, tuple) and current != previous:
                self.undo.append(previous)
            self._displayed_adjustment = current
        self.reference.setVisible(self.compare.isChecked())
        try:
            image, grid = self.render()
            with image:
                self.canvas.display(image, grid)
            if self.compare.isChecked():
                with read_text_image(self.current.path) as reference:
                    self.reference.display(reference)
            self.note.setText(self.current.path.name)
            self._refresh_compare_wall()
        except (OSError, ValueError) as exc:
            self.note.setText(str(exc))

    def save_glyph(self):
        if not self.current or self.task:
            return
        try:
            image, _ = self.render()
            transform, grid = self.settings()
            with image:
                self.project.save_coordinated(self.current, image, transform, grid)
            self.last_saved = transform, grid
            self.note.setText("已保存当前字形")
        except (OSError, ValueError) as exc:
            self.note.setText(str(exc))

    def start_coordination(self):
        if not self.project or self.task or not self.current:
            return
        project = self.project
        work = [glyph for glyph in self.items if not project.coordinated_path(glyph)]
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
            complete, errors = 0, []
            for index, glyph in enumerate(work):
                if task.isInterruptionRequested():
                    break
                task.progress.emit(round(index * 100 / len(work)), f"统一 {index + 1}/{len(work)} · {glyph.path.name}")
                try:
                    with render_glyph(glyph.path, size, grid, transform, glyph.margin) as pixels:
                        if task.isInterruptionRequested():
                            break
                        project.save_coordinated(glyph, pixels, transform, grid)
                    complete += 1
                except (OSError, ValueError) as exc:
                    errors.append(f"{glyph.path.name} · {exc}")
            return {"count": complete, "errors": errors,
                    "cancelled": task.isInterruptionRequested()}
        self.start_task(run, self.coordination_done)

    def coordination_done(self, result):
        self.finish_task()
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
        selected = [glyph for glyph in self.items if not self.confirmed.isChecked() or glyph.status == "已确认"]
        if not selected:
            self.note.setText("当前范围没有可导出的字形。")
            return
        project, destination = self.project, Path(self.destination.text())
        coordinated, conflict = self.coordinated.isChecked(), self.conflict.currentData()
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
        self.action.setEnabled(False)
        self.adjustments_enabled(False)
        self.list.setEnabled(False)
        self.search.setEnabled(False)
        self.progress.setValue(0)
        self.progress.show()
        self.cancel.show()
        self.task.start()

    def finish_task(self):
        self.task = None
        self.progress.hide()
        self.cancel.hide()
        self.action.setEnabled(bool(self.items))
        self.adjustments_enabled(True)
        self.list.setEnabled(True)
        self.search.setEnabled(True)

    def adjustments_enabled(self, enabled):
        if not self.export:
            for control in (self.grid_w, self.grid_h, *self.fields.values()):
                control.setEnabled(enabled)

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
