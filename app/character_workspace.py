"""ImageLab 中可独立浏览的单字工作台。"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
import time

from PIL import Image
from PySide6.QtCore import QEvent, QPointF, Qt, QThread, Signal, QSize
from PySide6.QtGui import QIcon, QKeySequence, QShortcut, QPixmap, QPainter, QColor, QWheelEvent
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QFileDialog,
    QFormLayout, QHBoxLayout, QLabel, QLineEdit, QMessageBox, QProgressBar,
    QPushButton, QSpinBox, QTableWidgetItem,
    QVBoxLayout, QWidget, QTabWidget, QSizePolicy, QHeaderView, QApplication)
from PySide6.QtWidgets import QTabBar

from .character_project import (DEFAULT_SETTINGS, CharacterCancelled, analyze_page,
    fingerprint, load_record, page_files, regions_from_record, save_record,
    source_resolution, sync_exports, thumbnail_path, write_thumbnails, needs_export_pixels,
    needs_resegmentation, refresh_record_geometry)
from .exporting import LAYERED_FORMATS, read_text_image
from .ocr_models import DEFAULT_MODEL, MODELS, model_info
from .segmentation import CHARACTER_CROP_VERSION
from .widgets import NoWheelComboBox, NoWheelDoubleSpinBox, NoWheelSpinBox
from .layout_widgets import PagedTable
from .review_widgets import ReviewTable
from .character_review import save_review_edits
from .timing import write_timing


class CharacterTask(QThread):
    progress = Signal(int, str)
    overall = Signal(int, int, str)
    completed = Signal(object)
    failed = Signal(str)

    def __init__(self, job, parent=None):
        super().__init__(parent)
        self.job = job

    def run(self):
        try:
            result = self.job(self)
            self.completed.emit(result)
        except CharacterCancelled:
            self.completed.emit({"cancelled": True})
        except Exception as exc:
            self.failed.emit(str(exc))

    def report(self, value, message):
        if self.isInterruptionRequested():
            raise CharacterCancelled()
        self.progress.emit(value, message)


class CharacterWorkspace(QWidget):
    """管理单字工作台的路径、参数、页面状态和任务。"""

    def __init__(self, panel_factory, settings_path: Path, parent=None, *, restore=True):
        super().__init__(parent)
        self.panel_factory = panel_factory
        self.settings_path = settings_path
        self.source_root = None
        self.output_root = None
        self.files = []
        self.current_index = -1
        self.records = {}
        self.record = None
        self.panel = None
        self.task = None
        self._tasks = []
        self._kind = None
        self._next_index = None
        self._export_automatic = False
        self._pending_uid = None
        self._closing = False
        self._review_drafts = {}
        self._review_checked = set()
        self._review_errors = {}
        self._rendering_review = False
        self._after_review_save = None
        self._alt_zoom_held = False
        self.library = None
        self._build_ui()
        QApplication.instance().installEventFilter(self)
        if restore:
            self._restore_settings()
        self._settings_snapshot = {**self.settings(), "scope": self.scope.currentIndex()}

    def _spin(self, low, high, value):
        spin = NoWheelSpinBox()
        spin.setRange(low, high)
        spin.setValue(value)
        return spin

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(2)
        paths = QHBoxLayout()
        self.path_buttons = []
        self.source_edit, self.output_edit = QLineEdit(), QLineEdit()
        for label, edit, callback in (("原图路径", self.source_edit, self.choose_source),
                                      ("单字导出路径", self.output_edit, self.choose_output)):
            edit.setReadOnly(True)
            paths.addWidget(QLabel(label))
            paths.addWidget(edit, 1)
            button = QPushButton("浏览")
            button.clicked.connect(callback)
            paths.addWidget(button)
            self.path_buttons.append(button)
        nav = QHBoxLayout()
        nav.setSpacing(12)
        self.previous_button, self.next_button = QPushButton("上一张"), QPushButton("下一张")
        for button in (self.previous_button, self.next_button):
            button.setMinimumWidth(90)
            nav.addWidget(button)
        self.previous_button.clicked.connect(lambda: self.navigate(-1))
        self.next_button.clicked.connect(lambda: self.navigate(1))
        self.page_label = QLabel("0 / 0")
        self.page_label.setMinimumWidth(105)
        self.page_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        nav.addWidget(self.page_label)
        nav.addWidget(QLabel("跳至"))
        self.jump_spin = self._spin(1, 999999, 1)
        self.jump_spin.setMinimumWidth(100)
        self.jump_spin.editingFinished.connect(lambda: self.go_to(self.jump_spin.value() - 1))
        nav.addWidget(self.jump_spin)
        self.page_filter = NoWheelComboBox()
        self.page_filter.addItems(["全部图片", "含未识别字的图片", "尚未人工审核的图片"])
        self.page_filter.currentIndexChanged.connect(self.refresh_navigation)
        nav.addWidget(self.page_filter)
        nav.addStretch()
        self.file_label = QLabel("请选择图片目录；已有结果可直接用于取字。")
        self.file_label.setMinimumWidth(0)
        self.file_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.file_label.setObjectName("muted")
        self.pages = QTabWidget()
        self.pages.tabBar().hide()
        self.pages.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Ignored)
        self.workflow_tabs = QTabBar()
        self.workflow_tabs.setExpanding(False)
        self.workflow_tabs.addTab("分字工作台")
        self.workflow_tabs.addTab("批量校对")
        self.workflow_tabs.addTab("目录与导出")
        self.workflow_tabs.currentChanged.connect(self._workflow_tab_changed)
        self.task_records_button = QPushButton("任务记录")
        self.task_records_button.setObjectName("quiet")
        self.task_records_button.clicked.connect(lambda: self.pages.setCurrentIndex(3))
        self.host = QWidget()
        self.host_layout = QVBoxLayout(self.host)
        self.host_layout.setContentsMargins(0, 0, 0, 0)
        self.placeholder = QLabel("选择图片后点击“分字与识别当前页”。\n已有校对记录会恢复，翻页不重新分析。")
        self.placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.host_layout.addWidget(self.placeholder)
        self.pages.addTab(self.host, "分字工作台")

        settings = QWidget()
        settings_root = QVBoxLayout(settings)
        settings_title = QLabel("目录与导出")
        settings_title.setObjectName("title")
        settings_root.addWidget(settings_title)
        self.parameter_tabs = QTabWidget()
        process = QWidget()
        process_columns = QHBoxLayout(process)
        pf, crop_form = QFormLayout(), QFormLayout()
        process_columns.addLayout(pf, 1)
        process_columns.addSpacing(24)
        process_columns.addLayout(crop_form, 1)
        self.order = NoWheelComboBox()
        self.order.addItem("竖排：从右到左", "vertical_rl")
        self.order.addItem("横排：从左到右", "horizontal_lr")
        pf.addRow("阅读顺序", self.order)
        self.ocr_threshold = NoWheelDoubleSpinBox()
        self.ocr_threshold.setRange(0, 1)
        self.ocr_threshold.setSingleStep(.05)
        self.ocr_threshold.setValue(.50)
        self.character_template = NoWheelComboBox()
        self.character_template.currentTextChanged.connect(self.apply_character_template)
        self.template_controls = QWidget()
        template_row = QHBoxLayout(self.template_controls)
        template_row.setContentsMargins(0, 0, 0, 0)
        template_row.addWidget(self.character_template, 1)
        save_template = QPushButton("另存模板")
        save_template.clicked.connect(self.save_character_template)
        template_row.addWidget(save_template)
        pf.addRow(self.template_controls)
        pf.addRow("识别最低置信度", self.ocr_threshold)
        self.template_controls.hide()
        self.ocr_threshold.hide()
        pf.labelForField(self.ocr_threshold).hide()
        self.ocr_threshold_label = pf.labelForField(self.ocr_threshold)
        self.ocr_model = NoWheelComboBox()
        for model_id, model in MODELS.items():
            self.ocr_model.addItem(model.name, model_id)
        self.ocr_model.setToolTip("PaddleOCR-VL-1.6 在本机逐字识别，耗时较长。")
        pf.addRow("识别模型", self.ocr_model)
        info = QLabel("已有校对记录可继续使用。重新分字与识别时采用当前模型。")
        info.setWordWrap(True)
        pf.addRow(info)
        self.margin = self._spin(0, 100, 10)
        self.margin.setSuffix(" %")
        self.margin.valueChanged.connect(self._preview_margin_changed)
        crop_form.addRow("四边透明留白", self.margin)
        for text in ("先裁去外围透明区域，再按字宽、字高为左右、上下分别留白。",
                     "沿用输入图的原始墨色和透明度，不重新去背景。",
                     "只排除远离字形的微小杂点；紧贴笔画的小点保留。",
                     "工作台可拖动字框边线或角点，不提供坐标数值输入。"):
            label = QLabel(text)
            label.setWordWrap(True)
            crop_form.addRow(label)
        self.parameter_tabs.addTab(process, "分字与裁切")
        export = QWidget()
        columns = QHBoxLayout(export)
        ef, names = QFormLayout(), QFormLayout()
        columns.addLayout(ef, 1)
        columns.addSpacing(24)
        columns.addLayout(names, 1)
        self.format_combo = NoWheelComboBox()
        for fmt in ("png", "tif", "psd", "jpg"):
            self.format_combo.addItem(fmt.upper(), fmt)
        ef.addRow("图片格式", self.format_combo)
        self.white = QCheckBox("添加最底部白底图层")
        ef.addRow(self.white)
        self.unify = QCheckBox("统一输出分辨率（重新采样）")
        self.dpi = self._spin(1, 4800, 300)
        self.dpi.setSuffix(" dpi")
        self.dpi.setEnabled(False)
        self.unify.toggled.connect(self.dpi.setEnabled)
        ef.addRow(self.unify)
        ef.addRow("统一分辨率", self.dpi)
        self.missing_dpi = QCheckBox("缺失 DPI 时使用指定值")
        self.fallback_dpi = self._spin(1, 4800, 300)
        self.fallback_dpi.setSuffix(" dpi")
        self.fallback_dpi.setEnabled(False)
        self.missing_dpi.toggled.connect(self.fallback_dpi.setEnabled)
        ef.addRow(self.missing_dpi)
        ef.addRow("缺失时按", self.fallback_dpi)
        self.scope = NoWheelComboBox()
        self.scope.addItem("当前页已确认文字", False)
        self.scope.addItem("当前页全部文字", True)
        names.addRow("首次导出范围", self.scope)
        for text in ("保存结构：单字导出路径 / 当前图片文件名 / 文字-图片名-序号.格式",
                     "未启用统一分辨率时保持输入像素尺寸与原始 DPI。",
                     "PNG 保持透明；TIF、PSD 可添加独立白底层；JPG 合成白底。",
                     "批量未识别字先以“未识别”命名，完成后进入补名审核页。"):
            label = QLabel(text)
            label.setWordWrap(True)
            names.addRow(label)
        self.parameter_tabs.addTab(export, "导出设置")
        settings_body = QHBoxLayout()
        settings_body.addWidget(self.parameter_tabs, 2)
        export_preview_panel = QWidget()
        export_preview_panel.setObjectName("contextPanel")
        export_preview_layout = QVBoxLayout(export_preview_panel)
        export_preview_layout.addWidget(QLabel("导出预览"))
        self.export_preview = QLabel("选择图片后显示单字预览")
        self.export_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.export_preview.setMinimumSize(220, 180)
        self.export_preview.setStyleSheet("background:#ffffff;color:#333333;border:1px solid #46515d;")
        export_preview_layout.addWidget(self.export_preview, 1)
        self.export_preview_name = QLabel("—")
        self.export_preview_name.setWordWrap(True)
        self.export_preview_name.setObjectName("muted")
        export_preview_layout.addWidget(self.export_preview_name)
        settings_body.addWidget(export_preview_panel, 1)
        settings_root.addLayout(settings_body, 1)
        settings_actions = QHBoxLayout()
        settings_actions.addStretch()
        discard = QPushButton("放弃本次修改")
        discard.clicked.connect(self.discard_settings)
        apply = QPushButton("应用并返回工作台")
        apply.setObjectName("save")
        apply.clicked.connect(self.apply_settings)
        settings_actions.addWidget(discard)
        settings_actions.addWidget(apply)
        settings_root.addLayout(settings_actions)
        self.pages.addTab(settings, "参数设置")

        pending = QWidget()
        pending_layout = QVBoxLayout(pending)
        pending_head = QHBoxLayout()
        self.review_select_page = QCheckBox("勾选本页")
        self.review_select_page.clicked.connect(self.select_review_page)
        pending_head.addWidget(self.review_select_page)
        self.review_confirm = QPushButton("设为已确认")
        self.review_confirm.clicked.connect(lambda: self.set_checked_review_status("已确认"))
        self.review_pending = QPushButton("设为待校对")
        self.review_pending.clicked.connect(lambda: self.set_checked_review_status("待校对"))
        pending_head.addWidget(self.review_confirm)
        pending_head.addWidget(self.review_pending)
        pending_head.addStretch()
        self.review_filter = NoWheelComboBox()
        self.review_filter.addItems(["未识别文字", "待校对文字", "尚未人工审核", "全部文字"])
        self.review_filter.currentIndexChanged.connect(self.refresh_pending)
        pending_head.addWidget(self.review_filter)
        pending_layout.addLayout(pending_head)
        pending_body = QHBoxLayout()
        table_layout = QVBoxLayout()
        self.pending_table = ReviewTable()
        self.pending_table.setHorizontalHeaderLabels(["勾选", "来源图片", "字序", "单字预览", "文字名称", "确认状态", "保存状态"])
        header = self.pending_table.horizontalHeader()
        for column, width in ((0, 42), (2, 56), (3, 70), (5, 90), (6, 100)):
            header.setSectionResizeMode(column, QHeaderView.ResizeMode.Fixed)
            self.pending_table.setColumnWidth(column, width)
        self.pending_table.setIconSize(QSize(36, 36))
        self.pending_table.currentCellChanged.connect(lambda row, col, *_: self._pending_selected(row, col))
        self.pending_table.itemChanged.connect(self._review_item_changed)
        self.pending_table.page_changed.connect(self._review_page_changed)
        table_layout.addWidget(self.pending_table)
        table_layout.addWidget(self.pending_table.pages)
        table_layout.addStretch()
        pending_body.addLayout(table_layout, 3)
        detail = QVBoxLayout()
        self.pending_preview = QLabel("请选择清单中的文字")
        self.pending_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.pending_preview.setFixedSize(200, 130)
        self.pending_preview.setStyleSheet("background:white;color:#222;")
        detail.addWidget(self.pending_preview)
        self.pending_detail = QLabel("直接编辑表格中的名称和状态；Enter 进入下一行，Tab 切换编辑项。")
        self.pending_detail.setWordWrap(True)
        detail.addWidget(self.pending_detail)
        locate = QPushButton("定位到工作台")
        locate.clicked.connect(lambda: self.open_pending(self.pending_table.currentRow(), 0))
        detail.addWidget(locate)
        detail.addStretch()
        pending_body.addLayout(detail, 1)
        pending_layout.addLayout(pending_body, 1)
        save_row = QHBoxLayout()
        self.review_draft_summary = QLabel("没有待保存修改")
        save_row.addWidget(self.review_draft_summary, 1)
        self.review_discard = QPushButton("放弃所有修改")
        self.review_discard.clicked.connect(self.discard_review_edits)
        self.review_save = QPushButton("保存全部修改")
        self.review_save.setObjectName("save")
        self.review_save.clicked.connect(self.save_all_review_edits)
        save_row.addWidget(self.review_discard)
        save_row.addWidget(self.review_save)
        pending_layout.addLayout(save_row)
        self.pages.addTab(pending, "未识别与待校对")
        # 保留批量任务完成时使用的兼容入口。
        self.pending_button = QPushButton(self)
        self.pending_button.setCheckable(True)
        self.pending_button.hide()
        self.pending_button.toggled.connect(self._toggle_pending)
        records = QWidget()
        records_layout = QVBoxLayout(records)
        self.log = PagedTable(2)
        self.log.setHorizontalHeaderLabels(["图片", "结果 / 耗时"])
        records_layout.addWidget(self.log)
        records_layout.addWidget(self.log.pages)
        self.batch_summary = QLabel()
        self.batch_summary.setWordWrap(True)
        records_layout.addWidget(self.batch_summary)
        records_layout.addStretch()
        self.pages.addTab(records, "任务记录")
        workflow_header = QHBoxLayout()
        workflow_header.setContentsMargins(0, 0, 0, 0)
        workflow_header.addWidget(self.workflow_tabs)
        workflow_header.addStretch()
        workflow_header.addWidget(self.task_records_button)
        root.addLayout(workflow_header)
        self.project_notice = QLabel()
        self.project_notice.setObjectName("muted")
        self.project_notice.hide()
        root.addWidget(self.project_notice)

        self.analyze_button = QPushButton("分字与识别当前页")
        self.analyze_button.setObjectName("primary")
        self.analyze_button.clicked.connect(self.analyze_current)
        self.export_button = QPushButton("保存校对并更新导出")
        self.export_button.setObjectName("save")
        self.export_button.clicked.connect(self.save_from_workspace)
        self.batch_button = QPushButton("自动批量提取并导出")
        self.batch_button.clicked.connect(self.batch_export)
        self.cancel_button = QPushButton("取消任务")
        self.cancel_button.clicked.connect(self.cancel_task)
        bars = QHBoxLayout()
        self.item_progress, self.total_progress = QProgressBar(), QProgressBar()
        for title, bar in (("当前图片", self.item_progress), ("批量任务", self.total_progress)):
            bar.setRange(0, 100)
            bar.setValue(0)
            bars.addWidget(QLabel(title))
            bars.addWidget(bar, 1)
        
        self.status = QLabel("等待任务")
        self.status.setMinimumWidth(0)
        self.status.setWordWrap(True)
        
        context_panel = QWidget()
        context_panel.setObjectName("contextPanel")
        context_layout = QVBoxLayout(context_panel)
        context_layout.setContentsMargins(8, 5, 8, 5)
        context_layout.setSpacing(3)
        context_layout.addLayout(paths)
        context_layout.addWidget(self.file_label)
        context_layout.addLayout(nav)
        action_row = QHBoxLayout()
        for button in (self.analyze_button, self.export_button, self.batch_button, self.cancel_button):
            action_row.addWidget(button)
        action_row.addStretch()
        context_layout.addLayout(action_row)
        root.addWidget(context_panel)
        root.addWidget(self.pages, 1)
        root.addLayout(bars)
        root.addWidget(self.status)
        self.pages.currentChanged.connect(self._page_changed)
        self.undo_shortcut = QShortcut(QKeySequence.Undo, self)
        self.undo_shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self.undo_shortcut.activated.connect(self.undo_current)
        self.format_combo.currentIndexChanged.connect(self._format_changed)
        self._format_changed()
        self.refresh_navigation()

    def _update_export_preview(self) -> None:
        if not hasattr(self, "export_preview"):
            return
        if not self.panel or not self.panel.regions:
            self.export_preview.clear()
            self.export_preview.setText("选择图片后显示单字预览")
            self.export_preview_name.setText("—")
            return
        row = max(0, self.panel.region_list.currentRow())
        self.panel.select_region(row)
        pixmap = self.panel.single_preview.pixmap()
        if pixmap and not pixmap.isNull():
            self.export_preview.setPixmap(pixmap.scaled(
                self.export_preview.size(), Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation))
        region = self.panel.regions[row]
        self.export_preview_name.setText(
            f"{region.label}-{Path(self.record['source']).stem}-{row + 1:03d}.{self.format_combo.currentData()}")

    def _workflow_tab_changed(self, index: int) -> None:
        page = {0: 0, 1: 2, 2: 1}.get(index)
        if page is not None and self.pages.currentIndex() != page:
            self.pages.setCurrentIndex(page)

    def _preview_contains_global(self, position) -> bool:
        if not self.panel:
            return False
        point = self.panel.preview.mapFromGlobal(position.toPoint())
        return self.panel.preview.rect().contains(point)

    def route_wheel_event(self, event) -> bool:
        if not isinstance(event, QWheelEvent) or not self.panel:
            return False
        if not (self._alt_zoom_held or self.panel.preview._alt_zoom_is_active(event)):
            return False
        if not self._preview_contains_global(event.globalPosition()):
            return False
        delta = self.panel.preview.wheel_delta(event)
        if not delta:
            return False
        local = self.panel.preview.mapFromGlobal(event.globalPosition().toPoint())
        # 沿用整页去背景预览的缩放规则，滚轮增量为正时放大。
        self.panel.preview.zoom_at(QPointF(local), delta)
        event.accept()
        return True

    def eventFilter(self, watched, event):  # noqa: N802
        if event.type() == QEvent.Type.KeyPress and event.key() == Qt.Key.Key_Alt and not event.isAutoRepeat():
            self._alt_zoom_held = True
            return False
        if event.type() == QEvent.Type.KeyRelease and event.key() == Qt.Key.Key_Alt and not event.isAutoRepeat():
            self._alt_zoom_held = False
            return False
        if event.type() == QEvent.Type.Wheel and isinstance(event, QWheelEvent):
            if self.route_wheel_event(event):
                return True
        return super().eventFilter(watched, event)

    def _page_changed(self, index):
        self.pending_table.commit_editor()
        self.export_button.setText("保存全部修改" if index == 2 else "保存校对并更新导出")
        self.pending_button.blockSignals(True)
        self.pending_button.setChecked(index == 2)
        self.pending_button.blockSignals(False)
        workflow_index = {0: 0, 2: 1, 1: 2}.get(index)
        if workflow_index is not None:
            self.workflow_tabs.blockSignals(True)
            self.workflow_tabs.setCurrentIndex(workflow_index)
            self.workflow_tabs.blockSignals(False)
        self.task_records_button.setChecked(index == 3)
        self.task_records_button.setObjectName("active" if index == 3 else "quiet")
        self.task_records_button.style().unpolish(self.task_records_button)
        self.task_records_button.style().polish(self.task_records_button)
        if index == 1:
            self._settings_snapshot = {**self.settings(), **self.template_parameters(),
                                       "scope": self.scope.currentIndex()}
        if index == 2:
            self.refresh_pending()
        if index == 1:
            self._update_export_preview()
        self.refresh_navigation()

    def save_from_workspace(self):
        if self.pages.currentIndex() == 2:
            self.save_all_review_edits()
        else:
            self.export_current()

    def _set_config(self, config):
        for combo, key in ((self.order, "reading_order"), (self.format_combo, "format")):
            combo.setCurrentIndex(max(0, combo.findData(config[key])))
        for control, key in ((self.white, "white_background"), (self.unify, "use_output_dpi"),
                             (self.missing_dpi, "allow_missing_dpi")):
            control.setChecked(bool(config[key]))
        for control, key in ((self.margin, "margin_percent"), (self.dpi, "dpi"), (self.fallback_dpi, "fallback_dpi")):
            control.setValue(int(config[key]))
        self.scope.setCurrentIndex(config.get("scope", self.scope.currentIndex()))
        self.ocr_threshold.setValue(config.get("ocr_threshold", .50))
        self.ocr_model.setCurrentIndex(max(0, self.ocr_model.findData(config.get("ocr_model_id", DEFAULT_MODEL))))
        self._format_changed()

    def apply_settings(self):
        if self.library:
            binding = self.library.data["bindings"]["characters"]
            binding["template"] = self.character_template.currentText()
            binding["params"].update(self.template_parameters())
            model = model_info(binding["params"]["ocr_model_id"])
            binding.update(ocr_model=model.name, ocr_sha256=model.sha256)
            self.library.save()
        self.persist_settings()
        self.pages.setCurrentIndex(0)

    def discard_settings(self):
        self._set_config(self._settings_snapshot)
        if self.library:
            blocked = self.character_template.blockSignals(True)
            self.character_template.setCurrentText(self.library.data["bindings"]["characters"]["template"])
            self.character_template.blockSignals(blocked)
        self.pages.setCurrentIndex(0)

    def template_parameters(self):
        return {"reading_order": self.order.currentData(), "margin_percent": self.margin.value(),
                "ocr_threshold": self.ocr_threshold.value(), "ocr_model_id": self.ocr_model.currentData()}

    def open_library(self, project):
        from .library_project import algorithm_info, character_templates
        self.library = project
        binding = project.data["bindings"]["characters"]
        self.project_notice.setText(f"{project.name}    ·    {algorithm_info('characters', binding['algorithm'])[0]}")
        self.project_notice.show()
        self.template_controls.show()
        self.ocr_threshold.show()
        self.ocr_threshold_label.show()
        self.character_templates = character_templates(project.directory.parent)
        self.character_template.blockSignals(True)
        self.character_template.clear()
        self.character_template.addItems(list(self.character_templates))
        name = binding["template"]
        if self.character_template.findText(name) < 0:
            self.character_template.addItem(name)
        self.character_template.setCurrentText(name)
        self.character_template.blockSignals(False)
        self._set_config(project.character_parameters())
        for control in self.path_buttons:
            control.setEnabled(False)
        self._clear_panel()
        self.record = None
        self.current_index = -1
        self._review_checked.clear()
        self._review_errors.clear()
        self.source_root, self.output_root = project.initialized, project.characters
        self.source_edit.setText(str(self.source_root))
        self.output_edit.setText(str(self.output_root))
        self.files = project.cleanup_inputs()
        self.records = {}
        self._scan_records()
        self.pages.setCurrentIndex(0)
        if self.files:
            self.load_page(0)
        else:
            self.placeholder.setText("请先保存初始化图，再进入单字提取。")
            self.placeholder.show()
        self.refresh_navigation()

    def apply_character_template(self, name):
        template = getattr(self, "character_templates", {}).get(name)
        if template:
            self._set_config({**self.settings(), **template})

    def save_character_template(self):
        if not self.library:
            return
        from .desktop import ask_text
        from .library_project import validate_name, write_json
        name, accepted = ask_text(self, "单字模板另存为", "模板名称")
        if not accepted:
            return
        try:
            name = validate_name(name)
            if self.character_template.findText(name) >= 0:
                raise ValueError("模板名称已存在，请使用新名称。")
            params = self.template_parameters()
            folder = self.library.directory.parent / ".模板" / "单字提取"
            write_json(folder / f"{name}.json", params)
            self.character_templates[name] = params
            self.character_template.addItem(name)
            self.character_template.setCurrentText(name)
        except (ValueError, OSError) as exc:
            self._message("保存模板失败", str(exc))

    def _pending_selected(self, row, _column=0):
        if not 0 <= row < len(getattr(self, "_pending_entries", [])):
            return
        index, order, region = self._pending_entries[row]
        path = thumbnail_path(self.output_root, self.files[index], region["uid"]) if self.output_root else None
        icon = self.pending_table.item(row, 3).icon()
        self.pending_detail.setText(f"{self.files[index].name} · 第 {order + 1:03d} 字\n"
                                    "直接编辑表格；Enter 下一行，Tab 切换名称与状态。")
        if path and path.is_file():
            self.pending_preview.setPixmap(QPixmap(str(path)).scaled(180, 120,
                Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))
        elif icon.isNull():
            self.pending_preview.setText("点击定位查看原图字框")
        else:
            self.pending_preview.setPixmap(icon.pixmap(120, 120))

    def _review_key(self, row):
        item = self.pending_table.item(row, 0)
        if item is not None and item.data(Qt.ItemDataRole.UserRole):
            return tuple(item.data(Qt.ItemDataRole.UserRole))
        index, _order, region = self._pending_entries[row]
        return (str(self.files[index].resolve()), region["uid"])

    def _review_item_changed(self, item):
        row, column = item.row(), item.column()
        if not 0 <= row < len(getattr(self, "_pending_entries", [])):
            return
        key = self._review_key(row)
        if column == 0:
            if item.checkState() == Qt.CheckState.Checked:
                self._review_checked.add(key)
            else:
                self._review_checked.discard(key)
            self._update_review_actions()
            return
        if column not in (4, 5):
            return
        base = self._pending_entries[row][2]
        previous = self._review_drafts.get(key, base)
        label = self.pending_table.item(row, 4).text().strip() or "未识别"
        status = self.pending_table.item(row, 5).text()
        if column == 4 and previous["label"] in ("", "未识别") and label != "未识别":
            status = "已确认"
        if label == "未识别":
            status = "待校对"
        if (label, status) == (base["label"] or "未识别", base["status"]):
            self._review_drafts.pop(key, None)
            self._review_errors.pop(key, None)
        else:
            self._review_drafts[key] = {"label": label, "status": status}
            self._review_errors.pop(key, None)
        self._paint_review_row(row)
        self._update_review_actions()

    def _paint_review_row(self, row):
        key = self._review_key(row)
        region = self._review_drafts.get(key, self._pending_entries[row][2])
        table = self.pending_table
        blocked = table.blockSignals(True)
        try:
            table.item(row, 4).setText("" if region["label"] in ("", "未识别") else region["label"])
            table.item(row, 5).setText(region["status"])
            label = "保存失败" if key in self._review_errors else "待保存" if key in self._review_drafts else "已保存"
            table.item(row, 6).setText(label)
            table.item(row, 6).setToolTip(self._review_errors.get(key, label))
            for col in (4, 5, 6):
                table.item(row, col).setBackground(QColor("#453529" if key in self._review_drafts else "#171b20"))
            table.item(row, 4).setToolTip(region["label"])
        finally:
            table.blockSignals(blocked)

    def _update_review_actions(self):
        count = len(self._review_drafts)
        pages = len({key[0] for key in self._review_drafts})
        self.review_draft_summary.setText(f"待保存：{count} 条，涉及 {pages} 张原图" if count else "没有待保存修改")
        busy = self.busy()
        self.review_save.setEnabled(bool(count) and not busy)
        self.review_discard.setEnabled(bool(count) and not busy)
        self.review_confirm.setEnabled(bool(self._review_checked) and not busy)
        self.review_pending.setEnabled(bool(self._review_checked) and not busy)
        self.review_select_page.setEnabled(not busy)
        self.review_filter.setEnabled(not busy)

    def select_review_page(self, checked):
        self.pending_table.commit_editor()
        for row in range(self.pending_table.rowCount()):
            if not self.pending_table.isRowHidden(row):
                self.pending_table.item(row, 0).setCheckState(Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked)

    def set_checked_review_status(self, status):
        self.pending_table.commit_editor()
        skipped = 0
        for key in self._review_checked:
            source, uid = key
            base = next((r for r in self.records.get(source, {}).get("regions", []) if r["uid"] == uid), None)
            if base is None:
                continue
            change = self._review_drafts.get(key, base)
            if status == "已确认" and change["label"] in ("", "未识别"):
                skipped += 1
                continue
            if ((change["label"], status) == (base["label"], base["status"])
                    and (base.get("manually_reviewed") or status != "已确认")):
                self._review_drafts.pop(key, None)
                self._review_errors.pop(key, None)
            else:
                self._review_drafts[key] = {"label": change["label"], "status": status}
                self._review_errors.pop(key, None)
        for row in range(self.pending_table.rowCount()):
            self._paint_review_row(row)
        self._update_review_actions()
        if skipped:
            self.status.setText(f"已调整勾选项；跳过 {skipped} 条未填写名称的文字。")

    def discard_review_edits(self, confirmed=False):
        self.pending_table.commit_editor()
        if self.busy() or not self._review_drafts:
            return
        if not confirmed:
            from .desktop import ask_message
            if not ask_message(self, "放弃所有修改", f"将放弃 {len(self._review_drafts)} 条未保存修改，是否继续？", "放弃修改", "取消"):
                return
        self._review_drafts.clear()
        self._review_errors.clear()
        self.refresh_pending()

    def save_all_review_edits(self, _checked=False, overwrite_sources=()):
        self.pending_table.commit_editor()
        if self.busy() or not self._review_drafts:
            return
        self._commit_text()
        records, drafts, config = deepcopy(self.records), deepcopy(self._review_drafts), self.settings()
        root, include = self.output_root, bool(self.scope.currentData())
        self._start("review_save", lambda task: save_review_edits(root, records, drafts, config, include,
            task.report, task.isInterruptionRequested, overwrite_sources))

    def resolve_review_edits(self, continuation=None):
        self.pending_table.commit_editor()
        if self.busy() and self._kind == "review_save":
            self._after_review_save = continuation
            self.status.setText("正在保存全部修改，完成后继续。")
            return False
        if not self._review_drafts:
            return True
        if self.busy():
            self.status.setText("请等待当前任务完成，再保存或放弃审核草稿。")
            return False
        box = QMessageBox(self)
        box.setWindowTitle("审核修改尚未保存")
        box.setText(f"还有 {len(self._review_drafts)} 条未保存修改。是否保存后继续？")
        box.setIcon(QMessageBox.Icon.Question)
        save = box.addButton("保存并继续", QMessageBox.ButtonRole.AcceptRole)
        discard = box.addButton("放弃修改", QMessageBox.ButtonRole.DestructiveRole)
        cancel = box.addButton("取消", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(cancel)
        box.exec()
        if box.clickedButton() == discard:
            self.discard_review_edits(confirmed=True)
            return True
        if box.clickedButton() == save:
            self._after_review_save = continuation
            self.save_all_review_edits()
        return False

    def _format_changed(self):
        enabled = self.format_combo.currentData() in LAYERED_FORMATS
        self.white.setEnabled(enabled)
        if not enabled:
            self.white.setChecked(False)
        if self.panel:
            self.panel.output_format = self.format_combo.currentData()
            self.panel.select_region(self.panel.region_list.currentRow())

    def _preview_margin_changed(self):
        if self.panel:
            self.panel.preview_margin = self.margin.value()
            self.panel.select_region(self.panel.region_list.currentRow())

    def settings(self):
        if self.library:
            return self.library.character_parameters()
        return {"reading_order": self.order.currentData(), "format": self.format_combo.currentData(),
                "ocr_model_id": self.ocr_model.currentData(),
                "white_background": self.white.isChecked(), "margin_percent": self.margin.value(),
                "use_output_dpi": self.unify.isChecked(), "dpi": self.dpi.value(),
                "allow_missing_dpi": self.missing_dpi.isChecked(), "fallback_dpi": self.fallback_dpi.value()}

    def _restore_settings(self):
        try:
            values = json.loads(self.settings_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        config = {**DEFAULT_SETTINGS, **values.get("settings", {})}
        self.ocr_model.setCurrentIndex(max(0, self.ocr_model.findData(config.get("ocr_model_id", DEFAULT_MODEL))))
        for combo, key in ((self.order, "reading_order"), (self.format_combo, "format")):
            combo.setCurrentIndex(max(0, combo.findData(config[key])))
        for control, key in ((self.white, "white_background"), (self.unify, "use_output_dpi"),
                             (self.missing_dpi, "allow_missing_dpi")):
            control.setChecked(bool(config[key]))
        for control, key in ((self.margin, "margin_percent"), (self.dpi, "dpi"), (self.fallback_dpi, "fallback_dpi")):
            control.setValue(int(config[key]))
        self._format_changed()
        output = Path(values.get("output", ""))
        if values.get("output"):
            self.output_root = output
            self.output_edit.setText(str(output))
        source = Path(values.get("source", ""))
        if values.get("source") and source.is_dir():
            self.set_source(source, int(values.get("index", 0)))

    def persist_settings(self):
        if self.library:
            return
        self.settings_path.parent.mkdir(parents=True, exist_ok=True)
        values = {"source": str(self.source_root or ""), "output": str(self.output_root or ""),
                  "index": self.current_index, "settings": self.settings()}
        temporary = self.settings_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(values, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(self.settings_path)

    def choose_source(self):
        if self.busy():
            return
        from .desktop import choose_directory
        selected = choose_directory(self, "选择单字提取图片目录", self.source_root)
        if selected:
            self.set_source(Path(selected))

    def set_source(self, directory, index=0):
        if self.busy():
            return
        if not self.resolve_review_edits(lambda: self.set_source(directory, index)):
            return
        if self.record and self.record.get("pending_export") and self.record.get("exports"):
            self.status.setText("请先点击“保存校对并更新导出”，再切换图片路径。")
            return
        self.source_root = Path(directory)
        self._review_checked.clear()
        self._review_errors.clear()
        self.source_edit.setText(str(directory))
        if self.output_root is None:
            self.output_root = self.source_root / "characters"
            self.output_edit.setText(str(self.output_root))
        self.files = page_files(self.source_root)
        self.records = {}
        self._scan_records()
        self.current_index = -1
        self._clear_panel()
        self.record = None
        if self.files:
            self.load_page(max(0, min(index, len(self.files) - 1)))
        else:
            self.file_label.setText("当前目录没有支持的图片文件。只读取指定目录，不含子目录。")
        self.refresh_navigation()
        self.persist_settings()

    def choose_output(self):
        if self.busy():
            return
        from .desktop import choose_directory, ask_message
        selected = choose_directory(self, "选择单字导出目录", self.output_root)
        if not selected or self.output_root == Path(selected):
            return
        self.set_output(Path(selected))

    def set_output(self, selected):
        if not self.resolve_review_edits(lambda: self.set_output(selected)):
            return
        if self.record and self.record.get("pending_export") and self.record.get("exports"):
            self.status.setText("请先更新当前导出，再切换单字导出路径。")
            return
        self.output_root = Path(selected)
        self._review_checked.clear()
        self._review_errors.clear()
        self.output_edit.setText(str(selected))
        self.records = {}
        self._scan_records()
        if self.record:
            # 保留当前校对结果。
            # 新目录中的文件归属从空记录开始。
            self.record["exports"] = {}
            self.record["pending_export"] = False
            save_record(self.output_root, self.record)
            self.records[self.record["source"]] = self.record
        self.persist_settings()
        self.refresh_pending()

    def _scan_records(self):
        errors = []
        if self.output_root:
            for source in self.files:
                try:
                    record = load_record(self.output_root, source)
                    if record:
                        self.records[str(source.resolve())] = record
                except (OSError, ValueError, KeyError) as exc:
                    errors.append(f"{source.name}：{exc}")
        if errors:
            self.status.setText("部分校对记录无法读取，未自动覆盖：" + "；".join(errors[:3]))
        self.refresh_pending()

    def busy(self):
        return self.task is not None

    def _start(self, kind, job):
        if self.busy():
            return
        self._kind = kind
        self.item_progress.setValue(0)
        if kind == "review_save":
            self.total_progress.setValue(0)
        self.task = CharacterTask(job, self)
        self._tasks.append(self.task)
        self.task.progress.connect(self._progress)
        self.task.overall.connect(self._overall)
        self.task.completed.connect(self._completed)
        self.task.failed.connect(self._failed)
        self.task.finished.connect(self._prune_tasks)
        self.refresh_navigation()
        self.task.start()

    def _prune_tasks(self):
        for task in list(self._tasks):
            if task is not self.task and not task.isRunning():
                self._tasks.remove(task)
                task.job = None
                task.deleteLater()

    def _progress(self, value, message):
        self.item_progress.setValue(value)
        if self._kind == "review_save":
            self.total_progress.setValue(value)
        self.status.setText(message)

    def _overall(self, current, total, message):
        self.total_progress.setValue(round(current * 100 / max(1, total)))
        row = self.log.rowCount()
        self.log.insertRow(row)
        name, _, detail = message.partition("：")
        self.log.setItem(row, 0, QTableWidgetItem(name))
        self.log.setItem(row, 1, QTableWidgetItem(detail))
        self.log.refresh_page()

    def load_page(self, index):
        if self.busy() or not 0 <= index < len(self.files):
            return
        source = self.files[index]
        root = self.output_root
        # 在界面线程中读取设置快照，后台任务只使用该快照。
        order = self.order.currentData()
        project = self.library
        def safe_job(task):
            task.report(5, f"正在载入 {source.name}（第 {index + 1} 张），读取已有校对记录，不重新分字")
            record = load_record(root, source) if root else None
            image = read_text_image(source)
            try:
                if record is None:
                    dpi, missing = source_resolution(source)
                    record = {"version": 1, "source": str(source.resolve()), "fingerprint": fingerprint(source),
                              "size": list(image.size), "dpi": list(dpi), "dpi_missing": missing,
                              "reading_order": order, "regions": [], "exports": {}, "analyzed": False}
                elif not project and needs_resegmentation(record, image.size):
                    task.report(30, "更新旧版单字边界，保留已有文字识别结果")
                    record = refresh_record_geometry(image, record)
                    write_thumbnails(image, record, root, task.isInterruptionRequested)
                    save_record(root, record)
                elif record.get("thumbnail_version") != CHARACTER_CROP_VERSION:
                    task.report(35, "更新单字居中预览，保留已有字框和校对")
                    write_thumbnails(image, record, root, task.isInterruptionRequested)
                    save_record(root, record)
                return {"image": image, "record": record, "index": index}
            except BaseException:
                image.close()
                raise
        self._start("load", safe_job)

    def _clear_panel(self):
        if self.panel:
            self.panel.image.close()
            self.host_layout.removeWidget(self.panel)
            self.panel.deleteLater()
            self.panel = None
        self.placeholder.setVisible(False)

    def _show_page(self, image, record, index):
        self._clear_panel()
        self.current_index = index
        self.record = record
        self.records[record["source"]] = record
        source = Path(record["source"])
        self.panel = self.panel_factory(image, regions_from_record(record),
            self.output_root / source.stem, source.stem, self.format_combo.currentData(),
            self.white.isChecked(), tuple(record["dpi"]), record["reading_order"], self.host,
            workspace_mode=True, thumbnail_paths={r["uid"]: thumbnail_path(self.output_root, source, r["uid"])
                for r in record["regions"] if record.get("thumbnail_boxes", {}).get(r["uid"])
                == [r["x"], r["y"], r["width"], r["height"]]
                and record.get("thumbnail_version") == CHARACTER_CROP_VERSION})
        self.panel.preview.setMinimumSize(220, 180)
        self.host_layout.addWidget(self.panel, 1)
        self.panel.region_list.currentRowChanged.connect(lambda _row: self._update_export_preview())
        self._preview_margin_changed()
        self._update_export_preview()
        self.panel.review_changed.connect(self._panel_changed)
        if self._pending_uid:
            row = next((i for i, r in enumerate(self.panel.regions) if r.uid == self._pending_uid), -1)
            if row >= 0:
                self.panel.region_list.setCurrentRow(row)
            self._pending_uid = None
        dpi = "缺失DPI：请在参数设置中指定" if record.get("dpi_missing") else f"{record['dpi'][0]:.2f} × {record['dpi'][1]:.2f} DPI"
        self.file_label.setText(f"{source.name} · {image.width} × {image.height} 像素 · {dpi}")
        model = record.get("ocr_model") or record.get("algorithm_binding", {}).get("ocr_model")
        if record["regions"] and model:
            self.file_label.setText(f"{self.file_label.text()} · {model}")
        if sum(p.stem.casefold() == source.stem.casefold() for p in self.files) > 1:
            self.file_label.setText(self.file_label.text() + " · 目录内有同名不同格式图片，按独立文件翻页")
        self.status.setText("已恢复校对记录，可继续审核。" if record["regions"] else "图片已载入。点击“分字与识别当前页”开始。")
        if not self.library and needs_resegmentation(record, image.size):
            self.status.setText("旧版分字记录需要更新。点击“分字与识别当前页”重新生成单字框。")

    def _commit_text(self):
        if self.panel:
            row = self.panel.region_list.currentRow()
            if 0 <= row < len(self.panel.regions):
                if self.panel.region_name.text().strip() != self.panel.regions[row].label:
                    self.panel.update_region_detail()

    def _panel_changed(self):
        if self.record is None or self.panel is None:
            return
        self.record["regions"] = [asdict(r) for r in self.panel.regions]
        self.record["pending_export"] = bool(self.record.get("exports"))
        self.records[self.record["source"]] = self.record
        try:
            save_record(self.output_root, self.record)
            self.status.setText("校对记录已保存；点击“保存校对并更新导出”更新文件。" if self.record["pending_export"] else "校对记录已保存。")
        except OSError as exc:
            self._message("校对记录保存失败", str(exc))
        self.refresh_pending()

    def undo_current(self):
        if self.pages.currentIndex() == 2:
            editor = self.pending_table._review_editor
            if isinstance(editor, QLineEdit):
                editor.undo()
            return
        if self.panel and not self.busy():
            self.panel.undo_review()

    def analyze_current(self):
        if self.busy() or not self.panel:
            return
        if not self.resolve_review_edits(self.analyze_current):
            return
        self._commit_text()
        source = Path(self.record["source"])
        if self.record["regions"] or self.library and self.library.review_has_history(source):
            from .desktop import ask_message
            if not ask_message(self, "重新分字与识别", "重新分析会替换当前字框和校对结果，是否继续？", "重新分析", "取消"):
                return
        root, order, index = self.output_root, self.order.currentData(), self.current_index
        project = self.library
        if project:
            order = project.character_parameters()["reading_order"]
        previous_exports = deepcopy(self.record.get("exports", {}))
        model_id = self.ocr_model.currentData()
        if project and not self.record["regions"] and project.review_has_history(source):
            from .character_project import record_path
            old_record = json.loads(record_path(root, source).read_text(encoding="utf-8"))
            previous_exports = old_record.get("exports", {})
        def job(task):
            started = time.perf_counter()
            analyze = project.analyze if project else analyze_page
            model_options = {"ocr_model_id": model_id} if not project and model_id != DEFAULT_MODEL else {}
            image = None
            try:
                image, record = analyze(source, order, task.report, task.isInterruptionRequested, **model_options)
                record["exports"] = previous_exports
                record["pending_export"] = bool(previous_exports)
                write_thumbnails(image, record, root, task.isInterruptionRequested)
                save_record(root, record)
                write_timing("单字提取", source, time.perf_counter() - started,
                             algorithm=model_info(model_id).name, 参数={"ocr_model_id": model_id})
                return {"image": image, "record": record, "index": index}
            except BaseException as exc:
                write_timing("单字提取", source, time.perf_counter() - started,
                             algorithm=model_info(model_id).name, status="失败", detail=str(exc),
                             参数={"ocr_model_id": model_id})
                if image is not None:
                    image.close()
                raise
        self._start("analyze", job)

    def export_current(self, overwrite=False, automatic=False):
        if self.busy() or not self.panel or not self.record:
            return
        self._commit_text()
        record, settings, root = deepcopy(self.record), self.settings(), self.output_root
        include = record.get("include_pending", True) if automatic else bool(self.scope.currentData())
        if not include and not record.get("exports") and not any(r["status"] == "已确认" for r in record["regions"]):
            self._message("没有可导出的文字", "没有已确认文字，可将导出范围改为“当前页全部文字”。")
            return
        self._export_automatic = automatic
        image = self.panel.image
        def job(task):
            paths = sync_exports(image, record, root, settings, include, task.report,
                                 task.isInterruptionRequested, overwrite)
            record["include_pending"] = include
            record["pending_export"] = False
            # 图片文件已提交，即使此时收到取消也要补全提交记录。
            write_thumbnails(image, record, root)
            save_record(root, record)
            return {"record": record, "count": len(paths)}
        self._start("export", job)

    def batch_export(self):
        if self.busy() or not self.files:
            return
        if not self.resolve_review_edits(self.batch_export):
            return
        self._commit_text()
        from .desktop import ask_message
        if not ask_message(self, "自动批量提取并导出",
            f"将处理当前目录中的 {len(self.files)} 张图片（不含子目录）。\n"
            "已有校对记录会复用，含整列长框的旧版记录除外，这些页面会重新分字与识别。\n"
            "未识别字先以“未识别”命名，完成后进入补名清单。\n"
            "已存在且不属于本项目的文件会报告冲突，不自动覆盖。", "开始批量处理", "取消"):
            return
        files, root, config = list(self.files), self.output_root, self.settings()
        project = self.library
        self.log.setRowCount(0)
        def job(task):
            started = time.perf_counter()
            completed, failed = [], []
            for i, source in enumerate(files):
                if task.isInterruptionRequested():
                    break
                image, item_started = None, time.perf_counter()
                model_id = config.get("ocr_model_id", DEFAULT_MODEL)
                try:
                    record = load_record(root, source)
                    if project and record is None and project.review_has_history(source):
                        raise ValueError("初始化图已有更新，请在工作台确认后重新分字，以保留原有导出。")
                    stale = not project and record is not None and needs_resegmentation(record, record.get("size", (0, 0)))
                    if stale:
                        task.report(5, f"{source.name}：更新旧版单字边界，保留校对结果")
                        image = read_text_image(source)
                        record = refresh_record_geometry(image, record)
                    elif record is None or not record.get("regions") and record.get("analyzed") is False:
                        previous_exports = record.get("exports", {}) if record else {}
                        analyze = project.analyze if project else analyze_page
                        model_options = {"ocr_model_id": model_id} if not project and model_id != DEFAULT_MODEL else {}
                        image, record = analyze(source, config["reading_order"], task.report,
                                                task.isInterruptionRequested, **model_options)
                        record["exports"] = previous_exports
                        record["pending_export"] = bool(previous_exports)
                    else:
                        task.report(5, f"{source.name}：复用已有校对记录")
                        need_thumbnails = (record.get("pending_export")
                            or record.get("thumbnail_version") != CHARACTER_CROP_VERSION or any(
                            not thumbnail_path(root, source, r["uid"]).exists()
                            or record.get("thumbnail_boxes", {}).get(r["uid"])
                            != [r["x"], r["y"], r["width"], r["height"]] for r in record["regions"]))
                        if needs_export_pixels(record, root, config) or need_thumbnails:
                            image = read_text_image(source)
                    # 即使后续因文件冲突或缺少分辨率而无法导出，也要保留已有识别和校对成果。
                    save_record(root, record)
                    if image is not None:
                        write_thumbnails(image, record, root, task.isInterruptionRequested)
                    sync_exports(image, record, root, config, True, task.report,
                                 task.isInterruptionRequested)
                    record["include_pending"] = True
                    record["pending_export"] = False
                    save_record(root, record)
                    completed.append(record)
                    elapsed = time.perf_counter() - item_started
                    write_timing("单字提取", source, elapsed,
                                 algorithm=model_info(model_id).name,
                                 参数={"ocr_model_id": model_id})
                    detail = f"完成，{len(record['regions'])}字，耗时 {elapsed:.2f} 秒"
                except CharacterCancelled:
                    write_timing("单字提取", source, time.perf_counter() - item_started,
                                 algorithm=model_info(model_id).name, status="已取消",
                                 参数={"ocr_model_id": model_id})
                    break
                except Exception as exc:
                    failed.append(f"{source.name}：{exc}")
                    elapsed = time.perf_counter() - item_started
                    write_timing("单字提取", source, elapsed,
                                 algorithm=model_info(model_id).name, status="失败", detail=str(exc),
                                 参数={"ocr_model_id": model_id})
                    detail = f"失败：{exc}，耗时 {elapsed:.2f} 秒"
                finally:
                    if image is not None:
                        image.close()
                task.overall.emit(i + 1, len(files), f"{source.name}：{detail}")
            return {"batch": True, "records": completed, "failed": failed,
                    "cancelled": task.isInterruptionRequested(),
                    "elapsed": time.perf_counter() - started, "total": len(files)}
        self._start("batch", job)

    def _completed(self, result):
        if self._closing:
            if "image" in result:
                result["image"].close()
            return
        self.task.wait()
        kind = self._kind
        self.task = None
        if result.get("review_save"):
            self.records.update(result["records"])
            for key in result["saved"]:
                self._review_drafts.pop(key, None)
                self._review_errors.pop(key, None)
                self._review_checked.discard(key)
            for failure in result["failed"]:
                for key in self._review_drafts:
                    if key[0] == failure["source"]:
                        self._review_errors[key] = failure["message"]
            if self.record and self.record["source"] in result["records"]:
                self.record = result["records"][self.record["source"]]
                details = {r["uid"]: r for r in self.record["regions"]}
                for region in self.panel.regions:
                    updated = details.get(region.uid)
                    if updated:
                        region.label, region.status = updated["label"], updated["status"]
                        region.manually_reviewed = updated.get("manually_reviewed", False)
                self.panel.refresh_table()
            state = "保存已取消" if result["cancelled"] else "保存完成"
            self.status.setText(f"{state}：已保存 {len(result['saved'])} 条，剩余 {len(self._review_drafts)} 条，"
                                f"耗时 {result['elapsed']:.2f} 秒。")
        elif result.get("batch"):
            self._scan_records()
            failures = result["failed"]
            message = ("批量已取消" if result["cancelled"] else "全部图片处理完成")
            message += f"：成功 {len(result['records'])}/{result['total']}，失败 {len(failures)}，总耗时 {result['elapsed']:.2f} 秒。"
            self.status.setText(message + "请先补充未识别字，再切换“全部图片”逐页审核。")
            self.batch_summary.setText(message)
            self.pending_button.setChecked(True)
            self.refresh_pending()
            if failures:
                self._message("部分图片未完成", "\n".join(failures[:20]))
            if self._pending_entries:
                index, _, region = self._pending_entries[0]
                self._pending_uid = region["uid"]
                self._next_index = index
            else:
                self._next_index = self.current_index if self.current_index >= 0 else (0 if self.files else None)
        elif result.get("cancelled"):
            self.status.setText("任务已取消。已完成的导出和校对记录予以保留。")
            self._next_index = None
        elif "image" in result:
            self._show_page(result["image"], result["record"], result["index"])
            if kind == "analyze":
                self.status.setText(f"当前图片分字识别完成，耗时 {result['record']['analysis_seconds']:.2f} 秒。")
        elif kind == "export":
            self.record = result["record"]
            self.records[self.record["source"]] = self.record
            details = {r["uid"]: r for r in self.record["regions"]}
            for region in self.panel.regions:
                region.needs_review = details[region.uid].get("needs_review", False)
            self.panel.select_region(self.panel.region_list.currentRow())
            self.status.setText(f"校对与导出已更新，共 {result['count']} 个单字。")
        self.item_progress.setValue(100)
        if result.get("review_save") and not result["cancelled"]:
            self.total_progress.setValue(100)
        self.refresh_pending()
        self.refresh_navigation()
        self.persist_settings()
        if self._next_index is not None:
            target, self._next_index = self._next_index, None
            self.load_page(target)
        if result.get("review_save"):
            conflicts = [f for f in result["failed"] if f["conflict"]]
            if conflicts and not result["cancelled"]:
                from .desktop import ask_message
                message = "\n".join(f["message"] for f in conflicts[:8])
                if ask_message(self, "部分单字文件已存在", message + "\n是否覆盖这些图片的同名文件并重试未保存修改？", "覆盖并重试", "保留草稿"):
                    self.save_all_review_edits(overwrite_sources={f["source"] for f in conflicts})
                    return
            if self._review_drafts or result["cancelled"]:
                self._after_review_save = None
            elif self._after_review_save:
                continuation, self._after_review_save = self._after_review_save, None
                continuation()

    def _failed(self, message):
        self.task.wait()
        kind = self._kind
        target = self._next_index
        automatic = self._export_automatic
        self.task = None
        self._next_index = None
        if kind == "review_save":
            self._after_review_save = None
        self.status.setText("任务失败：" + message)
        self.refresh_navigation()
        if kind == "export" and "目标文件已存在或被外部修改" in message:
            from .desktop import ask_message
            if ask_message(self, "单字文件已存在", message + "\n是否覆盖本次导出涉及的同名文件？", "覆盖", "取消"):
                # 确认后继续原操作，并沿用用户选定的导出范围和目标页。
                self._next_index = target
                self.export_current(overwrite=True, automatic=automatic)
                return
            self.status.setText("已取消覆盖，仍停留当前页；校对记录已保留，现有单字文件未覆盖。")
            return
        self._message("单字任务未完成", message)

    def cancel_task(self):
        if self.task:
            self.task.requestInterruption()
            self.status.setText("正在取消，将在当前阶段结束后停止…")

    def _eligible(self):
        mode = self.page_filter.currentIndex()
        if mode == 0:
            return list(range(len(self.files)))
        result = []
        for i, source in enumerate(self.files):
            record = self.records.get(str(source.resolve()))
            if record and ((mode == 1 and any(r["label"] in ("", "未识别") for r in record["regions"]))
                    or (mode == 2 and any(not r.get("manually_reviewed") for r in record["regions"]))):
                result.append(i)
        return result

    def navigate(self, offset):
        eligible = self._eligible()
        candidates = [i for i in eligible if i > self.current_index] if offset > 0 else [i for i in eligible if i < self.current_index]
        if candidates:
            self.go_to(candidates[0] if offset > 0 else candidates[-1])

    def go_to(self, index):
        if self.busy() or index == self.current_index or not 0 <= index < len(self.files):
            return
        self._commit_text()
        if self.record and self.record.get("pending_export") and self.record.get("exports"):
            self._next_index = index
            self.export_current(automatic=True)
        else:
            self.load_page(index)

    def refresh_navigation(self):
        busy = self.busy()
        total = len(self.files)
        self.page_label.setText(f"{self.current_index + 1 if self.current_index >= 0 else 0} / {total}")
        self.jump_spin.blockSignals(True)
        self.jump_spin.setRange(1, max(1, total))
        self.jump_spin.setValue(max(1, self.current_index + 1))
        self.jump_spin.blockSignals(False)
        self.jump_spin.setEnabled(not busy and total > 0)
        eligible = self._eligible()
        self.previous_button.setEnabled(not busy and any(i < self.current_index for i in eligible))
        self.next_button.setEnabled(not busy and any(i > self.current_index for i in eligible))
        self.analyze_button.setEnabled(not busy and self.panel is not None)
        self.export_button.setEnabled(not busy and self.panel is not None
                                      and bool(self.panel.regions or self.record.get("exports")))
        if self.pages.currentIndex() == 2:
            self.export_button.setEnabled(not busy and bool(self._review_drafts))
        self.batch_button.setEnabled(not busy and bool(total and self.output_root))
        self.cancel_button.setEnabled(busy)
        for control in (self.order, self.format_combo, self.margin, self.scope, self.unify, self.missing_dpi):
            control.setEnabled(not busy)
        self.white.setEnabled(not busy and self.format_combo.currentData() in LAYERED_FORMATS)
        self.dpi.setEnabled(not busy and self.unify.isChecked())
        self.fallback_dpi.setEnabled(not busy and self.missing_dpi.isChecked())
        self.pending_table.setEnabled(not busy)
        self.template_controls.setEnabled(not busy)
        self.ocr_threshold.setEnabled(not busy)
        self.ocr_model.setEnabled(not busy)
        if self.library:
            for control in (self.format_combo, self.white, self.unify, self.dpi,
                            self.missing_dpi, self.fallback_dpi):
                control.setEnabled(False)
        self._update_review_actions()
        if self.panel:
            self.panel.setEnabled(not busy)
            self.panel.details_widget.setEnabled(not busy)

    def refresh_pending(self):
        self.pending_table.commit_editor()
        selected = (self._review_key(self.pending_table.currentRow())
                    if 0 <= self.pending_table.currentRow() < len(getattr(self, "_pending_entries", [])) else None)
        entries = []
        mode = self.review_filter.currentIndex()
        unrecognized = 0
        for index, source in enumerate(self.files):
            record = self.records.get(str(source.resolve()))
            if record:
                for i, region in enumerate(record["regions"]):
                    unknown = region["label"] in ("", "未识别")
                    unrecognized += int(unknown)
                    # 保存前，草稿保留在原筛选列表内。
                    include = (unknown if mode == 0 else region.get("status") == "待校对" if mode == 1
                               else not region.get("manually_reviewed") if mode == 2 else True)
                    if include:
                        entries.append((index, i, region))
        self._pending_entries = entries
        self.pending_button.setText(f"未识别清单（{unrecognized}）")
        self.pages.setTabText(2, f"未识别与待校对（{unrecognized}）")
        self.workflow_tabs.setTabText(1, f"批量校对（{unrecognized}）")
        self._update_review_actions()
        if self.pages.currentIndex() != 2:
            self.refresh_navigation()
            return
        table = self.pending_table
        blocked = table.blockSignals(True)
        table.setUpdatesEnabled(False)
        self._rendering_review = True
        try:
            table.setRowCount(len(entries))
            for row, (index, order, region) in enumerate(entries):
                key = (str(self.files[index].resolve()), region["uid"])
                values = ("", self.files[index].name, f"{order + 1:03d}", "", "", "", "")
                for col, value in enumerate(values):
                    item = QTableWidgetItem(value)
                    flags = Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable
                    if col in (4, 5):
                        flags |= Qt.ItemFlag.ItemIsEditable
                    if col == 0:
                        flags |= Qt.ItemFlag.ItemIsUserCheckable
                        item.setData(Qt.ItemDataRole.UserRole, key)
                        item.setCheckState(Qt.CheckState.Checked if key in self._review_checked else Qt.CheckState.Unchecked)
                    item.setFlags(flags)
                    table.setItem(row, col, item)
                self._paint_review_row(row)
            table.refresh_page()
            row = next((i for i in range(len(entries)) if self._review_key(i) == selected), -1)
            if row >= 0:
                table.setCurrentCell(row, 4)
        finally:
            table.blockSignals(blocked)
            table.setUpdatesEnabled(True)
            self._rendering_review = False
        self._review_page_changed()
        if 0 <= table.currentRow() < len(entries):
            self._pending_selected(table.currentRow())
        if not entries:
            self.pending_preview.clear()
            self.pending_preview.setText("当前范围没有待审核文字")
        self.refresh_navigation()

    def _review_page_changed(self):
        if self._rendering_review:
            return
        self.review_select_page.setChecked(False)
        table = self.pending_table
        blocked = table.blockSignals(True)
        try:
            # 即使审核全部页面，也只解码当前可见的五张缩略图。
            start = table.page * table.page_size
            for row in range(start, min(table.rowCount(), start + table.page_size)):
                item = table.item(row, 3)
                if item is None or not item.icon().isNull():
                    continue
                index, _order, region = self._pending_entries[row]
                key = self._review_key(row)
                path = thumbnail_path(self.output_root, self.files[index], region["uid"]) if self.output_root else None
                record = self.records.get(key[0], {})
                box = [region["x"], region["y"], region["width"], region["height"]]
                if (path and path.exists() and record.get("thumbnail_boxes", {}).get(region["uid"]) == box
                        and record.get("thumbnail_version") == CHARACTER_CROP_VERSION):
                    original = QPixmap(str(path)).scaled(36, 36, Qt.AspectRatioMode.KeepAspectRatio,
                                                        Qt.TransformationMode.SmoothTransformation)
                    canvas = QPixmap(40, 40)
                    canvas.fill(QColor("white"))
                    painter = QPainter(canvas)
                    painter.drawPixmap((40 - original.width()) // 2, (40 - original.height()) // 2, original)
                    painter.end()
                    item.setIcon(QIcon(canvas))
                elif self.panel and self.record and self.record["source"] == key[0]:
                    cached = self.panel._thumbnail_cache.get(region["uid"])
                    if cached and list(cached[0]) == box:
                        item.setIcon(QIcon(cached[1]))
        finally:
            table.blockSignals(blocked)

    def open_pending(self, row, _column):
        if self.busy() or not 0 <= row < len(self._pending_entries):
            return
        index, order, region = self._pending_entries[row]
        self.pages.setCurrentIndex(0)
        if index == self.current_index and self.panel:
            self.panel.region_list.setCurrentRow(order)
        else:
            self._pending_uid = region["uid"]
            self.go_to(index)

    def _toggle_pending(self, visible):
        if visible:
            self.pages.setCurrentIndex(2)
            self.refresh_pending()

    def _message(self, title, message):
        from .desktop import show_message
        show_message(self, QMessageBox.Icon.Information, title, message)

    def shutdown(self):
        self._closing = True
        QApplication.instance().removeEventFilter(self)
        if self.task:
            self.task.requestInterruption()
            self.task.wait()
        self._commit_text()
        self.persist_settings()
        self._clear_panel()
