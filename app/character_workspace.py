"""ImageLab 中可独立浏览的单字工作台。"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
import json
from operator import itemgetter
from pathlib import Path
import time
import traceback

from PIL import Image
from PySide6.QtCore import QEvent, QPointF, Qt, QThread, Signal, QSize
from PySide6.QtGui import QIcon, QKeySequence, QShortcut, QPixmap, QPainter, QColor, QWheelEvent
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QFileDialog,
    QFormLayout, QHBoxLayout, QLabel, QLineEdit, QMessageBox, QProgressBar,
    QPushButton, QSpinBox, QTableWidgetItem,
    QVBoxLayout, QWidget, QTabWidget, QSizePolicy, QHeaderView, QApplication, QFrame)
from PySide6.QtWidgets import QTabBar

from .character_project import (DEFAULT_SETTINGS, CharacterCancelled, analyze_page,
    fingerprint, load_record, page_files, regions_from_record, save_record,
    source_resolution, sync_exports, thumbnail_path, write_thumbnails, needs_export_pixels,
    needs_resegmentation, refresh_record_geometry, recognize_for_review, segment_page_regions,
    flag_outside_character_table, has_saved_characters, saved_character_paths,
    recognize_saved_page, ocr_is_complete, pending_ocr_uids, character_filename)
from .exporting import LAYERED_FORMATS, read_text_image
from .ocr_models import DEFAULT_MODEL, MODELS, model_info, pipeline_info
from .character_order import number_character_regions, ordered_character_records
from .segmentation import CHARACTER_CROP_VERSION
from .workspace_position import position_index, restore_scroll, restore_view, view_position
from .reference_text import ReferenceMatcher, group_reference_bands, read_reference
from .reference_review_ui import ReferenceReviewList
from .widgets import (NoWheelComboBox, NoWheelDoubleSpinBox, NoWheelSpinBox, PageJumpSpinBox, alt_wheel_is_active,
                      white_background_pixmap)
from .layout_widgets import PagedTable, TaskProgressLine
from .review_widgets import ReviewTable
from .character_review import save_review_edits
from .timing import write_timing
from .diagnostics import DiagnosticRun, current_run, task_checkpoint


class CharacterTask(QThread):
    progress = Signal(int, str)
    overall = Signal(int, int, str)
    completed = Signal(object)
    failed = Signal(str)

    def __init__(self, job, parent=None, *, diagnostic=None):
        super().__init__(parent)
        self.job = job
        self.diagnostic = diagnostic

    def run(self):
        token = current_run.set(self.diagnostic)
        try:
            task_checkpoint("后台任务开始")
            result = self.job(self)
            task_checkpoint("后台结果准备发送")
            self.completed.emit(result)
            task_checkpoint("后台结果已发送")
        except CharacterCancelled:
            task_checkpoint("后台任务已取消")
            self.completed.emit({"cancelled": True})
        except Exception as exc:
            if self.diagnostic:
                task_checkpoint("后台任务异常", 异常堆栈=traceback.format_exc())
            self.failed.emit(str(exc))
        finally:
            current_run.reset(token)

    def report(self, value, message):
        if self.isInterruptionRequested():
            raise CharacterCancelled()
        self.progress.emit(value, message)


class CharacterWorkspace(QWidget):
    """管理单字工作台的路径、参数、页面状态和任务。"""

    stage_changed = Signal()
    library_page_counts = Signal(object, object)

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
        self.library = None
        self.workflow_stage = "extract"
        self.page_dirty = False
        self._saved_page = None
        self._after_page_save = None
        self._position_restore = None
        self._batch_completion = None
        self._save_after_analyze = False
        self.reference_matcher = None
        self.reference_path = None
        self._restore_reference = None
        self._reference_generation = 0
        self._reference_worker = None
        self._reference_pending = None
        self._reference_list = None
        self._reference_list_active = False
        self._reference_list_valid = False
        self._reference_drafts = {}
        self._reference_locate_uid = None
        self._after_reference_save = None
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
        self.paths_widget = QWidget()
        paths = QHBoxLayout(self.paths_widget)
        paths.setContentsMargins(0, 0, 0, 0)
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
        self.nav_widget = QWidget()
        nav = QHBoxLayout(self.nav_widget)
        nav.setContentsMargins(0, 0, 0, 0)
        nav.setSpacing(12)
        self.previous_button, self.next_button = QPushButton("上一张"), QPushButton("下一张")
        for button in (self.previous_button, self.next_button):
            button.setMinimumWidth(75)
        self.previous_button.clicked.connect(lambda: self.navigate(-1))
        self.next_button.clicked.connect(lambda: self.navigate(1))
        self.page_label = QLabel("0 / 0")
        self.page_label.setMinimumWidth(68)
        self.page_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        nav.addWidget(self.previous_button)
        nav.addWidget(self.page_label)
        nav.addWidget(self.next_button)
        nav.addWidget(QLabel("跳至"))
        self.jump_spin = PageJumpSpinBox()
        self.jump_spin.setRange(1, 999999)
        self.jump_spin.editingFinished.connect(lambda: self.go_to(self.jump_spin.value() - 1))
        nav.addWidget(self.jump_spin)
        self.page_filter = NoWheelComboBox()
        self.page_filter.addItems(["全部图片", "含未识别字的图片", "尚未人工审核的图片"])
        self.page_filter.currentIndexChanged.connect(self.refresh_navigation)
        nav.addWidget(self.page_filter)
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
        self.placeholder = QLabel("选择图片后点击“分字与识别”。\n已有校对记录会恢复，翻页不重新分析。")
        self.placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.host_layout.addWidget(self.placeholder)
        from .desktop import ImageView, OriginalThumbnailList
        self.loading_preview = ImageView("正在载入图片")
        self.loading_preview.hide()
        self.host_layout.addWidget(self.loading_preview, 1)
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
        self.ocr_model.setToolTip("七种模型共用逐字识别流程。视觉语言模型首次使用需下载权重，在纯 CPU 电脑上耗时较长。")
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
        self.batch_button = QPushButton("批量提取")
        self.batch_button.clicked.connect(self.batch_export)
        self.cancel_button = QPushButton("取消任务")
        self.cancel_button.clicked.connect(self.cancel_task)
        self.bars_widget = QWidget()
        bars = QHBoxLayout(self.bars_widget)
        bars.setContentsMargins(0, 0, 0, 0)
        self.item_progress, self.total_progress = QProgressBar(), QProgressBar()
        for title, bar in (("当前图片", self.item_progress), ("批量任务", self.total_progress)):
            bar.setRange(0, 100)
            bar.setValue(0)
            bars.addWidget(QLabel(title))
            bars.addWidget(bar, 1)
        self.legacy_bars = [bars.itemAt(index).widget() for index in range(bars.count())]
        progress_line = TaskProgressLine("等待任务", self.cancel_button)
        self.status, self.library_progress = progress_line.message, progress_line.bar
        
        self.context_panel = context_panel = QWidget()
        context_panel.setObjectName("contextPanel")
        context_layout = QVBoxLayout(context_panel)
        context_layout.setContentsMargins(8, 5, 8, 5)
        context_layout.setSpacing(3)
        self.context_layout = context_layout
        context_layout.addWidget(self.paths_widget)
        context_layout.addWidget(self.file_label)
        context_layout.addWidget(self.nav_widget)
        self.action_row = action_row = QHBoxLayout()
        for button in (self.analyze_button, self.export_button, self.batch_button):
            action_row.addWidget(button)
        action_row.addStretch()
        context_layout.addLayout(action_row)
        root.addWidget(context_panel)
        self.body = QHBoxLayout()
        self.project_actions = QWidget(objectName="contextPanel")
        self.project_actions.setFixedWidth(290)
        self.project_actions_layout = QVBoxLayout(self.project_actions)
        self.project_actions_layout.setSpacing(4)
        self.project_actions.setStyleSheet("QPushButton { min-height: 24px; }")
        self.project_stage_heading = QLabel("分字设置", objectName="libraryHeading")
        self.project_actions_layout.addWidget(self.project_stage_heading)
        self._stage_controls = {"extract": [], "ocr": []}
        self.project_segment = NoWheelComboBox()
        self.project_ocr = NoWheelComboBox()
        self.reference_checkbox = QCheckBox("经文参考")
        self.reference_checkbox.setToolTip("选择参考文本，为当前页文字提供校对候选；不会自动修改识别结果。")
        self.reference_checkbox.toggled.connect(self._reference_toggled)
        self.segment_button = QPushButton("分字")
        self.segment_button.setToolTip("使用当前选中的分字算法重新生成当前页字框")
        self.segment_button.clicked.connect(self.segment_current)
        self.ocr_button = QPushButton("文字识别")
        self.ocr_button.setToolTip("使用当前选中的文字识别算法识别当前页字框")
        self.ocr_button.clicked.connect(self.recognize_current)
        for text, combo, action in (("分字算法", self.project_segment, self.segment_button),
                                    ("文字识别算法", self.project_ocr, self.ocr_button)):
            group = QWidget()
            group_layout = QVBoxLayout(group)
            group_layout.setContentsMargins(0, 0, 0, 0)
            group_layout.setSpacing(4)
            label = QLabel(text)
            label.setBuddy(combo)
            label_row = QHBoxLayout()
            label_row.setContentsMargins(0, 0, 0, 0)
            label_row.addWidget(label)
            if combo is self.project_ocr:
                label_row.addStretch(1)
                label_row.addWidget(self.reference_checkbox)
            group_layout.addLayout(label_row)
            row = QHBoxLayout()
            row.setContentsMargins(0, 0, 0, 0)
            row.addWidget(combo, 1)
            row.addWidget(action)
            group_layout.addLayout(row)
            self.project_actions_layout.addWidget(group)
            self._stage_controls["extract" if combo is self.project_segment else "ocr"].append(group)
            combo.activated.connect(lambda _index: self.status.setText("所选算法将在下一次执行时生效。"))
        self.project_page_actions = QVBoxLayout()
        self.project_page_separator = QFrame()
        self.project_page_separator.setFrameShape(QFrame.Shape.HLine)
        self.project_page_separator.setFrameShadow(QFrame.Shadow.Sunken)
        self.project_page_separator.setObjectName("projectPageSeparator")
        self.project_actions_layout.addWidget(self.project_page_separator)
        self.project_actions_layout.addLayout(self.project_page_actions)
        self.project_list_heading = QLabel("初始化图", objectName="libraryHeading")
        self.project_actions_layout.addWidget(self.project_list_heading)
        self.project_file_search = QLineEdit()
        self.project_file_search.setPlaceholderText("查找文件名")
        self.project_file_search.textChanged.connect(self._filter_project_files)
        self.project_actions_layout.addWidget(self.project_file_search)
        self.project_file_filter = NoWheelComboBox()
        self.project_file_filter.addItem("全部状态", "all")
        for state in ("待提取", "待审核", "已审核", "未保存"):
            self.project_file_filter.addItem(state, state)
        self.project_file_filter.currentIndexChanged.connect(self._filter_project_files)
        self.project_actions_layout.addWidget(self.project_file_filter)
        self.project_files = OriginalThumbnailList()
        self.project_files.setToolTip("显示已有初始化图、可进行单字提取的原图")
        self.project_files.currentRowChanged.connect(self._select_project_file)
        self.project_actions_layout.addWidget(self.project_files, 1)
        self.project_actions.hide()
        self.body.addWidget(self.project_actions)
        self.body.addWidget(self.pages, 1)
        root.addLayout(self.body, 1)
        self.library_actions = QWidget()
        self.library_actions_layout = QHBoxLayout(self.library_actions)
        self.library_actions_layout.setContentsMargins(0, 4, 0, 0)
        self.library_actions_layout.addStretch(1)
        self.library_actions.hide()
        root.addWidget(self.library_actions)
        root.addWidget(self.bars_widget)
        root.addWidget(progress_line)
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
        if not isinstance(event, QWheelEvent) or not self.panel or not self.panel.preview.isVisible():
            return False
        if not alt_wheel_is_active(event):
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
        if event.type() == QEvent.Type.Wheel and isinstance(event, QWheelEvent):
            if self.route_wheel_event(event):
                return True
        return super().eventFilter(watched, event)

    def _page_changed(self, index):
        self.pending_table.commit_editor()
        self.export_button.setText("提取并保存" if self.library else
                                   "保存全部修改" if index == 2 else "保存校对并更新导出")
        if self.library:
            self._update_stage_labels()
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
        if self.library:
            if not self.panel or not self.record:
                return
            if not self.panel.regions and self.workflow_stage == "extract":
                self._save_after_analyze = True
                self.segment_current()
            elif self.page_dirty:
                self.save_library_page()
            else:
                self.status.setText("当前页已经保存，无需重复保存。")
        elif self.pages.currentIndex() == 2:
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
            from .library_project import published_binding
            binding = self.library.data["bindings"]["characters"]
            binding["template"] = self.character_template.currentText()
            values = self.template_parameters()
            binding["params"].update({key: value for key, value in values.items() if not key.startswith("ocr_")})
            model_id = values["ocr_model_id"]
            recognition = self.library.data["bindings"]["ocr"]
            recognition = published_binding("ocr", model_id, recognition["template"],
                {**recognition["params"], "ocr_model_id": model_id, "ocr_threshold": values["ocr_threshold"]})
            self.library.data["bindings"]["ocr"] = recognition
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

    def set_library_layout(self, active):
        self.workflow_tabs.setVisible(not active)
        self.task_records_button.setVisible(not active)
        self.paths_widget.setVisible(not active)
        self.project_actions.setVisible(active)
        self.library_actions.setVisible(active)
        self.project_notice.hide()
        self.file_label.setVisible(True)
        self.context_panel.setVisible(not active)
        controls = (self.analyze_button, self.export_button, self.batch_button)
        for index, control in enumerate(controls):
            self.action_row.removeWidget(control)
            self.project_actions_layout.removeWidget(control)
            self.project_page_actions.removeWidget(control)
            self.library_actions_layout.removeWidget(control)
            if active:
                self.library_actions_layout.addWidget(control)
            else:
                self.action_row.insertWidget(index, control)
        if active:
            self.nav_widget.layout().setAlignment(Qt.AlignmentFlag.AlignCenter)
        else:
            self.nav_widget.layout().setAlignment(Qt.AlignmentFlag.AlignLeft)
            self.context_layout.insertWidget(1, self.file_label)
            self.context_layout.insertWidget(2, self.nav_widget)
        self.page_filter.setVisible(not active)
        self.analyze_button.setText("分字与识别" if active else "分字与识别当前页")
        self.export_button.setText("提取并保存" if active else "保存校对并更新导出")
        self.batch_button.setText("批量提取" if active else "批量提取并导出")
        if active:
            self._update_stage_labels()

    def set_workflow_stage(self, stage):
        """由首页选择工作区，工作区内不增加重复入口。"""
        self.workflow_stage = stage
        self._update_stage_labels()
        self.stage_changed.emit()

    def _update_stage_labels(self):
        extraction = self.workflow_stage == "extract"
        library_layout = not self.project_actions.isHidden()
        self.project_page_separator.setVisible(library_layout and extraction)
        self.project_file_filter.setVisible(library_layout and extraction)
        self.library_actions.setVisible(library_layout and not extraction)
        if library_layout:
            for control in (self.analyze_button, self.batch_button):
                self.library_actions_layout.removeWidget(control)
                self.project_page_actions.removeWidget(control)
                target = self.project_page_actions if extraction else self.library_actions_layout
                target.addWidget(control)
            if not extraction:
                self.library_actions_layout.insertWidget(2, self.export_button)
        self.project_files.setToolTip("显示已有初始化图" if extraction else "显示已保存单字的页面")
        self.project_stage_heading.setText("分字设置" if extraction else "识别设置")
        self.project_list_heading.setText("初始化图" if extraction else "已保存单字的页面")
        for stage, controls in self._stage_controls.items():
            for control in controls:
                control.setVisible(stage == self.workflow_stage)
        self.segment_button.hide()
        self.ocr_button.hide()
        self.analyze_button.setText("提取当前页" if extraction else "识别当前页")
        self.export_button.setText("保存本页字形" if extraction else "保存识别结果")
        self.batch_button.setText("批量提取" if extraction else "批量识别")
        self.placeholder.setText("选择初始化图后点击“提取当前页”。" if extraction
                                 else "请先在单字提取中保存字形，再进入 OCR 识别。")

    def _set_page_algorithm_selection(self, record):
        """根据当前页记录恢复算法选择，没有记录时使用字库默认算法。"""
        if not self.library:
            return
        from .library_project import PAGE_BINDING_FIELDS
        for stage, combo in (("characters", self.project_segment), ("ocr", self.project_ocr)):
            binding = self.library.page_binding(stage, record)
            actual = record.get(PAGE_BINDING_FIELDS[stage])
            index = combo.findData(binding.get("algorithm"))
            if index >= 0:
                blocked = combo.blockSignals(True)
                combo.setCurrentIndex(index)
                combo.blockSignals(blocked)
            combo.setToolTip(f"已有结果使用：{actual['display_name']}" if actual and actual.get("display_name")
                             else "当前页使用字库默认算法，可单独更换。")

    def segment_current(self):
        """只执行当前页分字，保留文字识别为待处理状态。"""
        if self.busy() or not self.library or not self.panel or not self.record:
            return
        source = Path(self.record["source"])
        segment, recognition = self._project_bindings()
        if self.panel.regions:
            from .desktop import ask_message
            if not ask_message(self, "重新分字", "重新分字会替换当前页字框和文字识别结果，是否继续？", "重新分字", "取消"):
                self._save_after_analyze = False
                return
        index = self.current_index
        old = deepcopy(self.record)
        order = self.library.reading_order
        segment["params"]["reading_order"] = order
        project = self.library

        def job(task):
            started = time.perf_counter()
            task_checkpoint("开始读取初始化图", 图片=source)
            image = None
            try:
                image, result = project.extract_page(source, order, task.report,
                                                      task.isInterruptionRequested, segment)
                elapsed = time.perf_counter() - started
                result["exports"] = deepcopy(old.get("exports", {}))
                result["recognition_binding"] = deepcopy(recognition)
                result["analyzed"] = True
                result["pending_export"] = bool(result.get("exports"))
                result["analysis_seconds"] = round(elapsed, 3)
                return {"image": image, "record": result, "index": index, "operation": "segment"}
            except BaseException:
                if image is not None:
                    image.close()
                raise
        self._start("segment", job, diagnostic=DiagnosticRun("单字提取", "分字", 图片=source,
                    算法=segment["display_name"], 算法标识=segment["algorithm"]))

    def recognize_current(self):
        """只执行当前页文字识别，沿用已有字框。"""
        if self.busy() or not self.library or not self.panel or not self.record:
            return
        if self.workflow_stage == "ocr":
            self._recognize_saved_current()
            return
        if not self.panel.regions:
            self.status.setText("请先点击“分字”，生成当前页字框。")
            return
        self._commit_text()
        reviewed = sum(region.manually_reviewed for region in self.panel.regions)
        if reviewed:
            from .desktop import ask_message
            if not ask_message(self, "重新识别当前页", f"当前页有 {reviewed} 个已人工审核的文字。"
                               "重新识别将更新当前页全部识别文字，并恢复为待审核，是否继续？", "重新识别", "取消"):
                return
        from .library_project import running_binding
        _, recognition = self._project_bindings()
        source = Path(self.record["source"])
        index = self.current_index
        old = deepcopy(self.record)
        regions = regions_from_record({"regions": [asdict(region) for region in self.panel.regions]})
        for region in regions:
            region.manually_reviewed = False
        threshold = recognition["params"].get("ocr_threshold", self.library.character_parameters()["ocr_threshold"])
        model_id = recognition["params"].get("ocr_model_id", DEFAULT_MODEL)

        def job(task):
            started = time.perf_counter()
            image = read_text_image(source)
            try:
                executed = running_binding("ocr", recognition)
                task.report(10, f"正在使用“{recognition['display_name']}”识别文字")
                ocr_started = time.perf_counter()
                recognize_for_review(image, regions, threshold, task.report, model_id)
                flag_outside_character_table(regions, executed["params"].get("review_characters", ""))
                elapsed = time.perf_counter() - ocr_started
                write_timing("文字识别", source, elapsed, algorithm=model_info(model_id).name, 版本=executed)
                result = deepcopy(old)
                result["regions"] = [asdict(region) for region in regions]
                result["recognition_binding"] = executed
                result.setdefault("stage_seconds", {})["ocr"] = round(elapsed, 3)
                result["ocr_model"] = model_info(model_id).name
                result["ocr_model_id"] = model_id
                result["ocr_pipeline"] = pipeline_info(model_id)
                result["analyzed"] = True
                result["pending_export"] = bool(result.get("exports"))
                result["analysis_seconds"] = round(time.perf_counter() - started, 3)
                return {"image": image, "record": result, "index": index, "operation": "recognize"}
            except BaseException:
                image.close()
                raise
        self._start("recognize", job, diagnostic=DiagnosticRun("单字提取", "文字识别", 图片=source,
                                                                 模型=model_id, 字框数=len(regions)))

    def _recognize_saved_current(self):
        """OCR 工作区以已保存单字为输入，可仅更新上次改动的字框。"""
        if not has_saved_characters(self.record):
            self._message("尚未保存单字", "请先在单字提取中提取并保存当前页字形。")
            return
        self._commit_text()
        from .library_project import binding_changed
        _, recognition = self._project_bindings()
        pending_only = bool(pending_ocr_uids(self.record))
        if binding_changed("ocr", self.record.get("recognition_binding", {}), recognition):
            pending_only = False
        if not pending_only and any(region.manually_reviewed for region in self.panel.regions):
            from .desktop import ask_message
            if not ask_message(self, "重新识别", "重新识别会替换当前页已有识别结果和人工审核状态，是否继续？",
                               "重新识别", "取消"):
                return
        source, root, index = Path(self.record["source"]), self.output_root, self.current_index
        previous = deepcopy(self.record)

        def job(task):
            started = time.perf_counter()
            record = recognize_saved_page(root, previous, recognition, task.report,
                                           task.isInterruptionRequested, pending_only=pending_only)
            image = read_text_image(source)
            record["analysis_seconds"] = time.perf_counter() - started
            return {"image": image, "record": record, "index": index}

        self._start("recognize", job, diagnostic=DiagnosticRun("OCR识别", "识别已保存单字",
                    图片=source, 模型=recognition["algorithm"]))

    def _filter_project_files(self):
        query = self.project_file_search.text().strip().casefold()
        state = self.project_file_filter.currentData() if self.workflow_stage == "extract" else "all"
        for row in range(self.project_files.count()):
            item = self.project_files.item(row)
            matches_name = query in item.toolTip().casefold() or query in self.files[row].name.casefold()
            matches_state = state == "all" or self._project_file_state(row) == state
            item.setHidden(not (matches_name and matches_state))
        self.project_files.schedule_thumbnails()
        self.refresh_navigation()

    def _project_file_state(self, row):
        """使用分字的保存和审核状态进行筛选，与文字识别状态分开。"""
        if row == self.current_index and self.page_dirty:
            return "未保存"
        record = self.records.get(self._project_source_keys[row])
        if not has_saved_characters(record):
            return "待提取"
        reviewed = all(region.get("segmentation_reviewed", False) for region in record["regions"])
        return "已审核" if reviewed else "待审核"

    def _select_project_file(self, index):
        if index >= 0:
            self.go_to(index)
            self._sync_project_selection(scroll=False)

    def _sync_project_selection(self, scroll=True):
        blocked = self.project_files.blockSignals(True)
        self.project_files.setCurrentRow(self.current_index)
        current = self.project_files.currentItem()
        if scroll and current and not current.isHidden():
            self.project_files.scrollToItem(current)
            self.project_files.schedule_thumbnails()
        self.project_files.blockSignals(blocked)

    def _refresh_project_file_states(self):
        for row, source in enumerate(self.files):
            item = self.project_files.item(row)
            if item is None:
                continue
            record = self.records.get(self._project_source_keys[row])
            state = ("未保存" if row == self.current_index and self.page_dirty else
                     ("已识别" if ocr_is_complete(record) else "待识别") if self.workflow_stage == "ocr" else
                     self._project_file_state(row))
            updates = self.library.extraction_updates(record) if self.library else []
            if updates:
                state += " · " + ("建议重新分字" if "characters" in updates else "建议重新识别")
            text = f"{item.toolTip()}\n{state}"
            if item.text() != text:
                item.setText(text)
        self._filter_project_files()

    def _project_bindings(self):
        from .library_project import algorithm_parameters, published_binding
        bindings = self.library.data["bindings"]
        result = []
        for stage, combo in (("characters", self.project_segment), ("ocr", self.project_ocr)):
            identity = combo.currentData()
            default = bindings[stage]
            saved = self.library.page_binding(stage, self.record)
            if identity is None:
                binding = {**default, "scope": "library"}
            elif identity == saved["algorithm"]:
                binding = {**saved, "scope": saved.get("scope", "library")}
            elif identity == default["algorithm"]:
                binding = {**default, "scope": "library"}
            else:
                params = algorithm_parameters(stage, identity)
                if stage == "ocr" and default["params"].get("review_characters"):
                    params["review_characters"] = default["params"]["review_characters"]
                binding = {**published_binding(stage, identity, combo.currentText(), params), "scope": "page"}
            result.append(deepcopy(binding))
        return result

    def _set_reference_enabled(self, enabled):
        """切换当前界面的参考经文显示。"""
        self._invalidate_reference_match()
        blocked = self.reference_checkbox.blockSignals(True)
        self.reference_checkbox.setChecked(bool(enabled))
        self.reference_checkbox.blockSignals(blocked)
        if not enabled:
            self._reference_list_active = False
            self._reference_list_valid = False
            self._show_reference_view()
        if self.panel and self.panel.library_review_layout:
            self.panel.set_reference_candidates({}, enabled=enabled)

    def _reference_toggled(self, enabled):
        if not enabled:
            if self._reference_drafts:
                from .desktop import ask_message
                if not ask_message(self, "关闭经文参考", "全库核对有未保存的修改。是否丢弃修改并关闭？",
                                   "丢弃并关闭", "取消"):
                    blocked = self.reference_checkbox.blockSignals(True)
                    self.reference_checkbox.setChecked(True)
                    self.reference_checkbox.blockSignals(blocked)
                    return
                self._reference_drafts.clear()
            if self.library and self.library.data.get("reference_text"):
                try:
                    self.library.set_reference_text(None)
                except OSError as exc:
                    self._set_reference_enabled(True)
                    self._message("无法保存经文配置", str(exc))
                    return
            self.reference_matcher = None
            self.reference_path = None
            self._set_reference_enabled(False)
            if self.library and self.panel:
                self.status.setText("经文参考已关闭；识别结果和原图未改变。")
            return
        if not self.library or not self.panel or self.busy():
            self._set_reference_enabled(False)
            return
        dialog = QFileDialog(self)
        dialog.setOption(QFileDialog.Option.DontUseNativeDialog, True)
        dialog.setWindowTitle("选择参考经文")
        dialog.setFileMode(QFileDialog.FileMode.ExistingFile)
        dialog.setAcceptMode(QFileDialog.AcceptMode.AcceptOpen)
        dialog.setNameFilters(["支持的经文文件 (*.txt *.doc *.docx *.docm *.rtf)",
                               "所有文件 (*)"])
        dialog.setLabelText(QFileDialog.DialogLabel.Accept, "选择")
        dialog.setLabelText(QFileDialog.DialogLabel.Reject, "取消")
        dialog.setLabelText(QFileDialog.DialogLabel.FileName, "文件名")
        if not dialog.exec() or not dialog.selectedFiles():
            self._set_reference_enabled(False)
            return
        path = Path(dialog.selectedFiles()[0])
        if path.suffix.casefold() not in {".txt", ".doc", ".docx", ".docm", ".rtf"}:
            self._set_reference_enabled(False)
            self._message("参考经文格式不支持", "请选择 TXT、DOC、DOCX、DOCM 或 RTF 文件。")
            return
        if not self.panel or not self.record:
            self._set_reference_enabled(False)
            return
        self._load_reference(path, persist=True)

    def _load_reference(self, path, *, persist=False):
        def job(task):
            task.report(5, "正在读取参考经文")
            text = read_reference(path)
            task.report(45, "正在建立经文查找索引")
            matcher = ReferenceMatcher(text)
            task.report(100, "参考经文已载入")
            return {"path": path, "matcher": matcher, "persist": persist}

        self._start("reference_load", job)

    def _invalidate_reference_match(self):
        self._reference_generation += 1
        self._reference_pending = None

    def _nearby_reference_records(self):
        """只取附近已保存的 OCR 记录，不读取图片或调用识别。"""
        keys = getattr(self, "_project_source_keys", ())
        for offset in (-1, 1, -2, 2, -3, 3):
            index = self.current_index + offset
            record = self.records.get(keys[index]) if 0 <= index < len(keys) else None
            if (record and record.get("analyzed", True) and record.get("regions")
                    and record["reading_order"] == self.panel.reading_order):
                yield record

    @staticmethod
    def _reference_record_bands(record):
        numbered = number_character_regions(record["regions"], record["reading_order"],
                                            box=itemgetter("x", "y", "width", "height"))
        bands = group_reference_bands((code, "" if region.get("ocr_pending") else region["label"])
                                      for region, code in numbered)
        return numbered, bands

    @staticmethod
    def _nearby_reference_bands(records, count):
        """本页有歧义时才对附近的已有识别记录分组。"""
        nearby = []
        for record in records:
            _, bands = CharacterWorkspace._reference_record_bands(record)
            if len(bands) == count:
                nearby.append(bands)
        return tuple(nearby)

    def _refresh_reference_candidates(self):
        self._invalidate_reference_match()
        panel = self.panel
        matcher = self.reference_matcher
        if self._closing or not self.library or not panel or not panel.library_review_layout:
            return
        enabled = self.reference_checkbox.isChecked() and matcher is not None
        panel.set_reference_candidates({}, enabled=enabled, loading=enabled and bool(panel.regions))
        if not enabled or not panel.regions:
            return
        regions = tuple(panel.regions)
        identities = tuple(region.uid for region in regions)
        bands = group_reference_bands((code, "" if region.ocr_pending else region.label)
                                      for code, region in zip(panel.preview.region_numbers, regions))
        nearby_records = tuple(self._nearby_reference_records()) if len(bands) >= 2 else ()
        source = self.record["source"]
        generation = self._reference_generation

        def job(_task):
            started = time.perf_counter()
            candidates = matcher.review_bands(bands, nearby=(
                lambda: self._nearby_reference_bands(nearby_records, len(bands))) if nearby_records else ())
            write_timing("经文匹配", source, time.perf_counter() - started,
                         detail=f"{len(bands)} 列或行，{sum('character' in x for x in candidates.values())} 个候选")
            return generation, {identities[row]: candidate for row, candidate in candidates.items()}

        self._reference_pending = (generation, job)
        self._start_reference_match()

    def _start_reference_match(self):
        if self._closing or self._reference_worker or not self._reference_pending:
            return
        generation, job = self._reference_pending
        self._reference_pending = None
        worker = self._reference_worker = CharacterTask(job, self)
        worker.reference_generation = generation
        worker.completed.connect(self._reference_match_completed)
        worker.failed.connect(self._reference_match_failed)
        worker.finished.connect(self._reference_match_finished)
        worker.start()

    def _reference_match_completed(self, result):
        generation, candidates = result
        if (not self._closing and generation == self._reference_generation
                and self.panel and self.reference_checkbox.isChecked()):
            self.panel.set_reference_candidates(candidates, enabled=True)

    def _reference_match_failed(self, _message):
        worker = self.sender()
        if worker and worker.reference_generation == self._reference_generation and not self._closing and self.panel:
            self.panel.set_reference_candidates({}, enabled=True)
            self.panel.reference_hint.setText("经文参考：本页比对失败，识别文字未修改。")

    def _reference_match_finished(self):
        worker, self._reference_worker = self._reference_worker, None
        if worker:
            worker.deleteLater()
        self._start_reference_match()

    def _show_reference_view(self):
        if self.panel and self.panel.library_review_layout:
            if self.workflow_stage == "extract":
                self.panel.result_pages.setCurrentIndex(0)
                self.panel.confirm_page_button.setText("通过审核")
                self.panel.confirm_page_button.setToolTip("确认当前页所有单字边界，确认后自动保存；不涉及 OCR 文字识别。")
                self.panel.confirm_page_button.show()
                self.panel.review_summary.show()
                return
            active = self._reference_list_active and self._reference_list is not None
            self.panel.result_pages.setCurrentIndex(int(active))
            self.panel.confirm_page_button.setVisible(not active)
            self.panel.review_summary.setVisible(not active)
            if active and not self._reference_list_valid:
                self._reference_list.summary.setText("部分识别记录已更新，请重新核对。")
                self._reference_list.setEnabled(False)
            self.panel.reference_page_button.setChecked(not active)
            self.panel.reference_library_button.setChecked(active)

    def _show_page_reference_view(self):
        self._reference_list_active = False
        self._show_reference_view()

    def _open_reference_library(self):
        if self._reference_list_valid:
            self._reference_list_active = True
            self._show_reference_view()
        else:
            self._scan_reference_library()

    def _scan_reference_library(self):
        """用有效的已保存识别记录核对全库，并在需要时使用附近裁片佐证。"""
        if self.busy() or not self.reference_matcher or not self.reference_checkbox.isChecked():
            return
        matcher, files, root = self.reference_matcher, tuple(self.files), self.output_root

        def job(task):
            started = time.perf_counter()
            prepared = {}
            unreadable = 0
            for index, source in enumerate(files):
                if index % 12 == 0:
                    task.report(round(40 * index / max(1, len(files))), f"正在读取识别记录 {index + 1}/{len(files)}")
                try:
                    record = load_record(root, source)
                    if record and record.get("analyzed", True) and record.get("regions"):
                        numbered, bands = self._reference_record_bands(record)
                        prepared[index] = record, numbered, bands
                except (OSError, ValueError, KeyError, TypeError):
                    unreadable += 1
            entries = []
            for processed, (index, (record, numbered, bands)) in enumerate(prepared.items()):
                if processed % 12 == 0:
                    task.report(40 + round(59 * processed / max(1, len(prepared))),
                                f"正在核对经文 {processed + 1}/{len(prepared)}")

                def nearby():
                    return tuple(prepared[i][2] for i in range(index - 3, index + 4)
                                 if i in prepared and i != index and len(prepared[i][2]) == len(bands)
                                 and prepared[i][0]["reading_order"] == record["reading_order"])

                results = matcher.review_bands(bands, nearby=nearby if len(bands) > 1 else ())
                for row, (region, code) in enumerate(numbered):
                    detail = results[row]
                    if region.get("ocr_pending"):
                        detail = {"status": "unknown", "reason": "该字框待重识别，请定位到原图处理。"}
                    elif region.get("manually_reviewed"):
                        detail = {"status": "confirmed"}
                    entries.append({**detail, "key": (record["source"], region["uid"]), "code": code,
                                    "label": region["label"], "pending": bool(region.get("ocr_pending")),
                                    "timestamp": record["fingerprint"],
                                    "thumbnail": region["uid"] in record.get("thumbnail_boxes", {})})
            task.report(100, "全库经文核对完成")
            write_timing("全库经文核对", None, time.perf_counter() - started,
                         detail=f"{len(prepared)} 张，{len(entries)} 个字")
            return {"entries": entries, "pages": len(prepared), "unreadable": unreadable,
                    "total": len(files)}

        self._start("reference_scan", job)

    def _edit_reference_draft(self, entry, value):
        if entry.get("pending") or self.busy():
            return
        label = value.strip()
        if not label or label == "未识别":
            self._reference_drafts.pop(entry["key"], None)
        else:
            self._reference_drafts[entry["key"]] = {"label": label, "status": "已确认",
                                                  "original": entry["label"], "fingerprint": entry["timestamp"]}
        self._reference_list.update_drafts(self._reference_drafts)

    def _discard_reference_drafts(self):
        if self.busy() or not self._reference_drafts:
            return
        from .desktop import ask_message
        if ask_message(self, "丢弃全库核对修改", "是否丢弃全库核对中所有未保存的修改？", "丢弃", "取消"):
            self._reference_drafts.clear()
            self._reference_list.update_drafts(self._reference_drafts, refresh=True)

    def _locate_reference_entry(self, source, uid):
        if self.busy():
            return
        try:
            index = self._project_source_keys.index(source)
        except ValueError:
            return
        if index == self.current_index:
            self._select_reference_region(uid)
        else:
            def load():
                self._reference_locate_uid = uid
                self.load_page(index)
            if self._resolve_page_changes(load):
                load()

    def _select_reference_region(self, uid):
        panel = self.panel
        row = next((i for i, region in enumerate(panel.regions) if region.uid == uid), None)
        if row is None:
            self.status.setText("该字框已变化，请重新核对。")
            return
        panel.reference_filter.setCurrentIndex(0)
        panel._preview_region_selected(row)
        panel.preview.set_selected(row, {row})

    def _save_reference_drafts(self, *, after=None, overwrite_sources=()):
        if self.busy() or not self._reference_drafts:
            return
        if not self._resolve_page_changes(lambda: self._save_reference_drafts(after=after,
                                                                            overwrite_sources=overwrite_sources)):
            return
        drafts = deepcopy(self._reference_drafts)
        root, config = self.output_root, self.library.character_parameters()
        self._after_reference_save = after

        def job(task):
            records = {}
            failures = []
            grouped = {}
            for key, draft in drafts.items():
                grouped.setdefault(key[0], {})[key[1]] = draft
            for source, changes in grouped.items():
                if task.isInterruptionRequested():
                    break
                try:
                    record = load_record(root, Path(source))
                    by_uid = {r["uid"]: r for r in record["regions"]} if record else {}
                    if not record or any(uid not in by_uid or by_uid[uid]["label"] != draft["original"]
                                         or by_uid[uid].get("ocr_pending")
                                         or record["fingerprint"] != draft["fingerprint"]
                                         for uid, draft in changes.items()):
                        raise ValueError("识别记录已变化，请核对该页后再保存。")
                    records[source] = record
                except (OSError, ValueError, KeyError) as exc:
                    failures.append({"source": source, "message": str(exc), "conflict": False})
            valid = {key: change for key, change in drafts.items() if key[0] in records}
            result = save_review_edits(root, records, valid, config, True, task.report,
                                       task.isInterruptionRequested, overwrite_sources)
            result["failed"].extend(failures)
            return result

        self._start("reference_save", job)

    def open_library(self, project):
        from .library_project import ALGORITHMS, algorithm_info, character_templates
        self.library = project
        self._set_reference_enabled(False)
        self._reference_drafts.clear()
        self._reference_locate_uid = None
        self.reference_matcher = None
        self.reference_path = None
        self._restore_reference = project.data.get("reference_text") if self.workflow_stage == "ocr" else None
        binding = project.data["bindings"]["characters"]
        for stage, combo in (("characters", self.project_segment), ("ocr", self.project_ocr)):
            combo.clear()
            for identity, (name, _) in ALGORITHMS[stage].items():
                combo.addItem(name, identity)
            identity = project.data["bindings"][stage]["algorithm"]
            if combo.findData(identity) < 0:
                combo.addItem(algorithm_info(stage, identity)[0], identity)
            combo.setCurrentIndex(combo.findData(identity))
            combo.addItem("使用字库默认", None)
        self.template_controls.hide()
        self.ocr_threshold.hide()
        self.ocr_threshold_label.hide()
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
        self.page_dirty = False
        self._saved_page = None
        self._batch_completion = None
        restore = self._position_restore or {}
        self._review_checked.clear()
        self._review_errors.clear()
        self.source_root, self.output_root = project.initialized, project.characters
        self.source_edit.setText(str(self.source_root))
        self.output_edit.setText(str(self.output_root))
        self.files = project.cleanup_inputs()
        self._project_source_keys = [str(source.resolve()) for source in self.files]
        originals = {path.stem: path for path in project.originals}
        blocked = self.project_files.blockSignals(True)
        self.project_files.clear()
        self.project_file_search.clear()
        blocked_filter = self.project_file_filter.blockSignals(True)
        self.project_file_filter.setCurrentIndex(0)
        self.project_file_filter.blockSignals(blocked_filter)
        for source in self.files:
            self.project_files.add_original(originals.get(source.stem, source), "待提取")
        self.project_files.blockSignals(blocked)
        self.records = {}
        self._scan_records()
        if self.workflow_stage == "ocr":
            self.files = [source for source in self.files
                          if has_saved_characters(self.records.get(str(source.resolve())))]
            self._project_source_keys = [str(source.resolve()) for source in self.files]
            blocked = self.project_files.blockSignals(True)
            self.project_files.clear()
            for source in self.files:
                self.project_files.add_original(originals.get(source.stem, source), "待识别")
            self.project_files.blockSignals(blocked)
        self._refresh_project_file_states()
        self.pages.setCurrentIndex(0)
        if self.files:
            target = position_index(restore.get("index"), len(self.files))
            wanted = restore.get("source", "")
            if wanted:
                target = next((i for i, page in enumerate(self.files) if page.name == wanted),
                              next((i for i, page in enumerate(self.files) if page.stem == Path(wanted).stem), target))
            self.load_page(target)
        else:
            self.placeholder.setText("请先保存单字图片，再进入 OCR 识别。" if self.workflow_stage == "ocr"
                                     else "请先保存初始化图，再进入单字提取。")
            self.placeholder.show()
        self.refresh_navigation()

    def set_position_restore(self, state):
        self._position_restore = state if isinstance(state, dict) else None

    def capture_position(self):
        state = {
            "source": self.files[self.current_index].name if 0 <= self.current_index < len(self.files) else "",
            "index": self.current_index,
            "tab": self.pages.currentIndex(),
            "filter": self.page_filter.currentIndex(),
            "file_search": self.project_file_search.text(),
            "file_filter": self.project_file_filter.currentData(),
            "file_scroll": self.project_files.verticalScrollBar().value(),
        }
        if self.panel:
            preview = self.panel.preview
            state["view"] = view_position(preview)
            selected = self.panel.result_table.currentRow() if self.library else self.panel.region_list.currentRow()
            state["selected"] = selected
            state["selected_uid"] = self.panel.regions[selected].uid if 0 <= selected < len(self.panel.regions) else ""
            state["result_filters"] = {name: getattr(self.panel, name).currentIndex()
                                       for name in ("confidence_filter", "review_filter", "reference_filter")
                                       if hasattr(self.panel, name)}
            table = self.panel.result_table if self.library else self.panel.region_list
            state["scroll"] = table.verticalScrollBar().value()
        return state

    def _restore_position_after_page(self):
        state = self._position_restore
        if not state or not self.panel:
            return
        self._position_restore = None
        tab = position_index(state.get("tab"), self.pages.count())
        if 0 <= tab < self.pages.count():
            self.pages.setCurrentIndex(tab)
        for name, value in state.get("result_filters", {}).items():
            if name in ("confidence_filter", "review_filter", "reference_filter") and hasattr(self.panel, name):
                combo = getattr(self.panel, name)
                combo.setCurrentIndex(position_index(value, combo.count()))
        selected = next((i for i, region in enumerate(self.panel.regions)
                         if region.uid == state.get("selected_uid")),
                        position_index(state.get("selected"), len(self.panel.regions)))
        table = self.panel.result_table if self.library else self.panel.region_list
        if self.panel.regions:
            if self.library:
                table.setCurrentCell(selected, 0)
            else:
                table.setCurrentRow(selected)
        restore_view(self.panel.preview, state.get("view"))
        restore_scroll(table, state.get("scroll", 0))
        self.page_filter.setCurrentIndex(position_index(state.get("filter"), self.page_filter.count()))
        self.project_file_search.setText(state.get("file_search", ""))
        self.project_file_filter.setCurrentIndex(max(0, self.project_file_filter.findData(state.get("file_filter", "all"))))
        restore_scroll(self.project_files, state.get("file_scroll", 0))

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
            self.pending_preview.setPixmap(white_background_pixmap(QPixmap(str(path)), QSize(180, 120)))
        elif icon.isNull():
            self.pending_preview.setText("点击定位查看原图字框")
        else:
            self.pending_preview.setPixmap(white_background_pixmap(icon.pixmap(120, 120), QSize(180, 120)))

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
        if self.library:
            if self.busy() and self.page_dirty:
                return False
            resume = (lambda: self._resume_after_review(continuation)) if continuation else None
            if not self._resolve_page_changes(resume):
                return False
            if not self._reference_drafts:
                return True
            box = QMessageBox(self)
            box.setWindowTitle("全库核对尚未保存")
            box.setText(f"还有 {len(self._reference_drafts)} 条修改，是否保存后继续？")
            save = box.addButton("保存", QMessageBox.ButtonRole.AcceptRole)
            discard = box.addButton("丢弃", QMessageBox.ButtonRole.DestructiveRole)
            cancel = box.addButton("取消", QMessageBox.ButtonRole.RejectRole)
            box.setDefaultButton(cancel)
            box.setEscapeButton(cancel)
            box.exec()
            if box.clickedButton() == discard:
                self._reference_drafts.clear()
                if self._reference_list:
                    self._reference_list.update_drafts(self._reference_drafts, refresh=True)
                return True
            if box.clickedButton() == save:
                self._save_reference_drafts(after=continuation)
            return False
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

    def _resume_after_review(self, continuation):
        if self.resolve_review_edits(continuation):
            continuation()

    def _format_changed(self):
        enabled = self.format_combo.currentData() in LAYERED_FORMATS
        self.white.setEnabled(enabled)
        if not enabled:
            self.white.setChecked(False)
        if self.panel:
            self.panel.output_format = self.format_combo.currentData()
            if not self.library:
                self.panel.select_region(self.panel.region_list.currentRow())

    def _preview_margin_changed(self):
        if self.panel:
            self.panel.preview_margin = self.margin.value()
            if not self.library:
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

    def _start(self, kind, job, *, diagnostic=None):
        if self.busy():
            return
        self._kind = kind
        if diagnostic:
            diagnostic.mark("界面启动任务")
        if self.library:
            self.library_progress.setValue(0)
            if kind == "load":
                from .desktop import ImageView
                if self.panel:
                    ImageView.set_loading(self.panel.preview, True)
                else:
                    self.placeholder.hide()
                    self.loading_preview.show()
                    self.loading_preview.set_loading(True)
        self.item_progress.setValue(0)
        if kind == "review_save":
            self.total_progress.setValue(0)
        self.task = CharacterTask(job, self, diagnostic=diagnostic)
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
        if self.library and self._kind != "batch":
            self.library_progress.setValue(value)

    def _overall(self, current, total, message):
        self.total_progress.setValue(round(current * 100 / max(1, total)))
        if self.library:
            self.library_progress.setValue(self.total_progress.value())
            self.status.setText(f"{current} / {total} · {message}")
            return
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
                elif not project and record.get("thumbnail_version") != CHARACTER_CROP_VERSION:
                    task.report(35, "更新单字居中预览，保留已有字框和校对")
                    write_thumbnails(image, record, root, task.isInterruptionRequested)
                    save_record(root, record)
                return {"image": image, "record": record, "index": index}
            except BaseException:
                image.close()
                raise
        self._start("load", safe_job)

    def _clear_panel(self):
        self._invalidate_reference_match()
        if self.panel:
            if self._reference_list is not None and self.panel.isAncestorOf(self._reference_list):
                self.panel.result_pages.removeWidget(self._reference_list)
                self._reference_list.setParent(self)
                self._reference_list.hide()
            for control in (self.nav_widget, self.file_label):
                if self.panel.isAncestorOf(control):
                    self.context_layout.insertWidget(1, control)
            if self.panel.isAncestorOf(self.export_button):
                self.library_actions_layout.addWidget(self.export_button)
            self.panel.preview.release_source_image()
            self.host_layout.removeWidget(self.panel)
            self.panel.deleteLater()
            self.panel = None
        self.placeholder.setVisible(False)

    def _show_page(self, image, record, index, *, draft=False, diagnostic=None):
        if diagnostic:
            diagnostic.mark("开始清理上一版校对界面")
        self._clear_panel()
        self.current_index = index
        if self.library:
            record = {**record, "regions": ordered_character_records(record)}
        self.record = record
        self._set_page_algorithm_selection(record)
        if self.library:
            blocked = self.order.blockSignals(True)
            self.order.setCurrentIndex(max(0, self.order.findData(record["reading_order"])))
            self.order.blockSignals(blocked)
        if not draft:
            self.records[record["source"]] = record
            self._saved_page = deepcopy(record) if self.library else None
        self.page_dirty = draft
        source = Path(record["source"])
        if diagnostic:
            diagnostic.mark("开始创建校对面板", 字框数=len(record["regions"]), 图片尺寸=image.size)
        thumbnail_paths = {r["uid"]: thumbnail_path(self.output_root, source, r["uid"])
            for r in record["regions"] if record.get("thumbnail_boxes", {}).get(r["uid"])
            == [r["x"], r["y"], r["width"], r["height"]]
            and record.get("thumbnail_version") == CHARACTER_CROP_VERSION}
        if self.library and self.workflow_stage == "ocr":
            thumbnail_paths = {uid: self.output_root / source.stem / entry["name"]
                for uid, entry in record.get("exports", {}).items() if entry.get("name")}
        self.panel = self.panel_factory(image, regions_from_record(record),
            self.output_root / source.stem, source.stem, self.format_combo.currentData(),
            self.white.isChecked(), tuple(record["dpi"]), record["reading_order"], self.host,
            workspace_mode=True, library_mode=self.library is not None,
            thumbnail_paths=thumbnail_paths)
        if diagnostic:
            diagnostic.mark("校对面板已创建，开始刷新布局")
        self.panel.preview.setMinimumSize(220, 180)
        if self.library:
            if diagnostic:
                diagnostic.mark("开始填充识别结果表", 字框数=len(record["regions"]))
            self.panel.extraction_filename = lambda region, sequence: character_filename(
                self.record, region, sequence, self.panel.output_format)
            self.panel.review_characters = frozenset(record.get("recognition_binding", {}).get("params", {})
                                                     .get("review_characters", ""))
            extraction = self.workflow_stage == "extract"
            self.nav_widget.layout().setSpacing(6 if extraction else 12)
            for button in (self.previous_button, self.next_button):
                button.setMinimumWidth(60 if extraction else 75)
            self.page_label.setMinimumWidth(48 if extraction else 68)
            self.panel.arrange_library_review(self.file_label, self.nav_widget, self._page_threshold(),
                stage=self.workflow_stage, order_manual=record.get("order_manual", False),
                save_button=self.export_button if extraction else None)
            if extraction:
                # 通过审核沿用面板的分字审核逻辑，并在确认后自动保存当前页。
                self.panel.confirm_page_button.clicked.connect(self._approve_extraction_page)
            if diagnostic:
                diagnostic.mark("识别结果表已填充", 字框数=self.panel.result_table.rowCount())
            self.panel.reread_button.clicked.connect(self.reread_modified)
            self.panel.reference_page_button.clicked.connect(self._show_page_reference_view)
            self.panel.reference_library_button.clicked.connect(self._open_reference_library)
            if self._reference_list is None:
                self._reference_list = ReferenceReviewList(self)
                self._reference_list.locate.connect(self._locate_reference_entry)
                self._reference_list.edited.connect(self._edit_reference_draft)
                self._reference_list.save_requested.connect(self._save_reference_drafts)
                self._reference_list.discard_requested.connect(self._discard_reference_drafts)
            self.panel.result_pages.addWidget(self._reference_list)
            self._show_reference_view()
            self._sync_project_selection()
            self._refresh_project_file_states()
        else:
            self.panel.region_list.currentRowChanged.connect(lambda _row: self._update_export_preview())
            self._preview_margin_changed()
            self._update_export_preview()
        self.host_layout.addWidget(self.panel, 1)
        self.panel.review_changed.connect(self._panel_changed)
        if self.library and self.reference_checkbox.isChecked():
            self._refresh_reference_candidates()
        if self.library and self._reference_locate_uid:
            uid, self._reference_locate_uid = self._reference_locate_uid, None
            self._select_reference_region(uid)
        if self._pending_uid:
            row = next((i for i, r in enumerate(self.panel.regions) if r.uid == self._pending_uid), -1)
            if row >= 0:
                self.panel._preview_region_selected(row)
            self._pending_uid = None
        dpi = "缺失DPI：请在参数设置中指定" if record.get("dpi_missing") else f"{record['dpi'][0]:.2f} × {record['dpi'][1]:.2f} DPI"
        self.file_label.setText((self.project_files.item(index).toolTip() + (" · 未保存" if draft else ""))
                                if self.library else f"{source.name} · {image.width} × {image.height} 像素 · {dpi}")
        self.file_label.setToolTip(self.file_label.text())
        model = record.get("ocr_model") or record.get("algorithm_binding", {}).get("ocr_model")
        if record["regions"] and model and not self.library:
            self.file_label.setText(f"{self.file_label.text()} · {model}")
        if sum(p.stem.casefold() == source.stem.casefold() for p in self.files) > 1:
            self.file_label.setText(self.file_label.text() + " · 目录内有同名不同格式图片，按独立文件翻页")
        action = self.analyze_button.text()
        self.status.setText("已载入保存的提取结果。" if record.get("analyzed", True)
                            else f"图片已载入。点击“{action}”开始。")
        if self.library and not record.get("analyzed", True) and self.library.review_has_history(source):
            self.status.setText("初始化图已更新。请在单字提取中重新提取并保存。")
        elif self.library and (updates := self.library.extraction_updates(record)):
            action = "提取当前页" if self.workflow_stage == "extract" else "识别当前页"
            self.status.setText(f"字库算法版本或参数已变更。可点击“{action}”更新当前页结果。")
        if not self.library and needs_resegmentation(record, image.size):
            self.status.setText("旧版分字记录需要更新。点击“分字与识别”重新生成单字框。")
        self._restore_position_after_page()

    def _commit_text(self):
        if self.panel:
            if self.library:
                editor = QApplication.focusWidget()
                if editor and self.panel.result_table.isAncestorOf(editor) and isinstance(editor, QLineEdit):
                    editor.editingFinished.emit()
                return
            row = self.panel.region_list.currentRow()
            if 0 <= row < len(self.panel.regions):
                if self.panel.region_name.text().strip() != self.panel.regions[row].label:
                    self.panel.update_region_detail()

    def _panel_changed(self):
        if self.record is None or self.panel is None:
            return
        fields = ("uid", "label", "ocr_pending", "x", "y", "width", "height")
        previous = [tuple(region.get(key) for key in fields) for region in self.record["regions"]]
        self.record["regions"] = [asdict(r) for r in self.panel.regions]
        if self.library:
            self.record["order_manual"] = self.panel.order_manual
            if any(region.ocr_pending for region in self.panel.regions):
                self.record["ocr_completed"] = False
        current = [tuple(region.get(key) for key in fields) for region in self.record["regions"]]
        self.record["pending_export"] = bool(self.record.get("exports"))
        if self.library:
            if self.reference_checkbox.isChecked() and previous != current:
                self._refresh_reference_candidates()
            self._update_page_dirty()
            return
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

    def _page_threshold(self):
        saved = self.record.get("recognition_binding", {}).get("params", {})
        return saved.get("ocr_threshold", self.library.character_parameters()["ocr_threshold"])

    def _update_page_dirty(self):
        self.page_dirty = (self.record.get("analyzed", True) != self._saved_page.get("analyzed", True)
                           or self.panel.regions != regions_from_record(self._saved_page)
                           or any(self.record.get(field) != self._saved_page.get(field)
                                  for field in ("algorithm_binding", "recognition_binding"))
                           or bool(self.record.get("order_manual")) != bool(self._saved_page.get("order_manual")))
        name = self.project_files.item(self.current_index).toolTip()
        self.file_label.setText(name + (" · 未保存" if self.page_dirty else ""))
        self.file_label.setToolTip(self.file_label.text())
        pending = sum(region.ocr_pending for region in self.panel.regions)
        if pending:
            self.status.setText(f"{pending} 个字框待识别。" +
                ("保存字形后，可在首页进入 OCR识别。" if self.workflow_stage == "extract"
                 else "点击“识别当前页”只识别待更新项。"))
        else:
            self.status.setText("当前页有未保存的修改。" if self.page_dirty else "当前页已恢复到载入状态。")
        self._refresh_project_file_states()
        self.refresh_navigation()

    def _stop_page_spinner(self):
        from .desktop import ImageView
        self.loading_preview.set_loading(False)
        self.loading_preview.hide()
        if self.panel:
            ImageView.set_loading(self.panel.preview, False)
        else:
            self.placeholder.show()

    def _resolve_page_changes(self, continuation):
        self._commit_text()
        if not self.page_dirty:
            return True
        box = QMessageBox(self)
        box.setWindowTitle("当前页尚未保存")
        box.setText("是否保存当前页的字形和顺序调整？" if self.workflow_stage == "extract"
                    else "是否保存当前页的文字识别结果和人工审核进度？")
        save = box.addButton("保存", QMessageBox.ButtonRole.AcceptRole)
        discard = box.addButton("丢弃", QMessageBox.ButtonRole.DestructiveRole)
        cancel = box.addButton("取消", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(cancel)
        box.setEscapeButton(cancel)
        box.exec()
        if box.clickedButton() == discard:
            self.record = deepcopy(self._saved_page)
            self.panel.regions = regions_from_record(self.record)
            self.panel.preview.confidence_threshold = None if self.workflow_stage == "extract" else self._page_threshold()
            self.panel.order_manual = self.record.get("order_manual", False)
            self.panel._review_undo.clear()
            self.panel.refresh_table()
            if self.reference_checkbox.isChecked():
                self._refresh_reference_candidates()
            self._update_page_dirty()
            return True
        if box.clickedButton() == save:
            self.save_library_page(after=continuation)
        return False

    def reread_modified(self, _checked=False, *, after=None):
        if self.busy() or not self.panel:
            return
        if self.library and self.workflow_stage == "ocr":
            self._recognize_saved_current()
            return
        targets = [region for region in regions_from_record(self.record) if region.ocr_pending]
        if not targets:
            return
        from .library_project import running_binding
        image = self.panel.image
        source = self.record["source"]
        binding = self.record.get("recognition_binding") or self.library.data["bindings"]["ocr"]
        model_id = binding["params"].get("ocr_model_id", DEFAULT_MODEL)
        threshold = self._page_threshold()
        whole_page = len(targets) == len(self.panel.regions)

        def job(task):
            started = time.perf_counter()
            executed = running_binding("ocr", binding)
            task.report(0, f"正在重识别 {len(targets)} 个字框")
            recognize_for_review(image, targets, threshold, task.report, model_id)
            flag_outside_character_table(targets, executed["params"].get("review_characters", ""))
            elapsed = round(time.perf_counter() - started, 3)
            write_timing("局部文字识别", source, elapsed, algorithm=model_info(model_id).name,
                         版本=executed, 字数=len(targets))
            task.report(100, "已完成局部重识别")
            return {"recognized_regions": targets, "after": after, "recognition_binding": executed,
                    "elapsed": elapsed, "whole_page": whole_page}

        self._start("reread", job, diagnostic=DiagnosticRun("单字提取", "局部文字识别",
                    图片=self.record["source"], 模型=model_id, 字框数=len(targets)))

    def _approve_extraction_page(self):
        """确认当前页分字结果并立即保存审核状态。"""
        if self.workflow_stage != "extract" or self.busy() or not self.panel:
            return
        # 面板按钮已先完成分字审核；这里负责把审核状态和字形记录一起落盘。
        if self.page_dirty:
            self.save_library_page(after=self._next_after_extraction_approval)

    def _next_after_extraction_approval(self):
        """当前页通过审核并保存后，自动进入下一张可审核图片。"""
        if self.workflow_stage != "extract" or self.busy():
            return
        current = self.current_index
        eligible = self._eligible()
        next_pages = [index for index in eligible if index > current]
        if next_pages:
            self.load_page(next_pages[0])
        else:
            self.status.setText("当前页已通过审核，已经是最后一页。")

    def save_library_page(self, *, after=None, overwrite=False, confirmed=False):
        if self.busy() or not self.panel:
            return
        self._commit_text()
        if not self.page_dirty:
            return
        if self.workflow_stage == "ocr" and not confirmed and not self._confirm_unreviewed_save():
            return
        self._after_page_save = after
        image, record, root = self.panel.image, deepcopy(self.record), self.output_root
        extraction = self.workflow_stage == "extract"
        config = self.library.character_parameters() if extraction else record.get("export_settings", self.library.character_parameters())
        if not extraction:
            record.setdefault("glyph_naming", "saved")
        previous = {region.uid: region for region in regions_from_record(self._saved_page)}
        changed = {region.uid for region in self.panel.regions if region.uid not in previous or
                   (region.boundary_mode, region.polygon) !=
                   (previous[region.uid].boundary_mode, previous[region.uid].polygon)}

        def job(task):
            record.update(include_pending=True, pending_export=False, analyzed=True)
            if not extraction:
                saved_character_paths(root, record)
            paths = sync_exports(image if extraction else None, record, root, config, True, task.report,
                                 task.isInterruptionRequested, overwrite)
            if extraction:
                try:
                    write_thumbnails(image, record, root, reuse=True, changed_uids=changed)
                except OSError:
                    # 缩略图可重建，已提交的单字图片仍须写入校对记录。
                    record.pop("thumbnail_version", None)
                    record.pop("thumbnail_boxes", None)
            save_record(root, record)
            return {"record": record, "count": len(paths)}

        self._start("save_page", job)

    def _confirm_unreviewed_save(self):
        """保存未完成的人工审核进度前，允许用户继续审核或保留进度。"""
        pending = sum(not self.panel._is_reviewed(region) for region in self.panel.regions)
        if not pending:
            return True
        low = sum(not self.panel._is_reviewed(region) and self.panel._confidence(region)[0].startswith("低置信")
                  for region in self.panel.regions)
        box = QMessageBox(self)
        box.setWindowTitle("当前页尚未全部审核")
        box.setText(f"当前页有 {pending} 个文字尚未人工审核。" +
                    (f"其中有 {low} 个低置信结果。" if low else "") +
                    "仍然保存会保留当前审核进度，待审核文字可在以后继续审核。")
        review = box.addButton("继续审核", QMessageBox.ButtonRole.ActionRole)
        save = box.addButton("仍然保存", QMessageBox.ButtonRole.AcceptRole)
        cancel = box.addButton("取消", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(review)
        box.setEscapeButton(cancel)
        box.exec()
        if box.clickedButton() == review:
            self.panel.confidence_filter.setCurrentIndex(0)
            self.panel.reference_filter.setCurrentIndex(0)
            self.panel.review_filter.setCurrentIndex(self.panel.review_filter.findData("pending"))
        return box.clickedButton() == save

    def analyze_current(self):
        if self.busy() or not self.panel:
            return
        if self.library:
            if self.workflow_stage == "extract":
                self.segment_current()
            else:
                self.recognize_current()
            return
        if not self.library and not self.resolve_review_edits(self.analyze_current):
            return
        self._commit_text()
        source = Path(self.record["source"])
        if self.record["regions"] or self.page_dirty or self.library and self.library.review_has_history(source):
            from .desktop import ask_message
            if not ask_message(self, "重新分字与识别", "重新分析会替换当前字框和校对结果，是否继续？", "重新分析", "取消"):
                return
        root, order, index = self.output_root, self.order.currentData(), self.current_index
        project = self.library
        options = {}
        if project:
            segment, recognition = self._project_bindings()
            order = segment["params"].get("reading_order", order)
            options = {"binding": segment, "recognition": recognition}
        previous_exports = deepcopy(self.record.get("exports", {}))
        model_id = self.ocr_model.currentData()
        if project:
            model_id = recognition["params"]["ocr_model_id"]
            if not self.record["regions"]:
                old_record = project.old_review_record(source)
                if old_record:
                    previous_exports = old_record.get("exports", {})
        def job(task):
            started = time.perf_counter()
            analyze = project.analyze if project else analyze_page
            model_options = options if project or model_id == DEFAULT_MODEL else {"ocr_model_id": model_id}
            image = None
            try:
                image, record = analyze(source, order, task.report, task.isInterruptionRequested, **model_options)
                record["exports"] = previous_exports
                record["pending_export"] = bool(previous_exports)
                if not project:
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
        self._start("analyze", job, diagnostic=DiagnosticRun("单字提取", "分字与识别", 图片=source,
                    算法=options.get("binding", {}).get("display_name", "默认分字算法")))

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
            record.update(include_pending=include, pending_export=False)
            paths = sync_exports(image, record, root, settings, include, task.report,
                                 task.isInterruptionRequested, overwrite)
            # 图片文件已提交，即使此时收到取消也要补全提交记录。
            write_thumbnails(image, record, root)
            save_record(root, record)
            return {"record": record, "count": len(paths)}
        self._start("export", job)

    def batch_export(self):
        if self.busy() or not self.files:
            return
        if not self.library and not self.resolve_review_edits(self.batch_export):
            return
        self._commit_text()
        from .desktop import ask_message, batch_existing_choice
        files, root, config = list(self.files), self.output_root, self.settings()
        if self.library:
            if self._reference_drafts:
                self.status.setText("请先保存全库核对修改，再开始批量提取。")
                return
            complete = ocr_is_complete if self.workflow_stage == "ocr" else has_saved_characters
            existing = sum(complete(self.records.get(key))
                           for key in self._project_source_keys)
            replace = batch_existing_choice(self, len(files), existing,
                "将更新已有文字识别结果和审核状态。" if self.workflow_stage == "ocr"
                else "将重新生成字框和单字图片，并清除这些页面的旧识别结果。")
            if replace is None:
                return
            self._start_library_batch(replace)
            return
        elif not ask_message(self, "批量提取并导出",
            f"将处理当前目录中的 {len(files)} 张图片（不含子目录）。\n"
            "已有校对记录会复用，未识别字先以“未识别”命名。\n"
            "已存在且不属于本项目的文件会报告冲突。", "开始批量处理", "取消"):
            return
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
                    stale = record is not None and needs_resegmentation(record, record.get("size", (0, 0)))
                    if stale:
                        task.report(5, f"{source.name}：更新旧版单字边界，保留校对结果")
                        image = read_text_image(source)
                        record = refresh_record_geometry(image, record)
                    elif record is None or not record.get("regions") and record.get("analyzed") is False:
                        previous_exports = record.get("exports", {}) if record else {}
                        model_options = {"ocr_model_id": model_id} if model_id != DEFAULT_MODEL else {}
                        image, record = analyze_page(source, config["reading_order"], task.report,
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
                    record.update(include_pending=True, pending_export=False)
                    sync_exports(image, record, root, config, True, task.report,
                                 task.isInterruptionRequested)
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

    def _start_library_batch(self, replace):
        if not self._resolve_page_changes(lambda: self._start_library_batch(replace)):
            return
        project = self.library
        files, root = list(self.files), self.output_root
        config = project.character_parameters()
        defaults = project.data["bindings"]
        extraction = self.workflow_stage == "extract"

        def job(task):
            started = time.perf_counter()
            completed, skipped, failures = 0, 0, []
            page_counts = {}
            for index, source in enumerate(files, 1):
                if task.isInterruptionRequested():
                    break
                image = None
                item_start = time.perf_counter()
                state = "完成"
                segment, recognition = defaults["characters"], defaults["ocr"]
                try:
                    task.report(0, f"{index} / {len(files)} · 正在处理 {source.name}")
                    old = load_record(root, source)
                    complete = has_saved_characters(old) if extraction else ocr_is_complete(old)
                    if not replace and complete:
                        skipped += 1
                        state = "已跳过"
                    else:
                        previous = old or project.old_review_record(source)
                        segment = {"scope": "library", **project.page_binding("characters", previous)}
                        recognition = {"scope": "library", **project.page_binding("ocr", previous)}
                        order = config["reading_order"]
                        segment = {**segment, "params": {**segment["params"], "reading_order": order}}
                        def report(value, message):
                            task.report(value, f"{index} / {len(files)} · {source.name} · {message}")
                        task_checkpoint("开始处理批量页面", 图片=source, 张号=index, 总张数=len(files))
                        if extraction:
                            image, record = project.extract_page(source, order, report,
                                                                 task.isInterruptionRequested, segment)
                            record["exports"] = previous.get("exports", {}) if previous else {}
                            save_config = config
                        else:
                            if not has_saved_characters(old):
                                raise ValueError("该页单字记录已改变，请重新提取并保存后再识别。")
                            record = recognize_saved_page(root, old, recognition, report,
                                task.isInterruptionRequested,
                                pending_only=not replace)
                            save_config = record.get("export_settings", config)
                        record.update(include_pending=True, pending_export=False, analyzed=True)
                        sync_exports(image, record, root, save_config, True, report, task.isInterruptionRequested)
                        if extraction:
                            try:
                                write_thumbnails(image, record, root)
                            except OSError:
                                record.pop("thumbnail_version", None)
                                record.pop("thumbnail_boxes", None)
                        save_record(root, record)
                        if extraction:
                            page_counts[source.stem] = len(record["regions"])
                        completed += 1
                except CharacterCancelled:
                    state = "已取消"
                    break
                except Exception as exc:
                    state = "失败"
                    failures.append(f"{source.name}：{exc}")
                    task_checkpoint("批量页面处理失败", 图片=source, 异常堆栈=traceback.format_exc())
                finally:
                    if image is not None:
                        image.close()
                    elapsed = time.perf_counter() - item_start
                    write_timing("单字提取" if extraction else "OCR识别", source, elapsed,
                                 algorithm=(segment if extraction else recognition)["display_name"], status=state,
                                 分字算法=segment, 识别算法=recognition)
                task.overall.emit(index, len(files), f"{source.name} · {state} · {elapsed:.2f} 秒")
            return {"library_batch": True, "completed": completed, "skipped": skipped, "failed": failures,
                    "page_counts": page_counts, "cancelled": task.isInterruptionRequested(),
                    "elapsed": time.perf_counter() - started}

        self._start("batch", job, diagnostic=DiagnosticRun("单字提取" if extraction else "OCR识别",
                    "批量提取" if extraction else "批量识别", 目录=root,
                    算法=defaults["characters" if extraction else "ocr"]["display_name"]))

    def _completed(self, result):
        if self._closing:
            if "image" in result:
                result["image"].close()
            return
        diagnostic = self.task.diagnostic
        if diagnostic:
            diagnostic.mark("界面收到后台结果", 已取消=bool(result.get("cancelled")))
        self.task.wait()
        if diagnostic:
            diagnostic.mark("后台线程已结束")
        kind = self._kind
        self.task = None
        if kind == "reference_load":
            if result.get("cancelled"):
                self._set_reference_enabled(False)
                self.status.setText("已取消载入参考经文。")
            else:
                self.reference_matcher = result["matcher"]
                self.reference_path = result["path"]
                if result.get("persist") and self.library:
                    try:
                        self.library.set_reference_text(self.reference_path)
                    except OSError as exc:
                        self._message("无法保存经文配置", str(exc))
                self._refresh_reference_candidates()
                self.status.setText("参考经文已载入。鼠标悬停候选可看上下文，双击候选可填入识别文字框。")
            self.refresh_navigation()
            return
        if self.library:
            self._complete_library_task(kind, result, diagnostic=diagnostic)
            return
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
            message += f"：成功 {len(result['records'])}/{result['total']}，跳过 {result.get('skipped', 0)}，失败 {len(failures)}，总耗时 {result['elapsed']:.2f} 秒。"
            self.status.setText(message + "请先补充未识别字，再逐页审核。")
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
            self._show_page(result["image"], result["record"], result["index"], diagnostic=diagnostic)
            if diagnostic:
                diagnostic.mark("字框界面刷新完成")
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

    def _complete_library_task(self, kind, result, *, diagnostic=None):
        if kind == "load":
            self._stop_page_spinner()
        after = None
        if result.get("cancelled") and kind != "batch":
            self._save_after_analyze = False
            self._after_page_save = None
            if kind == "reference_scan":
                self._show_reference_view()
                self.status.setText("已取消全库经文核对。")
                if self._batch_completion and self.current_index >= 0:
                    self._batch_completion += " 全库经文核对已取消。"
                    after = lambda: self.load_page(self.current_index)
            else:
                self.status.setText("任务已取消。")
        elif kind in ("load", "analyze", "segment", "recognize"):
            self._show_page(result["image"], result["record"], result["index"],
                            draft=kind != "load", diagnostic=diagnostic)
            if diagnostic:
                diagnostic.mark("字框界面刷新完成")
            if kind in ("analyze", "segment", "recognize"):
                elapsed = result["record"].get("analysis_seconds", 0)
                operation = {"analyze": "分字与识别", "segment": "分字", "recognize": "文字识别"}[kind]
                self.status.setText(f"当前页{operation}完成，耗时 {elapsed:.2f} 秒。请核对后保存。")
                if self._save_after_analyze and kind in ("analyze", "segment"):
                    self._save_after_analyze = False
                    self.save_library_page()
            elif self._batch_completion:
                self.status.setText(self._batch_completion)
                self._batch_completion = None
            elif self._restore_reference:
                path = Path(self._restore_reference)
                self._restore_reference = None
                self._set_reference_enabled(True)
                after = lambda: self._load_reference(path)
        elif kind == "reread":
            executed = result["recognition_binding"]
            if result["whole_page"]:
                self.record["recognition_binding"] = executed
                self.record["ocr_pipeline"] = executed["ocr_pipeline"]
                self.record["ocr_model"] = executed["ocr_model"]
                self.record["ocr_model_id"] = executed["params"]["ocr_model_id"]
                self.record.setdefault("stage_seconds", {})["ocr"] = result["elapsed"]
            else:
                self.record["last_partial_ocr"] = {"binding": executed, "seconds": result["elapsed"],
                                                   "uids": [region.uid for region in result["recognized_regions"]]}
            updates = {region.uid: region for region in result["recognized_regions"]}
            self.panel._remember_review()
            self.panel.regions = [updates.get(region.uid, region) for region in self.panel.regions]
            self.panel.refresh_table()
            self._panel_changed()
            self.status.setText(f"已重识别 {len(updates)} 个修改的字框。")
            after = result["after"]
        elif kind == "save_page":
            was_reference_list_open = self._reference_list_active
            self._reference_list_valid = False
            self.record = result["record"]
            if self.workflow_stage == "extract":
                stem = Path(self.record["source"]).stem
                self.library_page_counts.emit(self.library, {stem: len(self.record["regions"])})
            self.records[self.record["source"]] = self.record
            self._saved_page = deepcopy(self.record)
            self.panel.regions = regions_from_record(self.record)
            self.panel._review_undo.clear()
            self.panel.refresh_table()
            if self.reference_checkbox.isChecked():
                self._refresh_reference_candidates()
            self._update_page_dirty()
            self.status.setText(f"当前页字形已保存，共 {result['count']} 个单字。" if self.workflow_stage == "extract"
                                else f"当前页识别结果和人工审核进度已保存，共 {result['count']} 字。")
            after, self._after_page_save = self._after_page_save, None
            self._show_reference_view()
            if was_reference_list_open and after is None:
                after = self._scan_reference_library
        elif kind == "reference_scan":
            self._reference_list_valid = True
            self._reference_list_active = True
            suffix = f" · {result['unreadable']} 张读取失败" if result['unreadable'] else ""
            summary = f"已核对 {result['pages']}/{result['total']} 张 · {len(result['entries'])} 个字{suffix}"
            self._reference_list.set_results(result["entries"], self._reference_drafts, self.output_root,
                                             result["pages"], summary)
            self._reference_list.setEnabled(True)
            self._show_reference_view()
            self.status.setText(self._batch_completion or summary)
            if self._batch_completion:
                if self.current_index >= 0:
                    after = lambda: self.load_page(self.current_index)
                else:
                    self._batch_completion = None
        elif kind == "reference_save":
            self.records.update(result["records"])
            saved_keys = set(result["saved"])
            for key in saved_keys:
                self._reference_drafts.pop(key, None)
            if self.record and self.record["source"] in result["records"]:
                self.record = {**result["records"][self.record["source"]]}
                self.record["regions"] = ordered_character_records(self.record)
                self._saved_page = deepcopy(self.record)
                self.panel.regions = regions_from_record(self.record)
                self.panel._review_undo.clear()
                self.panel.refresh_table()
                self._refresh_reference_candidates()
            regions_saved = {(source, region["uid"]): region for source, record in result["records"].items()
                             for region in record["regions"]}
            for entry in self._reference_list.entries:
                if entry["key"] in saved_keys:
                    region = regions_saved[entry["key"]]
                    entry.update(status="confirmed", label=region["label"], character="", excerpt="", reason="")
            self._reference_list.set_results(self._reference_list.entries, self._reference_drafts, self.output_root,
                                             0, self._reference_list.summary.text())
            continuation, self._after_reference_save = self._after_reference_save, None
            self.status.setText(f"已保存 {len(result['saved'])} 条，剩余 {len(self._reference_drafts)} 条待保存。")
            if result["failed"]:
                self._message("部分核对修改未保存", "\n".join(
                    f"{Path(f['source']).name}：{f['message']}" for f in result["failed"][:12]))
                conflicts = tuple(f["source"] for f in result["failed"] if f["conflict"])
                if conflicts:
                    from .desktop import ask_message
                    if ask_message(self, "目标文件已存在", "是否覆盖涉及冲突的目标文件？", "覆盖", "取消"):
                        after = lambda: self._save_reference_drafts(after=continuation, overwrite_sources=conflicts)
            elif not self._reference_drafts and not result["cancelled"]:
                after = continuation
        elif kind == "batch":
            if result.get("page_counts"):
                self.library_page_counts.emit(self.library, result["page_counts"])
            self._reference_list_valid = False
            self.records.clear()
            self._scan_records()
            self._refresh_project_file_states()
            message = "批量已取消" if result["cancelled"] else ("批量提取完成" if self.workflow_stage == "extract" else "批量识别完成")
            self._batch_completion = (f"{message}，成功 {result['completed']} 张，跳过 {result['skipped']} 张，"
                                      f"失败 {len(result['failed'])} 张，总耗时 {result['elapsed']:.2f} 秒。")
            self.status.setText(self._batch_completion)
            if result["failed"]:
                self._message("部分图片未完成", "\n".join(result["failed"][:20]))
            if not result["cancelled"] and self.reference_matcher and self.reference_checkbox.isChecked():
                after = self._scan_reference_library
            elif self.current_index >= 0:
                after = lambda: self.load_page(self.current_index)
        self.refresh_navigation()
        if after:
            after()

    def _failed(self, message):
        if self.task.diagnostic:
            self.task.diagnostic.mark("界面收到后台错误", 错误=message)
        self.task.wait()
        kind = self._kind
        target = self._next_index
        automatic = self._export_automatic
        self.task = None
        self._next_index = None
        self._save_after_analyze = False
        if kind == "review_save":
            self._after_review_save = None
        if kind == "reference_load":
            self.reference_matcher = None
            self.reference_path = None
            self._set_reference_enabled(False)
            self.status.setText("参考经文读取失败；现有识别结果未修改。")
            self.refresh_navigation()
            self._message("无法读取参考经文", message)
            return
        if kind == "reference_scan":
            batch_completion, self._batch_completion = self._batch_completion, None
            self._show_reference_view()
            self.status.setText(batch_completion or "全库经文核对失败。")
            self.refresh_navigation()
            self._message("全库经文核对失败", message)
            if batch_completion and self.current_index >= 0:
                self._batch_completion = batch_completion
                self.load_page(self.current_index)
            return
        if self.library:
            if kind == "load":
                self._stop_page_spinner()
                self._batch_completion = None
            after, self._after_page_save = self._after_page_save, None
            self.status.setText("任务失败：" + message)
            self.refresh_navigation()
            if kind == "save_page" and "目标文件已存在或被外部修改" in message:
                from .desktop import ask_message
                if ask_message(self, "单字文件已存在", message, "覆盖", "取消"):
                    self.save_library_page(after=after, overwrite=True, confirmed=True)
                return
            self._message("单字任务未完成", message)
            return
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
        if self.library and self.workflow_stage == "extract":
            return [row for row in range(self.project_files.count()) if not self.project_files.item(row).isHidden()]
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
        if self.library:
            if self._resolve_page_changes(lambda: self.load_page(index)):
                self.load_page(index)
            else:
                self.refresh_navigation()
            return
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
        self.reference_checkbox.setEnabled(not busy and self.library is not None and self.workflow_stage == "ocr")
        eligible = self._eligible()
        self.previous_button.setEnabled(not busy and any(i < self.current_index for i in eligible))
        self.next_button.setEnabled(not busy and any(i > self.current_index for i in eligible))
        self.analyze_button.setEnabled(not busy and self.panel is not None
                                       and (not self.library or self.pages.currentIndex() == 0))
        if self.library and self.workflow_stage == "ocr":
            self.analyze_button.setEnabled(not busy and has_saved_characters(self.record))
        self.export_button.setEnabled(not busy and self.panel is not None
                                      and bool(self.panel.regions or self.record.get("exports")))
        if self.pages.currentIndex() == 2:
            self.export_button.setEnabled(not busy and bool(self._review_drafts))
        self.batch_button.setEnabled(not busy and bool(total and self.output_root))
        library_mode = self.library is not None
        progress_visible = busy and (not library_mode or self._kind != "load")
        can_cancel = progress_visible and self._kind != "load"
        for widget in self.legacy_bars:
            widget.setVisible(progress_visible and not library_mode)
        self.library_progress.setVisible(progress_visible and library_mode)
        progress_line = self.library_progress.parentWidget()
        cancel_parent = progress_line if library_mode else self.bars_widget
        if self.cancel_button.parentWidget() is not cancel_parent:
            if library_mode:
                progress_line.layout().addWidget(self.cancel_button, 0, 1)
            else:
                self.bars_widget.layout().addWidget(self.cancel_button)
        self.cancel_button.setVisible(can_cancel)
        self.cancel_button.setEnabled(can_cancel)
        self.bars_widget.setVisible(progress_visible and not library_mode)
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
            self.export_button.setEnabled(not busy and self.page_dirty)
            self.segment_button.setEnabled(not busy and self.panel is not None)
            self.ocr_button.setEnabled(not busy and self.panel is not None and bool(self.panel.regions))
            for control in (self.project_segment, self.project_ocr,
                            self.project_file_search, self.project_file_filter, self.project_files):
                control.setEnabled(not busy)
            for control in (self.format_combo, self.white, self.unify, self.dpi,
                            self.missing_dpi, self.fallback_dpi):
                control.setEnabled(False)
        else:
            self.segment_button.setEnabled(False)
            self.ocr_button.setEnabled(False)
        self._update_review_actions()
        if self.panel:
            self.panel.setEnabled(not busy)
            self.panel.details_widget.setEnabled(not busy)

    def refresh_pending(self):
        if self.library:
            self.refresh_navigation()
            return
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
            self.panel._preview_region_selected(order)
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
        self._invalidate_reference_match()
        if self._reference_worker:
            self._reference_worker.wait()
        QApplication.instance().removeEventFilter(self)
        if self.task:
            self.task.requestInterruption()
            self.task.wait()
        self._commit_text()
        self.persist_settings()
        self.project_files.wait_for_thumbnail()
        self._clear_panel()
