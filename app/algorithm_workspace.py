"""在主窗口中用独立样图调试抠图、分字与文字识别。"""
from copy import deepcopy
import json
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import time

from PySide6.QtCore import QEvent, QPointF, QRectF, QSignalBlocker, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import (QCheckBox, QFormLayout, QGridLayout, QHBoxLayout, QLabel,
                               QFrame, QLineEdit, QProgressBar, QScrollArea, QSizePolicy,
                               QSplitter, QVBoxLayout, QWidget)

from .character_project import segment_page_regions
from .character_workspace import CharacterTask
from .desktop import (ImageView, PreviewFilenameLabel, _open_preview_image, _preview_level,
                      build_preview_panel, choose_directory, fit_view_icon)
from .exporting import read_dpi, read_text_image
from .library_project import (ALGORITHMS, SUFFIXES, algorithm, algorithm_info, algorithm_parameters,
                              algorithm_users, published_binding, register_algorithm, running_binding,
                              save_algorithm_parameters)
from .library_ui import button, card, heading, spin
from .ocr_models import DEFAULT_MODEL, model_info, recognize_regions as recognize_with_model
from .timing import write_timing
from .diagnostics import DiagnosticRun, task_checkpoint
from .widgets import NoWheelComboBox, NoWheelDoubleSpinBox, PageJumpSpinBox
from .workbench_theme import SIDEBAR_WIDTH

STAGES = ("cleanup", "characters", "ocr")
NAMES = {"cleanup": "抠图", "characters": "分字", "ocr": "文字识别"}
ACTIONS = {"cleanup": "去除背景", "characters": "划分单字", "ocr": "识别文字"}
PARAMETERS = {
    "cleanup": (
        ("image_type", "资料类型", "未指定分析参数时，按资料类型选择基础参数。",
         (("古代碑文拓印", "rubbing"), ("古籍扫描", "book"), ("古代手稿扫描", "manuscript"), ("其他文献图像", "other"))),
        ("mode", "去背景策略", "选择不同的掩膜筛选及去杂流程。",
         (("保守去背景", "conservative"), ("平衡去背景", "balanced"), ("强力去背景", "strong"))),
        ("background_radius", "背景判定半径", "背景变化缓慢时可适当调大。", (3, 301, 2)),
        ("contrast", "分析对比度", "调节分析时的明暗差异，保留原始墨色。", (.5, 2., .05)),
        ("threshold_bias", "文字判定偏移", "调大可纳入更多较浅的候选像素，也可能带回背景杂点。", (-80, 80, 1)),
        ("denoise_radius", "分析降噪半径", "平滑分析图。数值过大可能影响细笔画。", (0., 4., .05)),
        ("keep_faint", "保留淡色笔画", "启用保留淡色笔画的阈值策略，实际效果可用样图检查。", None),
    ),
    "characters": (
        ("reading_order", "阅读顺序", "决定布局分析方向和单字编号。",
         (("竖排：从右到左", "vertical_rl"), ("横排：从左到右", "horizontal_lr"))),
        ("projection_gap_scale", "行列间隙合并倍率", "相邻行列挤成一框时可调小。默认 1.00。", (.5, 1.5, .05)),
        ("fragment_gap_scale", "偏旁断笔合并倍率", "偏旁被拆开可调大，邻字被合并可调小。默认 1.00。", (.5, 1.5, .05)),
        ("minimum_ink_scale", "最小字形墨迹倍率", "小字漏检可调小，杂点独立成框可调大。默认 1.00。", (.5, 1.5, .05)),
    ),
    "ocr": (
        ("ocr_threshold", "识别最低置信度", "达到阈值的有效单字会自动确认，低分结果显示为未识别。默认 0.50。",
         (0., 1., .05)),
    ),
}


def load_preview(path, alpha=False):
    """解码适配窗口的首帧，保留完整像素尺寸供后续高清加载。"""
    with _open_preview_image(path, alpha) as opened:
        size = opened.size
        with _preview_level(opened, 1600, alpha) as pixels:
            image_format = QImage.Format.Format_RGBA8888 if alpha else QImage.Format.Format_RGB888
            image = QImage(pixels.tobytes(), pixels.width, pixels.height,
                           pixels.width * (4 if alpha else 3), image_format).copy()
    if image.isNull():
        raise ValueError("无法生成图像预览。")
    return image, size, read_dpi(path)[0]


class TrialResultView(ImageView):
    """在只读结果画布上绘制字框和识别标注。"""

    def __init__(self, original_view: ImageView):
        super().__init__("去背景结果")
        self.original_view = original_view
        self.preserve_preview_alpha = True
        self.regions = []
        self.recognized = False
        self.region_source_size = (1, 1)

    def _image_extent(self) -> tuple[float, float]:
        # 去背景结果与原图对应同一画幅，分字坐标仍使用结果图的实际像素尺寸。
        return self.original_view._image_extent()

    def show_regions(self, regions, recognized=False):
        self.regions = regions
        self.recognized = recognized
        self.region_source_size = tuple(self.source_size)
        self.update()

    def paintEvent(self, event):
        super().paintEvent(event)
        if self._loading_timer.isActive() or self.pixmap.isNull() or not self.regions:
            return
        image = self._image_rect()
        source_width, source_height = self.region_source_size
        scale_x = image.width() / max(1, source_width)
        scale_y = image.height() / max(1, source_height)
        viewport = QRectF(self.rect()).adjusted(0, 0, 0, -25)
        with QPainter(self) as painter:
            painter.setClipRect(viewport)
            metrics = painter.fontMetrics()
            blue = QColor("#235ba6")
            for index, region in enumerate(self.regions, 1):
                box = QRectF(image.left() + region.x * scale_x, image.top() + region.y * scale_y,
                             region.width * scale_x, region.height * scale_y)
                if not box.intersects(viewport):
                    continue
                painter.setPen(QPen(blue, 1.25))
                if region.boundary_mode == "polygon" and region.polygon:
                    polygons = region.polygon
                    if isinstance(polygons[0][0], (float, int)):
                        polygons = [polygons]
                    for polygon in polygons:
                        painter.drawPolygon(QPolygonF([QPointF(image.left() + x * scale_x,
                                                               image.top() + y * scale_y) for x, y in polygon]))
                else:
                    painter.drawRect(box)
                label = f"{index:03d} {region.label}" if self.recognized else f"{index:03d}"
                height = metrics.height() + 2
                # 标签始终以字框上边为锚点并限制在可视区域内，避免平移后把顶部字框的标签画到字框下方。
                top = max(viewport.top(), min(box.top() - height, viewport.bottom() - height))
                width = metrics.horizontalAdvance(label) + 8
                left = max(viewport.left(), min(box.left(), viewport.right() - width))
                tag = QRectF(left, top, width, height)
                painter.fillRect(tag, blue)
                painter.setPen(QColor("white"))
                painter.drawText(tag, Qt.AlignmentFlag.AlignCenter, label)


class AlgorithmTrialTask(CharacterTask):
    """通知界面抠图已结束，后台开始解码结果预览。"""

    preview_started = Signal()


class AlgorithmAdjustmentPage(QWidget):
    """管理独立样图的三步试运行和算法参数保存。"""

    timing_log_path = Path(__file__).resolve().parent.parent / "logs" / "算法调整.log"

    def __init__(self, parent):
        super().__init__(parent)
        self.libraries = None
        self.temporary = None
        self.trial_worker = None
        self.active = None
        self.preview_loading_view = None
        self.preview_loading_view = None
        self.leave_callback = None
        self.sample = None
        self.sample_directory = None
        self.sample_files = []
        self.sample_index = -1
        self._position_restore = None
        self.cleaned = None
        self.regions = None
        self.recognized = None
        self.retired = set()
        self.dirty = set()
        self.pending_high_res = []
        self.stage_cache = {stage: {} for stage in STAGES}
        self.active_run = None
        self.controls, self.algorithms, self.panels = {}, {}, {}
        self.run_buttons, self.save_buttons, self.step_status, self.details = {}, {}, {}, {}
        self.original_view = ImageView("原图")
        self.result_view = TrialResultView(self.original_view)
        self.views = (self.original_view, self.result_view)
        self.high_res_timer = QTimer(self, singleShot=True, interval=120)
        self.high_res_timer.timeout.connect(self._load_high_res)
        for view, peer in zip(self.views, reversed(self.views)):
            view.view_changed.connect(peer.set_view_state)
            view.zoomed_in.connect(self._queue_high_res)
            view.high_res_finished.connect(self._after_high_res)

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(6)
        self._build_save_panel(root)

        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(4)
        self.sidebar_frame = QFrame(objectName="libraryCard")
        self.sidebar_frame.setFixedWidth(SIDEBAR_WIDTH)
        sidebar_frame_layout = QVBoxLayout(self.sidebar_frame)
        sidebar_frame_layout.setContentsMargins(6, 6, 6, 6)
        sidebar = QWidget()
        sidebar_layout = QVBoxLayout(sidebar)
        sidebar_layout.setContentsMargins(0, 0, 0, 0)
        self.sample_selection = self._build_sample_selection()

        settings = QWidget()
        settings_layout = QVBoxLayout(settings)
        settings_layout.setContentsMargins(0, 0, 0, 0)
        for stage in STAGES:
            settings_layout.addWidget(self._build_stage(stage))
        settings_layout.addStretch()
        scroll = QScrollArea()
        self.settings_scroll = scroll
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(settings)
        self.settings_viewport = scroll.viewport()
        self.settings_viewport.installEventFilter(self)
        sidebar_layout.addWidget(self.sample_selection)
        sidebar_layout.addWidget(scroll, 1)
        sidebar_frame_layout.addWidget(sidebar)
        body.addWidget(self.sidebar_frame)

        self.preview_frame = QFrame(objectName="panel")
        preview_frame_layout = QVBoxLayout(self.preview_frame)
        preview_frame_layout.setContentsMargins(8, 6, 8, 6)
        preview_area = QWidget()
        preview_layout = QGridLayout(preview_area)
        preview_layout.setContentsMargins(0, 0, 0, 0)
        preview_layout.setRowStretch(0, 1)

        self.previous_sample_button = button("上一张", lambda: self._navigate_sample(-1))
        self.next_sample_button = button("下一张", lambda: self._navigate_sample(1))
        for control in (self.previous_sample_button, self.next_sample_button):
            control.setMinimumWidth(72)

        paging = QWidget()
        paging_layout = QHBoxLayout(paging)
        paging_layout.setContentsMargins(0, 0, 0, 0)
        paging_layout.setSpacing(8)
        paging_layout.addWidget(self.previous_sample_button)
        paging_layout.addWidget(self.next_sample_button)
        self.sample_page_label = QLabel("0 / 0", objectName="muted")
        self.sample_page_label.setMinimumWidth(85)
        self.sample_page_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        paging_layout.addWidget(self.sample_page_label)
        jump_group = QWidget()
        jump_group.setFixedSize(150, 36)
        jump_layout = QHBoxLayout(jump_group)
        jump_layout.setContentsMargins(0, 0, 0, 0)
        jump_layout.setSpacing(4)
        jump_label = QLabel("跳至", alignment=Qt.AlignmentFlag.AlignCenter)
        jump_label.setFixedSize(38, 36)
        self.sample_jump = PageJumpSpinBox()
        self.sample_jump.setRange(1, 1)
        self.sample_jump.editingFinished.connect(self._jump_to_sample)
        jump_label.setBuddy(self.sample_jump)
        jump_layout.addWidget(jump_label)
        jump_layout.addWidget(self.sample_jump)
        paging_layout.addWidget(jump_group)

        self.original_title = QLabel("原图")
        self.result_title = QLabel("处理效果")
        self.original_filename = PreviewFilenameLabel()
        self.result_filename = PreviewFilenameLabel()
        self.preview_splitter = QSplitter(Qt.Orientation.Horizontal)
        self.preview_splitter.setChildrenCollapsible(False)
        self.preview_splitter.addWidget(build_preview_panel(self.result_view, self.result_filename,
                                                          title=self.result_title))
        self.preview_splitter.addWidget(build_preview_panel(self.original_view, self.original_filename,
                                                          title=self.original_title))
        self.preview_splitter.setStretchFactor(0, 1)
        self.preview_splitter.setStretchFactor(1, 1)
        self.preview_splitter.setSizes([1, 1])
        preview_layout.addWidget(self.preview_splitter, 0, 0, 1, 2)
        self.reset_button = button("", self.reset_views)
        self.reset_button.setIcon(fit_view_icon())
        self.reset_button.setIconSize(QSize(22, 22))
        self.reset_button.setFixedWidth(48)
        self.reset_button.setToolTip("重置视图 · 适合窗口")
        self.reset_button.setAccessibleName("重置视图")
        navigation = QGridLayout()
        navigation.setHorizontalSpacing(0)
        navigation.setColumnStretch(0, 1)
        navigation.setColumnStretch(2, 1)
        navigation.addWidget(self.reset_button, 0, 1, Qt.AlignmentFlag.AlignCenter)
        navigation.addWidget(paging, 0, 2, Qt.AlignmentFlag.AlignRight)
        preview_layout.addLayout(navigation, 1, 0, 1, 2)
        preview_frame_layout.addWidget(preview_area)
        body.addWidget(self.preview_frame, 1)
        root.addLayout(body, 1)
        self.status = QLabel("请先选择样图目录。", wordWrap=True)
        root.addWidget(self.status)
        progress_row = QHBoxLayout()
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.cancel_button = button("取消执行", self.cancel)
        progress_row.addWidget(self.progress, 1)
        progress_row.addWidget(self.cancel_button)
        root.addLayout(progress_row)
        self._refresh()

    def eventFilter(self, watched, event):  # noqa: N802
        # 滚动条出现或隐藏时，保持样图选择与参数区的可见宽度一致。
        if watched is self.settings_viewport and event.type() == QEvent.Type.Resize:
            self.sample_selection.setFixedWidth(event.size().width())
        return super().eventFilter(watched, event)

    def _build_sample_selection(self):
        panel, layout = card()
        layout.setContentsMargins(8, 6, 8, 6)
        layout.setSpacing(6)
        layout.addWidget(heading("样图选择"))
        directory_controls = QHBoxLayout()
        self.sample_path = QLineEdit(readOnly=True)
        self.sample_path.setAccessibleName("样图目录")
        directory_controls.addWidget(self.sample_path, 1)
        self.choose_button = button("浏览", self.choose_sample_directory)
        directory_controls.addWidget(self.choose_button)
        layout.addLayout(directory_controls)
        self.sample_recursive = QCheckBox("遍历子目录")
        self.sample_recursive.toggled.connect(self._sample_options_changed)
        layout.addWidget(self.sample_recursive)
        self.scan_button = button("扫描样图", self.scan_samples, True)
        layout.addWidget(self.scan_button, alignment=Qt.AlignmentFlag.AlignLeft)
        return panel

    def _build_stage(self, stage):
        panel, layout = card()
        layout.setContentsMargins(8, 6, 8, 6)
        layout.setSpacing(6)
        self.panels[stage] = panel
        title = QHBoxLayout()
        title.addWidget(heading(NAMES[stage]))
        title.addStretch()
        self.step_status[stage] = QLabel(objectName="muted")
        title.addWidget(self.step_status[stage])
        layout.addLayout(title)
        combo = NoWheelComboBox()
        combo.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.algorithms[stage] = combo
        layout.addWidget(combo)
        form_panel = QWidget()
        form = QFormLayout(form_panel)
        form.setContentsMargins(0, 0, 0, 0)
        form.setVerticalSpacing(3)
        self.controls[stage] = {}
        for key, label, description, options in PARAMETERS[stage]:
            if options is None:
                control = QCheckBox(label)
                signal = control.toggled
                form.addRow(control)
            elif isinstance(options[0], tuple):
                control = NoWheelComboBox()
                for display, value in options:
                    control.addItem(display, value)
                signal = control.currentIndexChanged
                form.addRow(label, control)
            else:
                minimum, maximum, increment = options
                if isinstance(minimum, int):
                    control = spin(minimum, maximum, minimum)
                else:
                    control = NoWheelDoubleSpinBox()
                    control.setDecimals(2)
                    control.setRange(minimum, maximum)
                control.setSingleStep(increment)
                signal = control.valueChanged
                form.addRow(label, control)
            control.setToolTip(description)
            self.controls[stage][key] = control
            signal.connect(lambda _, step=stage: self._changed(step))
        combo.currentIndexChanged.connect(lambda _: self._select_algorithm(stage))
        toggle = button(f"{NAMES[stage]}参数", lambda checked: self._expand(stage, checked))
        toggle.setObjectName("quiet")
        toggle.setCheckable(True)
        self.details[stage] = (toggle, form_panel)
        layout.addWidget(toggle)
        layout.addWidget(form_panel)
        form_panel.hide()
        actions = QHBoxLayout()
        run = button(ACTIONS[stage], lambda: self.run(stage), True)
        save = button(f"保存{NAMES[stage]}算法", lambda: self._show_save(stage))
        save.setObjectName("quiet")
        self.run_buttons[stage] = run
        self.save_buttons[stage] = save
        actions.addWidget(run, 1)
        actions.addWidget(save)
        layout.addLayout(actions)
        return panel

    def _expand(self, stage, expanded):
        for current, (toggle, form) in self.details.items():
            visible = current == stage and expanded
            toggle.setChecked(visible)
            form.setVisible(visible)

    def open(self, libraries):
        self.libraries = Path(libraries)
        state = self._position_restore or {}
        for stage in self.algorithms:
            self._populate_algorithms(stage, state.get("algorithms", {}).get(stage))
        expanded = state.get("expanded", "cleanup")
        self._expand(expanded if expanded in self.details else "cleanup", True)
        from .workspace_position import restore_scroll
        restore_scroll(self.settings_scroll, state.get("scroll", 0))
        directory = state.get("directory")
        if directory and Path(directory).is_dir():
            self.sample_directory = Path(directory)
            with QSignalBlocker(self.sample_recursive):
                self.sample_recursive.setChecked(bool(state.get("recursive", False)))
            self._update_sample_path()
            self.scan_samples()
        else:
            self._position_restore = None
        self._refresh()

    def set_position_restore(self, state):
        self._position_restore = state if isinstance(state, dict) else None

    def capture_position(self):
        from .workspace_position import view_position
        state = {"directory": str(self.sample_directory) if self.sample_directory else "",
                "recursive": self.sample_recursive.isChecked(),
                "sample": str(self.sample) if self.sample else (self._position_restore or {}).get("sample", ""),
                "index": self.sample_index,
                "view": view_position(self.original_view),
                "algorithms": {stage: combo.currentData() for stage, combo in self.algorithms.items()},
                "expanded": next((stage for stage, (toggle, _) in self.details.items() if toggle.isChecked()), "cleanup"),
                "scroll": self.settings_scroll.verticalScrollBar().value()}
        if self.sample is None and self._position_restore:
            for key in ("sample", "index", "view"):
                if key in self._position_restore:
                    state[key] = self._position_restore[key]
        return state

    def _populate_algorithms(self, stage, identity=None):
        combo = self.algorithms[stage]
        with QSignalBlocker(combo):
            combo.clear()
            for key, (name, _) in ALGORITHMS[stage].items():
                combo.addItem(name, key)
            combo.setCurrentIndex(max(0, combo.findData(identity)))
        self._select_algorithm(stage, changed=False)

    def _select_algorithm(self, stage, *, changed=True):
        identity = self.algorithms[stage].currentData()
        params = algorithm_parameters(stage, identity)
        if stage == "cleanup" and identity:
            white_scan = algorithm_info(stage, identity)[1] == "mohe_cleanup"
            form = self.details[stage][1].layout()
            for key, control in self.controls[stage].items():
                form.setRowVisible(control, not white_scan or key in ("mode", "threshold_bias", "keep_faint"))
        for key, control in self.controls[stage].items():
            if key not in params:
                continue
            with QSignalBlocker(control):
                if isinstance(control, NoWheelComboBox):
                    control.setCurrentIndex(max(0, control.findData(params[key])))
                elif isinstance(control, QCheckBox):
                    control.setChecked(params[key])
                else:
                    control.setValue(params[key])
        if changed:
            self._changed(stage)
            if self.save_panel.isVisible() and stage == self.save_stage.currentData():
                self._save_notice()

    def _parameters(self, stage):
        values = {}
        identity = self.algorithms[stage].currentData()
        white_scan = stage == "cleanup" and identity and algorithm_info(stage, identity)[1] == "mohe_cleanup"
        for key, control in self.controls[stage].items():
            if white_scan and key not in ("image_type", "mode", "threshold_bias", "keep_faint"):
                continue
            if white_scan and key == "image_type":
                values[key] = "book"
                continue
            if isinstance(control, NoWheelComboBox):
                values[key] = control.currentData()
            elif isinstance(control, QCheckBox):
                values[key] = control.isChecked()
            else:
                values[key] = control.value()
        if stage == "ocr":
            values["ocr_model_id"] = algorithm_info(stage, self.algorithms[stage].currentData())[1]
        return values

    @staticmethod
    def _file_signature(path):
        path = Path(path)
        try:
            stat = path.stat()
            return (str(path.resolve()), stat.st_size, stat.st_mtime_ns)
        except OSError:
            return (str(path.resolve()), None, None)

    def _cache_key(self, stage, source, values):
        payload = {"stage": stage, "source": self._file_signature(source), "values": values}
        return json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)

    @staticmethod
    def _region_signature(regions):
        return tuple((region.x, region.y, region.width, region.height,
                      region.boundary_mode, repr(region.polygon)) for region in regions)

    def _is_cached_path(self, path):
        target = Path(path).resolve()
        return any(Path(item["path"]).resolve() == target
                   for item in self.stage_cache["cleanup"].values()
                   if Path(item["path"]).exists())

    def _clear_stage_cache(self):
        # 临时目录统一在离开页面时清理，避免切换图片时删除仍在高清加载的文件。
        self.stage_cache = {stage: {} for stage in STAGES}

    def _write_timing_log(self, status, detail=""):
        run = self.active_run
        self.active_run = None
        if run is None:
            return 0.0
        elapsed = time.perf_counter() - run["started"]
        record = {
            "时间": time.strftime("%Y-%m-%d %H:%M:%S"),
            "图片": str(run["source"]),
            "步骤": "扫描样图" if run["stage"] == "scan" else NAMES.get(run["stage"], "图片载入"),
            "算法": run.get("algorithm", ""),
            "耗时秒": round(elapsed, 3),
            "缓存复用": bool(run.get("cache_hit", False)),
            "状态": status,
            "说明": detail,
            "参数": run.get("parameters", {}),
        }
        try:
            self.timing_log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.timing_log_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        except OSError:
            pass
        write_timing(record["步骤"], record["图片"], elapsed,
                     algorithm=record["算法"], status=status, detail=detail,
                     缓存复用=record["缓存复用"], 参数=record["参数"])
        return elapsed

    def _changed(self, stage):
        self._invalidate(stage)
        self.dirty.add(stage)
        self.status.setText(f"{NAMES[stage]}参数已修改，请重新点击「{ACTIONS[stage]}」。")
        self._refresh()

    def _invalidate(self, stage):
        self.recognized = None
        if stage != "ocr":
            self.regions = None
        if stage == "cleanup" and self.cleaned is not None:
            if not self._is_cached_path(self.cleaned):
                self.retired.add(self.cleaned)
            self.cleaned = None
            with QSignalBlocker(self.result_view):
                self.result_view.clear_image()
        self.result_view.show_regions(self.regions or [])
        self._clear_retired()

    def _refresh(self):
        busy = self.trial_worker is not None
        show_progress = busy and getattr(self, "preview_loading_view", None) is None
        available = (self.sample is not None, self.cleaned is not None, bool(self.regions))
        completed = (self.cleaned is not None, self.regions is not None, self.recognized is not None)
        waiting = ("等待样图", "等待抠图", "等待分字")
        for stage, allowed, done, wait in zip(STAGES, available, completed, waiting):
            self.run_buttons[stage].setEnabled(allowed and not busy)
            self.step_status[stage].setText(
                "执行中" if self.active == stage else "已完成" if done else
                "待重新处理" if stage in self.dirty else "可执行" if allowed else wait)
            for control in self.controls[stage].values():
                control.setEnabled(not busy)
        for combo in self.algorithms.values():
            combo.setEnabled(not busy)
        self.choose_button.setEnabled(not busy)
        self.sample_recursive.setEnabled(not busy)
        self.scan_button.setEnabled(not busy and self.sample_directory is not None)
        for save_button in self.save_buttons.values():
            save_button.setEnabled(not busy)
        self.save_panel.setEnabled(not busy)
        self.reset_button.setEnabled(self.sample is not None)
        total = len(self.sample_files)
        current = self.sample_index + 1
        self.sample_page_label.setText(f"{current} / {total}")
        with QSignalBlocker(self.sample_jump):
            self.sample_jump.setRange(1, max(1, total))
            self.sample_jump.setValue(max(1, current))
            self.sample_jump.setEnabled(not busy and total > 1)
        self.previous_sample_button.setEnabled(not busy and self.sample_index > 0)
        self.next_sample_button.setEnabled(
            not busy and 0 <= self.sample_index < total - 1)
        self.progress.setVisible(show_progress)
        self.cancel_button.setVisible(show_progress)
        sample_name = self.sample.name if self.sample else ""
        self.original_filename.set_filename(sample_name)
        self.result_filename.set_filename(sample_name if self.cleaned else "")
        self.result_title.setToolTip("识别结果" if completed[2] else "单字边界" if completed[1]
                                     else "去背景结果" if completed[0] else "暂无结果")

    def choose_sample_directory(self):
        if self.trial_worker:
            return
        directory = choose_directory(self, "选择样图目录", self.sample_directory)
        if directory:
            self.set_sample_directory(directory)

    def set_sample_directory(self, directory):
        if self.trial_worker:
            return
        directory = Path(directory)
        if directory == self.sample_directory:
            return
        self.sample_directory = directory
        self._update_sample_path()
        self._sample_options_changed()

    def _update_sample_path(self):
        text = str(self.sample_directory) if self.sample_directory is not None else ""
        self.sample_path.setText(text)
        self.sample_path.setToolTip(text)
        self.sample_path.setCursorPosition(0)

    def _sample_options_changed(self):
        self._clear_sample_preview("请点击「扫描样图」。" if self.sample_directory is not None
                                   else "请先选择样图目录。")

    def scan_samples(self):
        directory = self.sample_directory
        if directory is None or self.trial_worker:
            return
        recursive = self.sample_recursive.isChecked()
        self._clear_sample_preview("正在扫描样图……")

        def job(task):
            if not directory.is_dir():
                raise ValueError("所选路径不是有效目录。")
            iterator = directory.rglob("*") if recursive else directory.iterdir()
            files = []
            for path in iterator:
                if task.isInterruptionRequested():
                    return {"cancelled": True}
                if path.suffix.casefold() in SUFFIXES and path.is_file():
                    files.append(path)
            return sorted(files, key=lambda path: (str(path.relative_to(directory)).casefold(), str(path)))

        self._start("scan", job, source=directory)

    def _clear_sample_preview(self, message):
        self.pending_high_res.clear()
        self.high_res_timer.stop()
        self._clear_stage_cache()
        self._invalidate("cleanup")
        self.original_view.clear_image()
        self.sample = None
        self.sample_files = []
        self.sample_index = -1
        self.dirty.clear()
        self.status.setText(message)
        self._refresh()

    def _navigate_sample(self, offset):
        self._go_to_sample(self.sample_index + offset)

    def _jump_to_sample(self):
        self._go_to_sample(self.sample_jump.value() - 1)

    def _go_to_sample(self, index):
        if not self.trial_worker and index != self.sample_index and 0 <= index < len(self.sample_files):
            self.load_sample(self.sample_files[index], index=index)

    def load_sample(self, path, *, index=None):
        if self.trial_worker:
            return
        path = Path(path)
        if self.sample is not None and path.resolve() != Path(self.sample).resolve():
            self._clear_stage_cache()
        if index is None:
            self.sample_directory = path.parent
            self.sample_files = [path]
            self.sample_index = 0
            self._update_sample_path()
        else:
            self.sample_index = index
        self._invalidate("cleanup")
        self.original_view.clear_image()
        self.sample = None
        self.dirty.clear()

        def job(task):
            task.report(5, "正在读取样图")
            return path, load_preview(path)

        self._start("sample", job, source=path, algorithm_name="图片载入", preview_view=self.original_view)

    def run(self, stage):
        if (self.trial_worker or not self.sample or (stage != "cleanup" and not self.cleaned)
                or (stage == "ocr" and not self.regions)):
            return

        source = Path(self.sample)
        params = self._parameters(stage)
        algorithm_id = self.algorithms[stage].currentData()
        algorithm_name = (algorithm_info(stage, algorithm_id)[0]
                          if algorithm_id else model_info(params.get("ocr_model_id", DEFAULT_MODEL)).name)
        try:
            binding = running_binding(stage, published_binding(stage, algorithm_id, "样图试验", params))
        except (OSError, ValueError) as exc:
            self.status.setText(str(exc))
            return
        cache_values = {"binding": binding}
        if stage == "ocr":
            cache_values["characters_algorithm"] = self.algorithms["characters"].currentData()
            cache_values["regions"] = self._region_signature(self.regions)
        cache_key = self._cache_key(stage, source if stage == "cleanup" else self.cleaned, cache_values)
        cached = self.stage_cache[stage].get(cache_key)
        if cached and ((stage == "cleanup" and Path(cached["path"]).is_file())
                       or stage != "cleanup"):
            self._invalidate(stage)

            def cached_job(task):
                task.report(95, f"正在复用{NAMES[stage]}缓存结果")
                if stage == "cleanup":
                    cached_path = Path(cached["path"])
                    return cached_path, load_preview(cached_path, alpha=True)
                return deepcopy(cached["result"])

            self._start(stage, cached_job, source=source, algorithm_name=algorithm_name,
                        parameters=params, cache_key=cache_key, cache_hit=True,
                        preview_view=self.result_view if stage == "cleanup" else None)
            return

        self._invalidate(stage)
        if stage == "cleanup":
            if self.temporary is None:
                self.temporary = TemporaryDirectory(prefix="imagelab-algorithm-")
            output = Path(self.temporary.name) / (
                "抠图-" + hashlib.sha1(cache_key.encode("utf-8")).hexdigest()[:12])
            implementation = algorithm(stage, algorithm_id)

            def job(task):
                result = implementation.process_image(
                    source, output, params["image_type"], params["mode"], params["keep_faint"],
                    params=params, generate_preview=False, output_format="png", progress_callback=task.report)
                cleaned = output / result["enhanced"]
                task.report(100, "正在读取处理效果预览")
                task.preview_started.emit()
                return cleaned, load_preview(cleaned, alpha=True)
        else:
            path = self.cleaned
            implementation = (algorithm("characters", self.algorithms["characters"].currentData())
                              if stage == "characters" else None)
            regions = deepcopy(self.regions) if stage == "ocr" else None

            def job(task):
                task.report(2, "正在读取去背景样图")
                task_checkpoint("开始读取去背景样图", 初始化图=path)
                with read_text_image(path) as image:
                    if stage == "characters":
                        task.report(15, "正在划分单字")
                        return segment_page_regions(image, params["reading_order"], implementation, params) or []
                    recognize_with_model(image, regions, params["ocr_threshold"], task.report,
                                         model_id=params.get("ocr_model_id", DEFAULT_MODEL))
                    return regions
        self._start(stage, job, source=source, algorithm_name=algorithm_name,
                    parameters=params, cache_key=cache_key)

    def _start(self, stage, job, *, source=None, algorithm_name="", parameters=None,
               cache_key=None, cache_hit=False, preview_view=None):
        self.save_panel.hide()
        self.active = stage
        self.active_run = {
            "stage": stage,
            "source": Path(source) if source is not None else Path(""),
            "started": time.perf_counter(),
            "algorithm": algorithm_name,
            "parameters": deepcopy(parameters or {}),
            "cache_key": cache_key,
            "cache_hit": cache_hit,
        }
        diagnostic = DiagnosticRun("算法调整", NAMES[stage], 图片=source, 算法=algorithm_name,
                                   缓存复用=cache_hit) if stage in ("characters", "ocr") else None
        if diagnostic:
            diagnostic.mark("界面启动任务")
        worker = self.trial_worker = AlgorithmTrialTask(job, self, diagnostic=diagnostic)
        worker.progress.connect(self._progress)
        worker.preview_started.connect(self._begin_result_preview)
        worker.completed.connect(self._completed)
        worker.failed.connect(self._failed)
        worker.finished.connect(self._finished)
        worker.finished.connect(worker.deleteLater)
        self.progress.setRange(0, 0 if stage == "scan" else 100)
        self.progress.setValue(0)
        self.cancel_button.setEnabled(True)
        if stage == "scan":
            self.status.setText("正在扫描样图……")
        elif stage == "sample":
            self.status.setText("正在读取样图……")
        else:
            self.status.setText(f"正在执行「{ACTIONS[stage]}」……")
        self.preview_loading_view = preview_view
        if preview_view is not None:
            preview_view.set_loading(True)
        self._refresh()
        worker.start()

    def _begin_result_preview(self):
        self.preview_loading_view = self.result_view
        self.result_view.set_loading(True)
        self._refresh()

    def _progress(self, value, message):
        self.progress.setValue(value)
        self.status.setText(message)

    def _completed(self, result):
        diagnostic = self.trial_worker.diagnostic
        if diagnostic:
            diagnostic.mark("界面收到后台结果")
        if self.trial_worker.isInterruptionRequested() or (isinstance(result, dict) and result.get("cancelled")):
            elapsed = self._write_timing_log("已取消执行")
            self.status.setText(f"已取消执行，已耗时 {elapsed:.2f} 秒。")
            return
        stage = self.active
        run = self.active_run
        elapsed = self._write_timing_log("完成")
        if stage == "scan":
            self.sample_files = result
            if not result:
                self.status.setText("样图目录中没有可读取的图片。")
        elif stage in ("sample", "cleanup"):
            path, (image, size, dpi) = result
            view = self.original_view if stage == "sample" else self.result_view
            zoom, pan = self.original_view.zoom, QPointF(self.original_view.pan)
            with QSignalBlocker(view):
                view.set_preview_image(image, path)
                view.set_coordinate_size(*size, dpi)
            if stage == "sample":
                self.sample = path
                self.reset_views()
                if self._position_restore:
                    from .workspace_position import restore_view
                    restore_view(self.original_view, self._position_restore.get("view"))
                    self._position_restore = None
                position = f"第 {self.sample_index + 1} / {len(self.sample_files)} 张" \
                    if self.sample_index >= 0 else ""
                relative = path.relative_to(self.sample_directory) \
                    if self.sample_directory and path.is_relative_to(self.sample_directory) else path.name
                self.status.setText(f"已载入样图「{relative}」{position}，载入耗时 {elapsed:.2f} 秒，"
                                    "请点击「去除背景」。")
            else:
                self.cleaned = path
                if run and run.get("cache_key") and not run.get("cache_hit"):
                    self.stage_cache["cleanup"][run["cache_key"]] = {"path": str(path)}
                view.set_view_state(zoom, pan)
                self._queue_high_res()
                self.status.setText(f"去背景已完成，耗时 {elapsed:.2f} 秒，可以划分单字。")
        elif stage == "characters":
            self.regions = result
            if run and run.get("cache_key") and not run.get("cache_hit"):
                self.stage_cache["characters"][run["cache_key"]] = {"result": deepcopy(result)}
            diagnostic.mark("开始更新分字字框", 字框数=len(result))
            self.result_view.show_regions(result)
            diagnostic.mark("分字字框已提交绘制")
            self.status.setText(f"已划分 {len(result)} 个字，可以识别文字。" if result
                                else "未找到单字，请调整分字参数后重试。")
            self.status.setText(f"{self.status.text()} 耗时 {elapsed:.2f} 秒。")
        else:
            self.recognized = result
            if run and run.get("cache_key") and not run.get("cache_hit"):
                self.stage_cache["ocr"][run["cache_key"]] = {"result": deepcopy(result)}
            self.result_view.show_regions(result, recognized=True)
            recognized = sum(region.label != "未识别" for region in result)
            pending = sum(region.status == "待校对" for region in result)
            self.status.setText(f"识别完成。共 {len(result)} 字，{recognized} 字有识别结果，"
                                f"{pending} 字待校对，耗时 {elapsed:.2f} 秒。")
        self.dirty.discard(stage)

    def _failed(self, error):
        if self.trial_worker.diagnostic:
            self.trial_worker.diagnostic.mark("界面收到后台错误", 错误=error)
        elapsed = self._write_timing_log("失败", str(error))
        status = (f"已取消执行，已耗时 {elapsed:.2f} 秒。"
                  if self.trial_worker.isInterruptionRequested()
                  else f"执行失败，耗时 {elapsed:.2f} 秒。{error}")
        self.status.setText(status)

    def _finished(self):
        stage = self.active
        if self.preview_loading_view is not None:
            self.preview_loading_view.set_loading(False)
            self.preview_loading_view = None
        self.trial_worker = None
        self.active = None
        if self.leave_callback:
            self._refresh()
            self.leave_callback()
        elif stage == "scan" and self.sample_files:
            from .workspace_position import position_index
            state = self._position_restore or {}
            index = next((i for i, path in enumerate(self.sample_files) if str(path) == state.get("sample")),
                         position_index(state.get("index"), len(self.sample_files)))
            self.load_sample(self.sample_files[index], index=index)
        else:
            self._refresh()

    def cancel(self):
        if self.trial_worker:
            self.trial_worker.requestInterruption()
            self.cancel_button.setEnabled(False)
            self.status.setText("正在取消，等待当前计算结束……")

    def reset_views(self):
        if not self.sample:
            return
        scale = min(view.fit_scale() for view in self.views if not view.pixmap.isNull())
        for view in self.views:
            with QSignalBlocker(view):
                view.reset_view(scale)
        self._queue_high_res()

    def _queue_high_res(self):
        self.pending_high_res = list(self.views)
        self.high_res_timer.start()

    def _load_high_res(self):
        if self.high_res_timer.isActive() or any(view._loaders for view in self.views):
            return
        while self.pending_high_res:
            if self.pending_high_res.pop(0).request_high_res():
                return

    def _after_high_res(self):
        self._clear_retired()
        if self.leave_callback:
            self.leave_callback()
        else:
            self._load_high_res()

    def _clear_retired(self):
        if self.trial_worker or self.result_view._loaders:
            return
        for path in tuple(self.retired):
            try:
                path.unlink(missing_ok=True)
            except OSError:
                continue
            self.retired.remove(path)

    def leave(self, callback):
        self.pending_high_res.clear()
        self.high_res_timer.stop()
        if self.trial_worker or any(view._loaders for view in self.views):
            self.leave_callback = callback
            self.cancel()
            return False
        self.leave_callback = None
        self._invalidate("cleanup")
        self.original_view.clear_image()
        self.sample = None
        self.sample_directory = None
        self.sample_files = []
        self.sample_index = -1
        self._update_sample_path()
        with QSignalBlocker(self.sample_recursive):
            self.sample_recursive.setChecked(False)
        self.dirty.clear()
        self.save_panel.hide()
        if self.temporary:
            self.temporary.cleanup()
            self.temporary = None
        self.stage_cache = {stage: {} for stage in STAGES}
        self.active_run = None
        self.retired.clear()
        self.status.setText("请先选择样图目录。")
        self._refresh()
        return True

    def _build_save_panel(self, root):
        self.save_panel, layout = card()
        row = QHBoxLayout()
        self.save_stage = NoWheelComboBox()
        self.save_stage.addItem("抠图算法", "cleanup")
        self.save_stage.addItem("分字算法", "characters")
        self.save_stage.addItem("文字识别算法", "ocr")
        self.save_stage.currentIndexChanged.connect(self._save_notice)
        row.addWidget(QLabel("保存对象"))
        row.addWidget(self.save_stage)
        row.addStretch()
        row.addWidget(button("发布新版本", lambda: self._save_algorithm(False)))
        row.addWidget(button("另存为新算法", self._show_copy))
        row.addWidget(button("取消", self.save_panel.hide))
        layout.addLayout(row)
        self.save_notice = QLabel(wordWrap=True)
        layout.addWidget(self.save_notice)
        self.copy_row = QWidget()
        fields = QHBoxLayout(self.copy_row)
        fields.setContentsMargins(0, 0, 0, 0)
        self.copy_name = QLineEdit()
        self.copy_name.setPlaceholderText("新算法名称")
        fields.addWidget(self.copy_name, 1)
        fields.addWidget(button("确定另存", lambda: self._save_algorithm(True)))
        layout.addWidget(self.copy_row)
        self.save_panel.hide()
        root.addWidget(self.save_panel)

    def _show_save(self, stage=None):
        if stage is not None:
            with QSignalBlocker(self.save_stage):
                self.save_stage.setCurrentIndex(max(0, self.save_stage.findData(stage)))
        self.copy_row.hide()
        self._save_notice()
        self.save_panel.show()

    def _show_copy(self):
        if not self.trial_worker:
            self.copy_name.clear()
            self.copy_row.show()
            self.copy_name.setFocus()

    def _save_notice(self):
        stage = self.save_stage.currentData()
        target_stage = stage
        identity = self.algorithms[target_stage].currentData()
        if not identity:
            self.save_notice.setText("请先打开算法调整页面并选择对应算法。")
            return
        name = algorithm_info(target_stage, identity)[0]
        users = algorithm_users(self.libraries, target_stage, identity)
        if users:
            if stage == "cleanup":
                action = "保存后可能需要重新执行原图初始化。"
            elif stage == "characters":
                action = "保存后可能需要重新执行单字提取。"
            else:
                action = "保存后可能需要重新执行文字识别。"
            self.save_notice.setText(f"正在使用「{name}」的字库：{'、'.join(users)}。字库仍使用已绑定版本。"
                                     f"在字库设置中切换到新版本后，{action}")
        else:
            label = NAMES[stage]
            self.save_notice.setText(f"目前没有字库使用「{name}」的{label}设置。")

    def _save_algorithm(self, copy):
        if self.trial_worker:
            return
        stage = self.save_stage.currentData()
        target_stage = stage
        identity = self.algorithms[target_stage].currentData()
        if not identity:
            self.save_notice.setText("请先打开算法调整页面并选择对应算法。")
            return
        params = {**algorithm_parameters(target_stage, identity)}
        params.update(self._parameters(stage))
        try:
            if copy:
                identity = register_algorithm(target_stage, self.copy_name.text(), identity, params)
                self._populate_algorithms(target_stage, identity)
            else:
                identity = save_algorithm_parameters(target_stage, identity, params)
                self._populate_algorithms(target_stage, identity)
        except (OSError, ValueError) as exc:
            self.save_notice.setText(f"保存失败。{exc}")
            return
        self.save_panel.hide()
        self.status.setText(f"已保存「{algorithm_info(target_stage, identity)[0]}」的{NAMES[stage]}参数。")
