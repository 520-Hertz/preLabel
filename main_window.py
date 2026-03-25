import os
import shutil
import time
from typing import Dict, List, Optional, Set

from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QColor, QImage, QKeySequence
from PyQt5.QtWidgets import (
    QAction,
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QFileDialog,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLineEdit,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QInputDialog,
    QMenu,
    QPushButton,
    QProgressBar,
    QSplitter,
    QStatusBar,
    QTextEdit,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from app_types import AnnotationBox, ImageState
from canvas import AnnotationCanvas
from dataset_split_dialog import DatasetSplitDialog
from dataset_splitter import DatasetSample, export_split_dataset
from io_utils import box_to_yolo_line, is_image_file, load_classes, load_yolo_labels, read_image_size
from prelabel_worker import PrelabelWorker


class ClassRemapDialog(QDialog):
    def __init__(self, parent, old_labels_dir: str, new_labels_dir: str, old_classes_path: str, new_classes_path: str):
        super().__init__(parent)
        self.setWindowTitle("类别索引重映射")
        self.resize(760, 220)

        layout = QVBoxLayout(self)
        form = QFormLayout()
        layout.addLayout(form)

        self.old_labels_edit = QLineEdit(old_labels_dir)
        self.new_labels_edit = QLineEdit(new_labels_dir)
        self.old_classes_edit = QLineEdit(old_classes_path)
        self.new_classes_edit = QLineEdit(new_classes_path)

        form.addRow("旧标签目录：", self._make_path_row(self.old_labels_edit, is_dir=True))
        form.addRow("新标签目录：", self._make_path_row(self.new_labels_edit, is_dir=True))
        form.addRow("旧 classes.txt：", self._make_path_row(self.old_classes_edit, is_dir=False))
        form.addRow("新 classes.txt：", self._make_path_row(self.new_classes_edit, is_dir=False))

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel, parent=self)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _make_path_row(self, line_edit: QLineEdit, is_dir: bool) -> QWidget:
        row = QWidget(self)
        row_layout = QHBoxLayout(row)
        row_layout.setContentsMargins(0, 0, 0, 0)
        row_layout.addWidget(line_edit, 1)
        btn = QPushButton("浏览...", row)
        if is_dir:
            btn.clicked.connect(lambda: self._browse_dir(line_edit))
        else:
            btn.clicked.connect(lambda: self._browse_file(line_edit))
        row_layout.addWidget(btn)
        return row

    def _browse_dir(self, line_edit: QLineEdit):
        path = QFileDialog.getExistingDirectory(self, "选择目录", line_edit.text().strip() or os.getcwd())
        if path:
            line_edit.setText(os.path.abspath(path))

    def _browse_file(self, line_edit: QLineEdit):
        path, _ = QFileDialog.getOpenFileName(
            self, "选择 classes.txt", line_edit.text().strip() or os.getcwd(), "Text (*.txt);;All files (*.*)"
        )
        if path:
            line_edit.setText(os.path.abspath(path))

    def values(self):
        return (
            self.old_labels_edit.text().strip(),
            self.new_labels_edit.text().strip(),
            self.old_classes_edit.text().strip(),
            self.new_classes_edit.text().strip(),
        )


class BatchPrelabelDialog(QDialog):
    def __init__(self, parent, class_names: List[str]):
        super().__init__(parent)
        self.setWindowTitle("批量预标设置")
        self.resize(420, 520)

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("选择需要模型参与补标的类别（可多选）："))

        self.list_classes = QListWidget(self)
        for i, name in enumerate(class_names):
            item = QListWidgetItem(f"{i}: {name}", self.list_classes)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Unchecked)
        layout.addWidget(self.list_classes, 1)

        self.chk_missing_only = QCheckBox("仅补全“所选类别缺失”的图片（推荐）", self)
        self.chk_missing_only.setChecked(True)
        layout.addWidget(self.chk_missing_only)

        self.chk_select_all = QCheckBox("全选类别", self)
        self.chk_select_all.setChecked(False)
        self.chk_select_all.toggled.connect(self._toggle_all)
        layout.addWidget(self.chk_select_all)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel, parent=self)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _toggle_all(self, checked: bool):
        state = Qt.Checked if checked else Qt.Unchecked
        for i in range(self.list_classes.count()):
            self.list_classes.item(i).setCheckState(state)

    def selected_class_ids(self) -> List[int]:
        ids: List[int] = []
        for i in range(self.list_classes.count()):
            item = self.list_classes.item(i)
            if item.checkState() == Qt.Checked:
                text = item.text().split(":", 1)[0].strip()
                try:
                    ids.append(int(text))
                except ValueError:
                    continue
        return ids

    def missing_only(self) -> bool:
        return self.chk_missing_only.isChecked()


class ModelClassRemapDialog(QDialog):
    """逐类映射：将模型的每个 class_id 映射到项目中对应的类别（或忽略）。"""

    def __init__(
        self,
        parent,
        model_class_names: List[str],
        project_class_names: List[str],
        current_remap: Optional[Dict[int, int]] = None,
        auto_match: bool = False,
    ):
        super().__init__(parent)
        self.setWindowTitle("配置模型类别精确映射")
        self.resize(500, 520)

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(
            "将模型的每个类别映射到项目对应类别。\n"
            "选「忽略」的模型类别不会生成任何标注框。"
        ))

        from PyQt5.QtWidgets import QScrollArea
        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        inner = QWidget()
        inner_layout = QVBoxLayout(inner)
        inner_layout.setSpacing(4)

        self._combos: List[QComboBox] = []
        for i, mname in enumerate(model_class_names):
            row = QWidget()
            row_layout = QHBoxLayout(row)
            row_layout.setContentsMargins(0, 0, 0, 0)
            row_layout.addWidget(QLabel(f"[{i}] {mname}"), 2)
            row_layout.addWidget(QLabel("→"))
            cmb = QComboBox()
            cmb.setMinimumWidth(160)
            cmb.addItem("忽略（不标注）", -1)
            for j, pname in enumerate(project_class_names):
                cmb.addItem(f"[{j}] {pname}", j)
            # 恢复上次配置
            if current_remap is not None and i in current_remap:
                idx = cmb.findData(current_remap[i])
                if idx >= 0:
                    cmb.setCurrentIndex(idx)
            row_layout.addWidget(cmb, 3)
            self._combos.append(cmb)
            inner_layout.addWidget(row)

        inner_layout.addStretch(1)
        scroll.setWidget(inner)
        layout.addWidget(scroll, 1)

        # 快捷按钮：按名称自动匹配
        btn_auto = QPushButton("按名称自动匹配（同名自动对应）")
        btn_auto.clicked.connect(lambda: self._auto_match(model_class_names, project_class_names))
        layout.addWidget(btn_auto)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel, parent=self)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        # 没有历史配置时自动按名称预匹配
        if auto_match and not current_remap:
            self._auto_match(model_class_names, project_class_names)

    def _auto_match(self, model_names: List[str], project_names: List[str]):
        proj_lower = {name.lower(): idx for idx, name in enumerate(project_names)}
        for i, cmb in enumerate(self._combos):
            mname = model_names[i].lower()
            if mname in proj_lower:
                idx = cmb.findData(proj_lower[mname])
                if idx >= 0:
                    cmb.setCurrentIndex(idx)

    def get_remap(self) -> Dict[int, int]:
        """返回 {模型class_id: 项目class_id}，忽略的类别不包含在内。"""
        result: Dict[int, int] = {}
        for i, cmb in enumerate(self._combos):
            v = cmb.currentData()
            if v >= 0:
                result[i] = v
        return result


class ModelScopeDialog(QDialog):
    def __init__(
        self,
        parent,
        class_names: List[str],
        checked_ids: Optional[Set[int]] = None,
        title: str = "设置模型处理类别",
        show_bind_option: bool = False,
        initial_force_class: int = -1,
    ):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(420, 580)

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("勾选该模型允许处理的类别（未勾选即屏蔽）："))

        self.list_classes = QListWidget(self)
        active_ids = checked_ids if checked_ids is not None else set(range(len(class_names)))
        for i, name in enumerate(class_names):
            item = QListWidgetItem(f"{i}: {name}", self.list_classes)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Checked if i in active_ids else Qt.Unchecked)
        layout.addWidget(self.list_classes, 1)

        self.chk_bind = QCheckBox("将该模型绑定到所勾选类别", self)
        self.chk_bind.setChecked(True)
        self.chk_bind.setVisible(show_bind_option)
        layout.addWidget(self.chk_bind)

        # 强制类别映射选项
        grp_remap = QGroupBox("强制类别映射（专项模型必配）")
        remap_layout = QVBoxLayout(grp_remap)
        remap_layout.addWidget(QLabel(
            "适用于衣物/人脸/车辆等专项检测模型：\n"
            "将该模型的所有输出统一映射到指定项目类别。\n"
            "若模型类别与项目类别对应一致，选「不使用」即可。"
        ))
        self.cmb_force_remap = QComboBox(self)
        self.cmb_force_remap.addItem("不使用强制映射（按模型原始类别 ID）", -1)
        for i, name in enumerate(class_names):
            self.cmb_force_remap.addItem(f"全部输出  →  [{i}] {name}", i)
        # 恢复上次设置
        idx = self.cmb_force_remap.findData(initial_force_class)
        if idx >= 0:
            self.cmb_force_remap.setCurrentIndex(idx)
        remap_layout.addWidget(self.cmb_force_remap)
        layout.addWidget(grp_remap)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel, parent=self)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def selected_class_ids(self) -> List[int]:
        ids: List[int] = []
        for i in range(self.list_classes.count()):
            item = self.list_classes.item(i)
            if item.checkState() == Qt.Checked:
                ids.append(i)
        return ids

    def bind_selected(self) -> bool:
        return self.chk_bind.isVisible() and self.chk_bind.isChecked()

    def force_remap_class_id(self) -> int:
        """返回强制映射的项目类别 ID；-1 表示不使用强制映射。"""
        return self.cmb_force_remap.currentData()


class HybridLabelMainWindow(QMainWindow):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.setWindowTitle("混合标注工具 - YOLO")
        self.resize(1540, 920)

        self.images_dir: str = ""
        self.labels_dir: str = ""
        self.classes_path: str = ""
        self.class_names: List[str] = []
        self.image_states: List[ImageState] = []
        self.index_by_image: Dict[str, int] = {}
        self.filtered_indices: List[int] = []
        self.current_index: int = -1
        self.name_prefix_filter_key: Optional[str] = None

        self.model_path: str = args.model or ""
        self.loaded_model_paths: List[str] = [self.model_path] if self.model_path else []
        self.device: str = args.device
        self.prelabel_conf: float = 0.25
        self.prelabel_iou: float = 0.7
        self.worker: Optional[PrelabelWorker] = None
        self.ui_updating: bool = False
        self.default_class_id: int = 0
        self.model_scopes_by_path: Dict[str, Set[int]] = {}
        self.class_model_bindings: Dict[int, str] = {}
        self.model_force_class_by_path: Dict[str, int] = {}  # 强制映射：模型路径 → 项目类别 ID（-1=不使用）
        self.model_class_remap_by_path: Dict[str, Dict[int, int]] = {}  # 精确逐类映射
        self.active_job_scope: Optional[Set[int]] = None

        self.prelabel_selected_class_ids: Optional[Set[int]] = None
        self.prelabel_missing_only: bool = False
        self.prelabel_job_queue: List[dict] = []
        self.prelabel_batch_mode: bool = False
        self.prelabel_batch_title: str = ""
        self.prelabel_batch_success: int = 0
        self.prelabel_batch_failed: int = 0

        self.auto_save_enabled: bool = True
        self.max_undo_steps: int = 50
        self.undo_stacks_by_path: Dict[str, List[List[AnnotationBox]]] = {}
        self.last_boxes_by_path: Dict[str, List[AnnotationBox]] = {}
        self._auto_save_pending_index: Optional[int] = None
        self._auto_save_timer = QTimer(self)
        self._auto_save_timer.setSingleShot(True)
        self._auto_save_timer.setInterval(300)
        self._auto_save_timer.timeout.connect(self._flush_auto_save)

        self._build_ui()

    def _build_ui(self):
        toolbar = QToolBar("主工具栏")
        toolbar.setMovable(False)
        self.addToolBar(toolbar)

        self.act_open_images = QAction("打开图片目录", self)
        self.act_open_images.triggered.connect(self._choose_images_dir)
        toolbar.addAction(self.act_open_images)

        self.act_load_model = QAction("加载模型", self)
        self.act_load_model.triggered.connect(self._choose_model_path)
        toolbar.addAction(self.act_load_model)

        self.act_set_labels_dir = QAction("设置标签目录", self)
        self.act_set_labels_dir.triggered.connect(self._choose_labels_dir)
        toolbar.addAction(self.act_set_labels_dir)

        toolbar.addSeparator()

        self.act_prelabel_current = QAction("预标当前图片", self)
        self.act_prelabel_current.setShortcut(QKeySequence(Qt.Key_Space))
        self.act_prelabel_current.triggered.connect(self._prelabel_current)
        toolbar.addAction(self.act_prelabel_current)

        self.act_prelabel_all = QAction("批量预标（全部）", self)
        self.act_prelabel_all.triggered.connect(self._prelabel_all)
        toolbar.addAction(self.act_prelabel_all)

        self.act_prelabel_unlabeled = QAction("批量预标（仅未标注）", self)
        self.act_prelabel_unlabeled.triggered.connect(self._prelabel_unlabeled)
        toolbar.addAction(self.act_prelabel_unlabeled)

        self.act_stop_prelabel = QAction("停止批量任务", self)
        self.act_stop_prelabel.triggered.connect(self._stop_prelabel)
        self.act_stop_prelabel.setEnabled(False)
        toolbar.addAction(self.act_stop_prelabel)

        toolbar.addSeparator()

        self.act_save_current = QAction("保存当前", self)
        self.act_save_current.setShortcut(QKeySequence.Save)
        self.act_save_current.triggered.connect(self.save_current)
        toolbar.addAction(self.act_save_current)

        self.act_save_all = QAction("保存全部", self)
        self.act_save_all.triggered.connect(self.save_all)
        toolbar.addAction(self.act_save_all)

        self.act_export_dataset = QAction("划分数据集+YAML", self)
        self.act_export_dataset.triggered.connect(self._split_dataset_and_export_yaml)
        toolbar.addAction(self.act_export_dataset)

        root = QWidget(self)
        self.setCentralWidget(root)
        root_layout = QHBoxLayout(root)
        root_layout.setContentsMargins(8, 8, 8, 8)

        splitter = QSplitter(Qt.Horizontal)
        root_layout.addWidget(splitter)

        left = QFrame()
        left.setFrameShape(QFrame.StyledPanel)
        left_layout = QVBoxLayout(left)
        self.lbl_project = QLabel("项目：-")
        self.lbl_labels_dir = QLabel("标签目录：-")
        self.chk_unlabeled = QCheckBox("仅显示未标注")
        self.chk_unlabeled.toggled.connect(self.refresh_file_list)
        self.cmb_class_filter = QComboBox()
        self.cmb_class_filter.addItem("全部类别", -1)
        self.cmb_class_filter.currentIndexChanged.connect(self.refresh_file_list)
        self.btn_set_name_prefix_filter = QPushButton("按当前图名前缀筛选")
        self.btn_set_name_prefix_filter.clicked.connect(self._set_name_prefix_filter_from_current)
        self.btn_clear_name_prefix_filter = QPushButton("清除名前筛选")
        self.btn_clear_name_prefix_filter.clicked.connect(self._clear_name_prefix_filter)
        self.btn_prelabel_name_prefix = QPushButton("按名前缀批量预标")
        self.btn_prelabel_name_prefix.clicked.connect(self._prelabel_by_name_prefix)
        self.lbl_name_prefix_filter = QLabel("名前筛选：无")
        self.list_images = QListWidget()
        self.list_images.currentRowChanged.connect(self._on_list_row_changed)
        self.list_images.setContextMenuPolicy(Qt.CustomContextMenu)
        self.list_images.customContextMenuRequested.connect(self._on_image_list_context_menu)
        self.lbl_count = QLabel("0 张图片")
        left_layout.addWidget(self.lbl_project)
        left_layout.addWidget(self.lbl_labels_dir)
        left_layout.addWidget(self.chk_unlabeled)
        left_layout.addWidget(QLabel("按类别筛选"))
        left_layout.addWidget(self.cmb_class_filter)
        name_filter_row = QHBoxLayout()
        name_filter_row.addWidget(self.btn_set_name_prefix_filter)
        name_filter_row.addWidget(self.btn_clear_name_prefix_filter)
        left_layout.addLayout(name_filter_row)
        left_layout.addWidget(self.btn_prelabel_name_prefix)
        left_layout.addWidget(self.lbl_name_prefix_filter)
        left_layout.addWidget(self.list_images, 1)
        left_layout.addWidget(self.lbl_count)
        splitter.addWidget(left)

        center = QFrame()
        center.setFrameShape(QFrame.StyledPanel)
        center_layout = QVBoxLayout(center)
        self.canvas = AnnotationCanvas()
        self.canvas.selection_changed.connect(self._on_canvas_selection_changed)
        self.canvas.boxes_changed.connect(self._on_canvas_boxes_changed)
        self.act_canvas_prev = QAction(self.canvas)
        self.act_canvas_prev.setShortcut(QKeySequence(Qt.Key_Left))
        self.act_canvas_prev.setShortcutContext(Qt.WidgetShortcut)
        self.act_canvas_prev.triggered.connect(lambda: self._goto_relative(-1))
        self.canvas.addAction(self.act_canvas_prev)

        self.act_canvas_next = QAction(self.canvas)
        self.act_canvas_next.setShortcut(QKeySequence(Qt.Key_Right))
        self.act_canvas_next.setShortcutContext(Qt.WidgetShortcut)
        self.act_canvas_next.triggered.connect(lambda: self._goto_relative(1))
        self.canvas.addAction(self.act_canvas_next)
        self.log_view = QTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumHeight(170)
        center_layout.addWidget(self.canvas, 1)
        center_layout.addWidget(QLabel("日志"))
        center_layout.addWidget(self.log_view)
        splitter.addWidget(center)

        right = QFrame()
        right.setFrameShape(QFrame.StyledPanel)
        right_layout = QVBoxLayout(right)

        grp_selected = QGroupBox("当前选中框")
        sel_layout = QVBoxLayout(grp_selected)
        self.cmb_class = QComboBox()
        self.cmb_class.currentIndexChanged.connect(self._on_selected_class_changed)
        self.btn_add_class = QPushButton("新增类别")
        self.btn_add_class.clicked.connect(self._add_class)
        self.btn_bind_model_for_class = QPushButton("为当前类别绑定模型")
        self.btn_bind_model_for_class.clicked.connect(self._bind_model_for_selected_class)
        self.lbl_conf = QLabel("置信度：-")
        self.lbl_coords = QLabel("坐标 XYXY：-")
        sel_layout.addWidget(QLabel("类别"))
        sel_layout.addWidget(self.cmb_class)
        sel_layout.addWidget(self.btn_add_class)
        sel_layout.addWidget(self.btn_bind_model_for_class)
        sel_layout.addWidget(self.lbl_conf)
        sel_layout.addWidget(self.lbl_coords)

        grp_prelabel = QGroupBox("预标注参数")
        pred_layout = QVBoxLayout(grp_prelabel)
        self.spin_conf = QDoubleSpinBox()
        self.spin_conf.setRange(0.0, 1.0)
        self.spin_conf.setSingleStep(0.01)
        self.spin_conf.setValue(self.prelabel_conf)
        self.spin_conf.valueChanged.connect(lambda v: setattr(self, "prelabel_conf", float(v)))

        self.spin_iou = QDoubleSpinBox()
        self.spin_iou.setRange(0.0, 1.0)
        self.spin_iou.setSingleStep(0.01)
        self.spin_iou.setValue(self.prelabel_iou)
        self.spin_iou.valueChanged.connect(lambda v: setattr(self, "prelabel_iou", float(v)))

        self.btn_bulk_remove_class = QPushButton("批量删除某类别框")
        self.btn_bulk_remove_class.clicked.connect(self._bulk_remove_class_boxes)
        self.btn_bulk_replace_class_filtered = QPushButton("当前筛选仅保留某类")
        self.btn_bulk_replace_class_filtered.clicked.connect(self._bulk_keep_only_class_in_filtered)
        self.btn_prune_empty = QPushButton("剔除空标注样本")
        self.btn_prune_empty.clicked.connect(self._prune_empty_samples)
        self.btn_remap_class_ids = QPushButton("类别索引重映射")
        self.btn_remap_class_ids.clicked.connect(self._bulk_remap_class_ids)
        self.btn_configure_class_remap = QPushButton("配置模型类别映射")
        self.btn_configure_class_remap.setToolTip("当模型类别与项目类别名称/顺序不一致时，在此配置逐类对应关系")
        self.btn_configure_class_remap.clicked.connect(self._configure_model_class_remap)
        self.chk_auto_save = QCheckBox("自动保存（人工/模型）")
        self.chk_auto_save.setChecked(True)
        self.chk_auto_save.toggled.connect(lambda v: setattr(self, "auto_save_enabled", bool(v)))
        self.lbl_model = QLabel("模型：-")
        self.lbl_model_scope = QLabel("模型类别：-")
        self.lbl_device = QLabel(f"设备：{self.device}")
        pred_layout.addWidget(QLabel("置信度阈值"))
        pred_layout.addWidget(self.spin_conf)
        pred_layout.addWidget(QLabel("IoU 阈值"))
        pred_layout.addWidget(self.spin_iou)
        pred_layout.addWidget(self.btn_bulk_remove_class)
        pred_layout.addWidget(self.btn_bulk_replace_class_filtered)
        pred_layout.addWidget(self.btn_prune_empty)
        pred_layout.addWidget(self.btn_remap_class_ids)
        pred_layout.addWidget(self.btn_configure_class_remap)
        pred_layout.addWidget(self.chk_auto_save)
        pred_layout.addWidget(self.lbl_model)
        pred_layout.addWidget(self.lbl_model_scope)
        pred_layout.addWidget(self.lbl_device)

        right_layout.addWidget(grp_selected)
        right_layout.addWidget(grp_prelabel)
        right_layout.addStretch(1)
        splitter.addWidget(right)

        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setStretchFactor(2, 0)
        splitter.setSizes([300, 940, 300])

        status = QStatusBar(self)
        self.setStatusBar(status)
        self.status_file = QLabel("文件：-")
        self.status_progress = QProgressBar()
        self.status_progress.setMinimum(0)
        self.status_progress.setMaximum(1)
        self.status_progress.setValue(0)
        self.status_progress.setFixedWidth(260)
        self.status_model_label = QLabel("当前模型：")
        self.cmb_model_select = QComboBox()
        self.cmb_model_select.setMinimumWidth(180)
        self.cmb_model_select.setMaximumWidth(340)
        self.cmb_model_select.setToolTip("切换预标注模型（右键可加载新模型）")
        self.cmb_model_select.addItem("（未加载）")
        self.cmb_model_select.setEnabled(False)
        self.cmb_model_select.currentIndexChanged.connect(self._on_model_select_changed)
        status.addWidget(self.status_file, 1)
        status.addPermanentWidget(self.status_model_label)
        status.addPermanentWidget(self.cmb_model_select)
        status.addPermanentWidget(self.status_progress)

        self._update_model_status()
        self._enable_actions(False)

    def initialize_from_args(self) -> bool:
        images_dir = os.path.abspath(self.args.images_dir)
        labels_dir = ""
        if self.args.labels_dir:
            labels_dir = os.path.abspath(self.args.labels_dir)
            if not os.path.isdir(labels_dir):
                self._error_box(f"标签目录不存在：\n{labels_dir}")
                return False
        else:
            labels_dir = self._prompt_labels_dir(
                initial_dir=self.labels_dir or os.path.abspath(os.path.join(images_dir, "..")),
                title="请选择标签目录",
            )
            if not labels_dir:
                self._error_box("未选择标签目录，无法加载项目。")
                return False
        classes_path = (
            os.path.abspath(self.args.classes)
            if self.args.classes
            else os.path.abspath(os.path.join(images_dir, "..", "classes.txt"))
        )
        ok = self.load_project(images_dir, labels_dir, classes_path)
        if ok:
            self.log(f"就绪。图片数={len(self.image_states)} 标签目录={self.labels_dir}")
        return ok

    def log(self, msg: str):
        ts = time.strftime("%H:%M:%S")
        self.log_view.append(f"[{ts}] {msg}")

    def warn(self, msg: str):
        self.log(f"警告：{msg}")

    def _update_model_status(self):
        if self.model_path:
            scope = sorted(self.model_scopes_by_path.get(self.model_path, set(range(len(self.class_names)))))
            scope_names = [self.class_names[c] for c in scope if 0 <= c < len(self.class_names)]
            scope_text = "、".join(scope_names) if scope_names else "无"
            force_cls = self.model_force_class_by_path.get(self.model_path, -1)
            if force_cls >= 0 and 0 <= force_cls < len(self.class_names):
                scope_text += f"  【强制→{self.class_names[force_cls]}】"
            elif self.model_class_remap_by_path.get(self.model_path):
                n = len(self.model_class_remap_by_path[self.model_path])
                scope_text += f"  【精确映射 {n} 类】"
            model_text = self.model_path
        else:
            scope_text = "-"
            model_text = "-"
        self.lbl_model.setText(f"模型：{model_text}")
        self.lbl_model_scope.setText(f"模型类别：{scope_text}")

        # 同步状态栏模型下拉框
        self.cmb_model_select.blockSignals(True)
        self.cmb_model_select.clear()
        if self.loaded_model_paths:
            for p in self.loaded_model_paths:
                self.cmb_model_select.addItem(os.path.basename(p), p)
            cur_idx = self.loaded_model_paths.index(self.model_path) if self.model_path in self.loaded_model_paths else 0
            self.cmb_model_select.setCurrentIndex(cur_idx)
            self.cmb_model_select.setEnabled(len(self.loaded_model_paths) > 1)
        else:
            self.cmb_model_select.addItem("（未加载）")
            self.cmb_model_select.setEnabled(False)
        self.cmb_model_select.blockSignals(False)

    @staticmethod
    def _get_model_class_names(model_path: str) -> Optional[List[str]]:
        """尝试从 .pt 文件读取模型自带的类别名称列表。"""
        try:
            from ultralytics import YOLO
            model = YOLO(model_path)
            names = getattr(model, "names", None)
            if names:
                return [names[i] for i in range(len(names))]
        except Exception:
            pass
        return None

    def _configure_model_class_remap(self):
        if not self.model_path or not os.path.exists(self.model_path):
            self.warn("请先加载模型。")
            return
        if not self.class_names:
            self.warn("请先加载项目。")
            return

        # 先尝试自动读取，失败则让用户手动输入
        model_names = self._get_model_class_names(self.model_path)
        if model_names is None:
            text, ok = QInputDialog.getText(
                self,
                "输入模型类别名称",
                "无法自动读取模型类别，请按 class_id 顺序输入类别名（用逗号分隔）：\n"
                "例如：baffle,hat,clothes,glove,vest",
            )
            if not ok or not text.strip():
                return
            model_names = [n.strip() for n in text.split(",") if n.strip()]
            if not model_names:
                self.warn("类别名称不能为空。")
                return

        current_remap = self.model_class_remap_by_path.get(self.model_path, {})
        dlg = ModelClassRemapDialog(self, model_names, self.class_names, current_remap)
        if dlg.exec_() != QDialog.Accepted:
            return

        remap = dlg.get_remap()
        if remap:
            self.model_class_remap_by_path[self.model_path] = remap
            readable = {model_names[k]: self.class_names[v] for k, v in remap.items()
                        if 0 <= k < len(model_names) and 0 <= v < len(self.class_names)}
            self.log(f"精确类别映射已保存：{readable}")
        else:
            self.model_class_remap_by_path.pop(self.model_path, None)
            self.log("精确类别映射已清除（将使用原始 class_id）。")
        self._update_model_status()

    def _on_model_select_changed(self, index: int):
        if index < 0 or index >= len(self.loaded_model_paths):
            return
        new_path = self.loaded_model_paths[index]
        if new_path == self.model_path:
            return
        self.model_path = new_path
        self._update_model_status()
        scope = self.model_scopes_by_path.get(self.model_path, set(range(len(self.class_names))))
        scope_names = [self.class_names[c] for c in sorted(scope) if 0 <= c < len(self.class_names)]
        self.log(
            f"已切换模型：{self.model_path}，处理类别={scope_names}"
        )

    def _enable_actions(self, enabled: bool):
        self.act_prelabel_current.setEnabled(enabled)
        self.act_prelabel_all.setEnabled(enabled)
        self.act_prelabel_unlabeled.setEnabled(enabled)
        self.act_save_current.setEnabled(enabled)
        self.act_save_all.setEnabled(enabled)
        self.act_export_dataset.setEnabled(enabled)
        self.act_set_labels_dir.setEnabled(enabled)
        self.btn_add_class.setEnabled(enabled)
        self.btn_bind_model_for_class.setEnabled(enabled)
        self.btn_bulk_remove_class.setEnabled(enabled)
        self.btn_bulk_replace_class_filtered.setEnabled(enabled)
        self.btn_prune_empty.setEnabled(enabled)
        self.btn_remap_class_ids.setEnabled(enabled)
        self.btn_configure_class_remap.setEnabled(enabled)
        self.chk_auto_save.setEnabled(enabled)
        self.cmb_class_filter.setEnabled(enabled)
        self.btn_set_name_prefix_filter.setEnabled(enabled)
        self.btn_clear_name_prefix_filter.setEnabled(enabled)
        self.btn_prelabel_name_prefix.setEnabled(enabled)

    def _error_box(self, msg: str):
        QMessageBox.warning(self, "错误", msg)

    def _choose_images_dir(self):
        path = QFileDialog.getExistingDirectory(self, "选择图片目录", self.images_dir or os.getcwd())
        if not path:
            return
        labels_dir = self._prompt_labels_dir(
            initial_dir=self.labels_dir or os.path.abspath(os.path.join(path, "..")),
            title="请选择标签目录",
        )
        if not labels_dir:
            self.warn("未选择标签目录，本次不加载项目。")
            return
        self.load_project(path, labels_dir, os.path.join(path, "..", "classes.txt"))

    def _prompt_labels_dir(self, initial_dir: str, title: str) -> str:
        path = QFileDialog.getExistingDirectory(self, title, initial_dir or os.getcwd())
        if not path:
            return ""
        return os.path.abspath(path)

    def _choose_labels_dir(self):
        if not self.image_states:
            self.warn("请先加载图片项目，再设置标签目录。")
            return
        path = QFileDialog.getExistingDirectory(self, "选择标签保存目录", self.labels_dir or os.getcwd())
        if not path:
            return
        self._set_labels_dir(path)

    def _set_labels_dir(self, labels_dir: str):
        labels_dir = os.path.abspath(labels_dir)
        self.labels_dir = labels_dir
        self.lbl_labels_dir.setText(f"标签目录：{self.labels_dir}")
        for state in self.image_states:
            stem = os.path.splitext(os.path.basename(state.image_path))[0]
            state.label_path = os.path.join(self.labels_dir, f"{stem}.txt")
            state.has_label_file = os.path.exists(state.label_path)
            if not state.dirty:
                state.boxes = []
            self._mark_last_snapshot(state)
        self.refresh_file_list()
        if self.current_index >= 0 and self.current_index < len(self.image_states):
            self._load_boxes_for_state(self.image_states[self.current_index], force=True)
            self._reload_current_canvas()
        self.log(f"标签目录已切换：{self.labels_dir}")

    def _load_boxes_for_state(self, state: ImageState, force: bool = False):
        if state.dirty and not force:
            return
        if not state.has_label_file:
            if force:
                state.boxes = []
                self._mark_last_snapshot(state)
            return
        size = read_image_size(state.image_path)
        if size is None:
            self.warn(f"跳过不可读取图片：{state.image_path}")
            if force:
                state.boxes = []
                self._mark_last_snapshot(state)
            return
        iw, ih = size
        boxes = load_yolo_labels(state.label_path, iw, ih, len(self.class_names), self.warn)
        for b in boxes:
            b.source = "manual"
            b.conf = None
        state.boxes = boxes
        self._mark_last_snapshot(state)

    def _reload_current_canvas(self):
        state = self._current_state()
        if state is None:
            return
        image = QImage(state.image_path)
        if image.isNull():
            self._error_box(f"读取图片失败：\n{state.image_path}")
            return
        self.canvas.set_image_and_boxes(image, state.image_path, state.boxes)
        self.status_file.setText(f"文件：{os.path.basename(state.image_path)}")
        self._on_canvas_selection_changed(None)

    @staticmethod
    def _clone_boxes(boxes: List[AnnotationBox]) -> List[AnnotationBox]:
        return [
            AnnotationBox(
                class_id=int(b.class_id),
                x1=float(b.x1),
                y1=float(b.y1),
                x2=float(b.x2),
                y2=float(b.y2),
                conf=(None if b.conf is None else float(b.conf)),
                source=str(b.source),
            )
            for b in boxes
        ]

    @staticmethod
    def _boxes_signature(boxes: List[AnnotationBox]):
        return [b.key() for b in boxes]

    def _mark_last_snapshot(self, state: ImageState):
        self.last_boxes_by_path[state.image_path] = self._clone_boxes(state.boxes)

    def _push_undo_snapshot(self, state: ImageState, snapshot: Optional[List[AnnotationBox]] = None):
        path = state.image_path
        snap = self._clone_boxes(snapshot if snapshot is not None else state.boxes)
        stack = self.undo_stacks_by_path.setdefault(path, [])
        if stack and self._boxes_signature(stack[-1]) == self._boxes_signature(snap):
            return
        stack.append(snap)
        if len(stack) > self.max_undo_steps:
            del stack[0]

    def _record_undo_from_last(self, state: ImageState):
        path = state.image_path
        prev = self.last_boxes_by_path.get(path)
        cur = self._clone_boxes(state.boxes)
        if prev is None:
            self.last_boxes_by_path[path] = cur
            return
        if self._boxes_signature(prev) != self._boxes_signature(cur):
            self._push_undo_snapshot(state, prev)
            self.last_boxes_by_path[path] = cur

    def _undo_current(self):
        state = self._current_state()
        if state is None:
            return
        path = state.image_path
        stack = self.undo_stacks_by_path.get(path, [])
        if not stack:
            self.statusBar().showMessage("没有可撤回的操作。", 1200)
            return
        prev = stack.pop()
        state.boxes = self._clone_boxes(prev)
        state.dirty = True
        self._mark_last_snapshot(state)
        self._reload_current_canvas()
        self.refresh_file_list()
        self._schedule_auto_save(self.current_index)
        self.statusBar().showMessage("已撤回上一步。", 1200)

    @staticmethod
    def _boxes_iou(a: AnnotationBox, b: AnnotationBox) -> float:
        ax1, ay1, ax2, ay2 = float(a.x1), float(a.y1), float(a.x2), float(a.y2)
        bx1, by1, bx2, by2 = float(b.x1), float(b.y1), float(b.x2), float(b.y2)
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
        inter = iw * ih
        if inter <= 0:
            return 0.0
        area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
        area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
        union = area_a + area_b - inter
        if union <= 0:
            return 0.0
        return inter / union

    def _merge_boxes_without_duplicates(
        self,
        existing_boxes: List[AnnotationBox],
        candidate_boxes: List[AnnotationBox],
        iou_thr: float = 0.75,
    ) -> List[AnnotationBox]:
        merged = list(existing_boxes)
        for cand in candidate_boxes:
            cand_cls = int(cand.class_id)
            duplicated = False
            for ex in merged:
                if int(ex.class_id) != cand_cls:
                    continue
                if self._boxes_iou(ex, cand) >= iou_thr:
                    duplicated = True
                    break
            if not duplicated:
                merged.append(cand)
        return merged

    def _schedule_auto_save(self, idx: int):
        if not self.auto_save_enabled:
            return
        if idx < 0 or idx >= len(self.image_states):
            return
        self._auto_save_pending_index = idx
        self._auto_save_timer.start()

    def _flush_auto_save(self):
        idx = self._auto_save_pending_index
        self._auto_save_pending_index = None
        if idx is None or idx < 0 or idx >= len(self.image_states):
            return
        state = self.image_states[idx]
        if not state.dirty:
            return
        ok = self._save_state(idx, silent=True, refresh_ui=False)
        if ok:
            self.refresh_file_list()
            self.statusBar().showMessage(f"自动保存：{os.path.basename(state.label_path)}", 1200)

    def _choose_model_path(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择模型文件", self.model_path or os.getcwd(), "模型文件 (*.pt *.onnx);;所有文件 (*.*)"
        )
        if not file_path:
            return
        file_path = os.path.abspath(file_path)

        # 若项目尚未加载，直接记录路径即可
        if not self.class_names:
            self.model_path = file_path
            if file_path not in self.loaded_model_paths:
                self.loaded_model_paths.append(file_path)
            self._update_model_status()
            self.log(f"模型已设置：{self.model_path}（项目未加载，暂不设置类别屏蔽）")
            return

        # ── 读取模型自带类别名称 ──────────────────────────────────────────────
        QApplication.setOverrideCursor(Qt.WaitCursor)
        model_names = self._get_model_class_names(file_path)
        QApplication.restoreOverrideCursor()

        if model_names is None:
            # 自动读取失败 → 让用户手动粘贴类别列表
            text, ok = QInputDialog.getText(
                self,
                "输入模型类别名称",
                "未能自动读取模型类别，请按 class_id 顺序输入类别名（用英文逗号分隔）：\n"
                "例如：baffle,hat,clothes,glove,vest",
            )
            if not ok or not text.strip():
                return
            model_names = [n.strip() for n in text.split(",") if n.strip()]
            if not model_names:
                self.warn("类别名称不能为空。")
                return

        # ── 弹出「模型类别 → 项目类别」映射对话框 ───────────────────────────
        current_remap = self.model_class_remap_by_path.get(file_path)
        dlg = ModelClassRemapDialog(
            self,
            model_names,
            self.class_names,
            current_remap=current_remap,
            auto_match=True,          # 同名自动预填
        )
        dlg.setWindowTitle(f"配置模型类别映射 — {os.path.basename(file_path)}")
        if dlg.exec_() != QDialog.Accepted:
            return

        remap = dlg.get_remap()
        # scope = 映射目标中出现的所有项目类别 ID
        selected: Set[int] = set(remap.values()) if remap else set(range(len(self.class_names)))

        # ── 保存设置 ─────────────────────────────────────────────────────────
        self.model_path = file_path
        if file_path not in self.loaded_model_paths:
            self.loaded_model_paths.append(file_path)
        self.model_scopes_by_path[self.model_path] = selected
        if remap:
            self.model_class_remap_by_path[self.model_path] = remap
            self.model_force_class_by_path.pop(self.model_path, None)  # 精确映射优先，清掉强制映射
        else:
            self.model_class_remap_by_path.pop(self.model_path, None)

        self._update_model_status()
        readable = {
            model_names[k]: self.class_names[v]
            for k, v in remap.items()
            if 0 <= k < len(model_names) and 0 <= v < len(self.class_names)
        } if remap else {}
        self.log(
            f"模型已设置：{self.model_path}\n"
            f"  类别映射：{readable if readable else '（未配置，按原始ID对应）'}"
        )

    def _state_class_ids(self, state: ImageState) -> Set[int]:
        ids: Set[int] = set()
        for box in state.boxes:
            cid = int(box.class_id)
            if 0 <= cid < len(self.class_names):
                ids.add(cid)
        return ids

    def _name_prefix3_key(self, image_path: str) -> str:
        stem = os.path.splitext(os.path.basename(image_path))[0].strip()
        if not stem:
            return ""
        return stem[:3].lower()

    def _set_name_prefix_filter_from_current(self):
        state = self._current_state()
        if state is None:
            self.warn("请先选中一张图片，再使用名前筛选。")
            return
        default_prefix = os.path.splitext(os.path.basename(state.image_path))[0][:3]
        text, ok = QInputDialog.getText(
            self,
            "按名前前缀筛选",
            "请输入文件名前缀（例如 Par）：",
            text=default_prefix,
        )
        if not ok:
            return
        prefix = text.strip()
        if not prefix:
            self.warn("前缀不能为空。")
            return
        self.name_prefix_filter_key = prefix.lower()
        self.lbl_name_prefix_filter.setText(f"名前筛选：{prefix}")
        self.refresh_file_list()

    def _clear_name_prefix_filter(self):
        self.name_prefix_filter_key = None
        self.lbl_name_prefix_filter.setText("名前筛选：无")
        self.refresh_file_list()

    def _collect_indices_by_name_prefix(self, prefix: str) -> List[int]:
        key = prefix.strip().lower()
        if not key:
            return []
        matched: List[int] = []
        for idx, state in enumerate(self.image_states):
            stem = os.path.splitext(os.path.basename(state.image_path))[0].lower()
            if stem.startswith(key):
                matched.append(idx)
        return matched

    def _prelabel_by_name_prefix(self):
        if not self.image_states:
            self.warn("请先加载项目。")
            return
        state = self._current_state()
        default_prefix = ""
        if state is not None:
            stem = os.path.splitext(os.path.basename(state.image_path))[0]
            default_prefix = stem[:4] if len(stem) >= 4 else stem
        text, ok = QInputDialog.getText(
            self,
            "按名前缀批量预标",
            "请输入文件名前缀（例如 Part2 或 Part）：",
            text=default_prefix,
        )
        if not ok:
            return
        prefix = text.strip()
        if not prefix:
            self.warn("前缀不能为空。")
            return

        matched_indices = self._collect_indices_by_name_prefix(prefix)
        if not matched_indices:
            self.warn(f"未找到名前缀为 {prefix} 的图片。")
            return

        reply = QMessageBox.question(
            self,
            "确认批量预标",
            f"将对名前缀为 {prefix} 的 {len(matched_indices)} 张图片执行模型预标。\n是否继续？",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if reply != QMessageBox.Yes:
            return

        self.name_prefix_filter_key = prefix.lower()
        self.lbl_name_prefix_filter.setText(f"名前筛选：{prefix}")
        self.refresh_file_list()

        self.prelabel_batch_mode = False
        self.prelabel_job_queue = []
        self.prelabel_batch_title = ""
        self.prelabel_batch_success = 0
        self.prelabel_batch_failed = 0
        image_paths = [self.image_states[i].image_path for i in matched_indices]
        self._start_prelabel(image_paths, f"批量预标（名前前缀={prefix}）")

    def _refresh_class_filter_items(self):
        old_data = self.cmb_class_filter.currentData()
        counts = [0 for _ in self.class_names]
        for state in self.image_states:
            for cid in self._state_class_ids(state):
                if 0 <= cid < len(counts):
                    counts[cid] += 1

        self.cmb_class_filter.blockSignals(True)
        self.cmb_class_filter.clear()
        self.cmb_class_filter.addItem("全部类别", -1)
        for cid, name in enumerate(self.class_names):
            self.cmb_class_filter.addItem(f"{name} ({counts[cid]})", cid)
        idx = self.cmb_class_filter.findData(old_data if old_data is not None else -1)
        if idx < 0:
            idx = 0
        self.cmb_class_filter.setCurrentIndex(idx)
        self.cmb_class_filter.blockSignals(False)

    def _bind_model_for_selected_class(self):
        if not self.class_names:
            self.warn("请先加载项目。")
            return
        class_id = self.cmb_class.currentIndex()
        if class_id < 0 or class_id >= len(self.class_names):
            self.warn("请先在右侧选择类别。")
            return

        default_path = self.class_model_bindings.get(class_id, self.model_path or os.getcwd())
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            f"为类别 {self.class_names[class_id]} 绑定模型",
            default_path,
            "模型文件 (*.pt *.onnx);;所有文件 (*.*)",
        )
        if not file_path:
            return

        file_path = os.path.abspath(file_path)
        current_scope = self.model_scopes_by_path.get(file_path, set(range(len(self.class_names))))
        dlg = ModelScopeDialog(
            self,
            self.class_names,
            checked_ids=current_scope,
            title=f"设置模型可处理类别（{os.path.basename(file_path)}）",
            show_bind_option=False,
        )
        if dlg.exec_() != QDialog.Accepted:
            return
        selected = set(dlg.selected_class_ids())
        if not selected:
            self.warn("至少选择一个类别。")
            return
        if class_id not in selected:
            self.warn(f"你当前要绑定的是 {self.class_names[class_id]}，请在模型类别里勾选它。")
            return

        self.model_scopes_by_path[file_path] = selected
        self.class_model_bindings[class_id] = file_path
        if self.model_path == file_path:
            self._update_model_status()
        self.log(
            f"类别 {self.class_names[class_id]} 已绑定模型 {file_path}，模型类别="
            f"{[self.class_names[c] for c in sorted(selected) if 0 <= c < len(self.class_names)]}"
        )

    def _is_annotated(self, state: ImageState) -> bool:
        return state.has_label_file or len(state.boxes) > 0

    def _resolve_default_class_id(self) -> int:
        if "hat" in self.class_names:
            return self.class_names.index("hat")
        return 0 if self.class_names else -1

    def _refresh_class_selector(self, keep_selected: bool):
        selected_before = self.cmb_class.currentIndex()
        self.cmb_class.blockSignals(True)
        self.cmb_class.clear()
        self.cmb_class.addItems(self.class_names)
        if keep_selected and 0 <= selected_before < len(self.class_names):
            self.cmb_class.setCurrentIndex(selected_before)
        elif 0 <= self.default_class_id < len(self.class_names):
            self.cmb_class.setCurrentIndex(self.default_class_id)
        self.cmb_class.blockSignals(False)
        self.canvas.set_class_names(self.class_names)
        if 0 <= self.default_class_id < len(self.class_names):
            self.canvas.set_default_class_id(self.default_class_id)

    def _persist_classes_file(self):
        os.makedirs(os.path.dirname(self.classes_path), exist_ok=True)
        with open(self.classes_path, "w", encoding="utf-8") as f:
            f.write("\n".join(self.class_names) + "\n")

    def _add_class(self):
        if not self.class_names or not self.classes_path:
            self.warn("请先加载项目后再新增类别。")
            return
        text, ok = QInputDialog.getText(self, "新增类别", "请输入类别名称：")
        if not ok:
            return
        class_name = text.strip()
        if not class_name:
            self.warn("类别名称不能为空。")
            return

        if class_name in self.class_names:
            idx = self.class_names.index(class_name)
            self.default_class_id = idx
            self.canvas.set_default_class_id(self.default_class_id)
            self.cmb_class.setCurrentIndex(idx)
            self.log(f"类别已存在：{class_name}")
            return

        self.class_names.append(class_name)
        self.default_class_id = self.class_names.index("hat") if "hat" in self.class_names else (len(self.class_names) - 1)
        self._refresh_class_selector(keep_selected=False)
        self._refresh_class_filter_items()
        self._update_model_status()
        try:
            self._persist_classes_file()
            self.log(f"新增类别成功：{class_name}（共 {len(self.class_names)} 类）")
        except Exception as exc:
            self.warn(f"新增类别已生效，但写入 classes.txt 失败：{exc}")

    def _bulk_remove_class_boxes(self):
        if self.worker is not None:
            self.warn("批量预标注运行中，暂不能批量删除类别框。")
            return
        if not self.image_states or not self.class_names:
            self.warn("请先加载项目。")
            return

        class_name, ok = QInputDialog.getItem(
            self,
            "批量删除类别框",
            "选择要删除的类别：",
            self.class_names,
            0,
            False,
        )
        if not ok or not class_name:
            return

        target_class_id = self.class_names.index(class_name)
        selected_class_id = self.cmb_class_filter.currentData()
        try:
            selected_class_id = int(selected_class_id)
        except (TypeError, ValueError):
            selected_class_id = -1

        has_active_filter = (
            self.chk_unlabeled.isChecked()
            or selected_class_id >= 0
            or self.name_prefix_filter_key is not None
        )
        if has_active_filter and 0 < len(self.filtered_indices) < len(self.image_states):
            scope_choice, ok = QInputDialog.getItem(
                self,
                "删除范围",
                "请选择删除范围：",
                ["仅当前筛选结果（推荐）", "全部图片"],
                0,
                False,
            )
            if not ok:
                return
            target_indices = (
                list(self.filtered_indices)
                if scope_choice.startswith("仅当前筛选结果")
                else list(range(len(self.image_states)))
            )
        else:
            target_indices = list(range(len(self.image_states)))
        if not target_indices:
            self.warn("当前列表没有可处理的图片。")
            return

        reply = QMessageBox.question(
            self,
            "确认批量删除",
            f"将从 {len(target_indices)} 张图片中删除类别 “{class_name}” 的标注框。\n是否继续？",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if reply != QMessageBox.Yes:
            return

        changed_images = 0
        removed_boxes = 0
        for idx in target_indices:
            if idx < 0 or idx >= len(self.image_states):
                continue
            state = self.image_states[idx]
            self._load_boxes_for_state(state)
            if not state.boxes:
                continue
            before = len(state.boxes)
            kept = [b for b in state.boxes if int(b.class_id) != target_class_id]
            removed = before - len(kept)
            if removed > 0:
                state.boxes = kept
                state.dirty = True
                self._mark_last_snapshot(state)
                changed_images += 1
                removed_boxes += removed

        if self.current_index >= 0 and self.current_index < len(self.image_states):
            self._reload_current_canvas()
        self.refresh_file_list()
        self.log(
            f"批量删除完成：类别={class_name}(id={target_class_id})，"
            f"影响图片={changed_images}，删除框={removed_boxes}。"
        )

    def _bulk_keep_only_class_in_filtered(self):
        if self.worker is not None:
            self.warn("批量预标注运行中，暂不能批量删类。")
            return
        if not self.image_states or not self.class_names:
            self.warn("请先加载项目。")
            return
        if not self.filtered_indices:
            self.warn("当前筛选结果为空，无法批量处理。")
            return

        keep_class_name, ok = QInputDialog.getItem(
            self,
            "当前筛选仅保留某类",
            "保留这个类别（其余全部删除）：",
            self.class_names,
            0,
            False,
        )
        if not ok or not keep_class_name:
            return
        keep_id = self.class_names.index(keep_class_name)

        reply = QMessageBox.question(
            self,
            "确认批量删类",
            f"将在当前筛选结果 {len(self.filtered_indices)} 张图片中，仅保留 {keep_class_name}，删除其它所有类别框。\n是否继续？",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if reply != QMessageBox.Yes:
            return

        changed_images = 0
        removed_boxes = 0
        for idx in self.filtered_indices:
            if idx < 0 or idx >= len(self.image_states):
                continue
            state = self.image_states[idx]
            self._load_boxes_for_state(state)
            before = len(state.boxes)
            kept = [b for b in state.boxes if int(b.class_id) == keep_id]
            removed = before - len(kept)
            if removed > 0:
                state.boxes = kept
                state.dirty = True
                self._mark_last_snapshot(state)
                changed_images += 1
                removed_boxes += removed

        if self.current_index >= 0 and self.current_index < len(self.image_states):
            self._reload_current_canvas()
        self.refresh_file_list()
        self.log(
            f"当前筛选删类完成：保留={keep_class_name}，影响图片={changed_images}，删除框={removed_boxes}。"
        )

    def _prune_empty_samples(self):
        if self.worker is not None:
            self.warn("批量预标注运行中，暂不能剔除空标注样本。")
            return
        if not self.image_states:
            self.warn("请先加载项目。")
            return

        target_indices: List[int] = []
        for idx, state in enumerate(self.image_states):
            self._load_boxes_for_state(state)
            if len(state.boxes) == 0:
                target_indices.append(idx)

        if not target_indices:
            self.log("未发现空标注样本。")
            return

        reply = QMessageBox.question(
            self,
            "确认剔除空标注样本",
            f"检测到 {len(target_indices)} 张无框图片。\n"
            "将把图片移到 bad_images\\empty，标签移到 bad_labels\\empty。\n是否继续？",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if reply != QMessageBox.Yes:
            return

        bad_image_dir = os.path.join(self.images_dir, "bad_images", "empty")
        bad_label_dir = os.path.join(self.labels_dir, "bad_labels", "empty")
        os.makedirs(bad_image_dir, exist_ok=True)
        os.makedirs(bad_label_dir, exist_ok=True)

        removed_count = 0
        moved_label_count = 0
        failed_count = 0

        for n, idx in enumerate(sorted(target_indices, reverse=True), start=1):
            if idx < 0 or idx >= len(self.image_states):
                continue
            state = self.image_states[idx]
            try:
                if os.path.exists(state.image_path):
                    dst_image = self._unique_dest_path(bad_image_dir, os.path.basename(state.image_path))
                    shutil.move(state.image_path, dst_image)

                if os.path.exists(state.label_path):
                    dst_label = self._unique_dest_path(bad_label_dir, os.path.basename(state.label_path))
                    shutil.move(state.label_path, dst_label)
                    moved_label_count += 1

                if self.current_index == idx:
                    self.current_index = -1
                elif self.current_index > idx:
                    self.current_index -= 1

                self.undo_stacks_by_path.pop(state.image_path, None)
                self.last_boxes_by_path.pop(state.image_path, None)
                del self.image_states[idx]
                removed_count += 1
            except Exception as exc:
                failed_count += 1
                self.warn(f"剔除失败：{os.path.basename(state.image_path)}，错误：{exc}")

            if n % 50 == 0:
                QApplication.processEvents()

        self.index_by_image = {s.image_path: i for i, s in enumerate(self.image_states)}
        if not self.image_states:
            self.current_index = -1
            self.canvas.set_image_and_boxes(QImage(), "", [])
            self.status_file.setText("文件：-")
        self.refresh_file_list()
        self.log(
            f"空标注样本剔除完成：图片={removed_count}，标签={moved_label_count}，失败={failed_count}。"
        )

    def _bulk_remap_class_ids(self):
        if self.worker is not None:
            self.warn("批量预标注运行中，暂不能做类别索引重映射。")
            return
        if not self.image_states:
            self.warn("请先加载项目。")
            return

        suggested_new_labels = (
            os.path.join(self.labels_dir, "mapped_labels") if self.labels_dir else os.path.abspath("mapped_labels")
        )
        dlg = ClassRemapDialog(
            self,
            old_labels_dir=self.labels_dir,
            new_labels_dir=suggested_new_labels,
            old_classes_path=self.classes_path,
            new_classes_path=self.classes_path,
        )
        if dlg.exec_() != QDialog.Accepted:
            return

        old_labels_dir, new_labels_dir, old_classes_path, new_classes_path = dlg.values()
        if not old_labels_dir or not os.path.isdir(old_labels_dir):
            self.warn(f"旧标签目录无效：{old_labels_dir}")
            return
        if not new_labels_dir:
            self.warn("新标签目录不能为空。")
            return
        try:
            old_classes = load_classes(old_classes_path)
            new_classes = load_classes(new_classes_path)
        except Exception as exc:
            self.warn(f"classes 文件读取失败：{exc}")
            return

        os.makedirs(new_labels_dir, exist_ok=True)
        new_name_to_id = {name: i for i, name in enumerate(new_classes)}
        mapping = {old_id: new_name_to_id[name] for old_id, name in enumerate(old_classes) if name in new_name_to_id}
        if not mapping:
            self.warn("旧/新 classes.txt 没有可映射的同名类别。")
            return

        target_indices = list(self.filtered_indices) if self.filtered_indices else list(range(len(self.image_states)))
        if not target_indices:
            self.warn("当前列表没有可处理的图片。")
            return

        confirm = QMessageBox.question(
            self,
            "确认执行重映射",
            f"将处理 {len(target_indices)} 张图片对应的标签文件。\n"
            f"旧标签目录：{old_labels_dir}\n新标签目录：{new_labels_dir}\n"
            f"映射规则（按同名类别自动匹配）：{mapping}\n"
            f"未映射旧类别会被丢弃。\n\n是否继续？",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if confirm != QMessageBox.Yes:
            return

        changed_files = 0
        overwritten_empty = 0
        changed_boxes = 0
        dropped_boxes = 0
        bad_lines = 0

        for idx in target_indices:
            if idx < 0 or idx >= len(self.image_states):
                continue
            state = self.image_states[idx]
            stem = os.path.splitext(os.path.basename(state.image_path))[0]
            old_label_path = os.path.join(old_labels_dir, f"{stem}.txt")
            new_label_path = os.path.join(new_labels_dir, f"{stem}.txt")
            if not os.path.exists(old_label_path):
                try:
                    with open(new_label_path, "w", encoding="utf-8") as f:
                        f.write("")
                    overwritten_empty += 1
                except Exception as exc:
                    self.warn(f"写空标签失败：{new_label_path}，错误：{exc}")
                continue

            try:
                with open(old_label_path, "r", encoding="utf-8") as f:
                    raw_lines = f.readlines()
            except Exception as exc:
                self.warn(f"读取标签失败：{old_label_path}，错误：{exc}")
                continue

            out_lines: List[str] = []
            file_changed = False
            for raw in raw_lines:
                line = raw.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) < 5:
                    bad_lines += 1
                    dropped_boxes += 1
                    continue
                try:
                    old_id = int(float(parts[0]))
                except ValueError:
                    bad_lines += 1
                    dropped_boxes += 1
                    continue

                if old_id in mapping:
                    new_id = mapping[old_id]
                    if new_id != old_id:
                        file_changed = True
                    parts[0] = str(new_id)
                    out_lines.append(" ".join(parts))
                    changed_boxes += 1
                else:
                    file_changed = True
                    dropped_boxes += 1

            try:
                with open(new_label_path, "w", encoding="utf-8") as f:
                    f.write("\n".join(out_lines) + ("\n" if out_lines else ""))
                changed_files += 1
            except Exception as exc:
                self.warn(f"写回标签失败：{new_label_path}，错误：{exc}")
                continue

        self.classes_path = os.path.abspath(new_classes_path)
        self.class_names = new_classes
        self.default_class_id = self._resolve_default_class_id()
        self._refresh_class_selector(keep_selected=False)
        self._set_labels_dir(new_labels_dir)

        max_valid = len(new_classes) - 1
        remain_out_of_range = 0
        sample_msgs: List[str] = []
        for state in self.image_states:
            lp = state.label_path
            if not os.path.exists(lp):
                continue
            try:
                with open(lp, "r", encoding="utf-8") as f:
                    for line_no, raw in enumerate(f, start=1):
                        line = raw.strip()
                        if not line:
                            continue
                        parts = line.split()
                        if len(parts) < 5:
                            continue
                        try:
                            cid = int(float(parts[0]))
                        except ValueError:
                            continue
                        if cid < 0 or cid > max_valid:
                            remain_out_of_range += 1
                            if len(sample_msgs) < 5:
                                sample_msgs.append(f"{lp}:{line_no} -> {cid}")
            except Exception:
                continue

        if self.current_index >= 0 and self.current_index < len(self.image_states):
            self._reload_current_canvas()
        self.refresh_file_list()
        self.log(
            f"重映射完成：文件={changed_files}，映射框={changed_boxes}，"
            f"删除框={dropped_boxes}，异常行={bad_lines}，"
            f"无旧标签已写空={overwritten_empty}。"
        )
        if remain_out_of_range > 0:
            self.warn(
                f"重映射后仍检测到越界索引 {remain_out_of_range} 处（新类最大索引={max_valid}）。"
                + (" 示例：" + " | ".join(sample_msgs) if sample_msgs else "")
            )
        else:
            self.log("重映射校验通过：未发现越界类别索引。")

    def _current_state(self) -> Optional[ImageState]:
        if self.current_index < 0 or self.current_index >= len(self.image_states):
            return None
        return self.image_states[self.current_index]

    def _unique_dest_path(self, folder: str, filename: str) -> str:
        base, ext = os.path.splitext(filename)
        candidate = os.path.join(folder, filename)
        i = 1
        while os.path.exists(candidate):
            candidate = os.path.join(folder, f"{base}_{i}{ext}")
            i += 1
        return candidate

    def _on_image_list_context_menu(self, pos):
        row = self.list_images.indexAt(pos).row()
        if row < 0 or row >= len(self.filtered_indices):
            return
        menu = QMenu(self)
        act_reject = menu.addAction("剔除坏图（移出训练集）")
        chosen = menu.exec_(self.list_images.viewport().mapToGlobal(pos))
        if chosen == act_reject:
            self._reject_image_by_row(row)

    def _reject_image_by_row(self, row: int):
        if self.worker is not None:
            self.warn("批量预标注运行中，暂不能剔除图片。")
            return
        if row < 0 or row >= len(self.filtered_indices):
            return
        idx = self.filtered_indices[row]
        if idx < 0 or idx >= len(self.image_states):
            return
        state = self.image_states[idx]
        file_name = os.path.basename(state.image_path)
        reply = QMessageBox.question(
            self,
            "确认剔除",
            f"确定剔除这张图片吗？\n{file_name}\n\n图片将移动到 bad_images，标签将移动到 bad_labels。",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if reply != QMessageBox.Yes:
            return

        bad_image_dir = os.path.join(self.images_dir, "bad_images")
        bad_label_dir = os.path.join(self.labels_dir, "bad_labels")
        os.makedirs(bad_image_dir, exist_ok=True)
        os.makedirs(bad_label_dir, exist_ok=True)

        try:
            dst_image = self._unique_dest_path(bad_image_dir, os.path.basename(state.image_path))
            shutil.move(state.image_path, dst_image)

            if os.path.exists(state.label_path):
                dst_label = self._unique_dest_path(bad_label_dir, os.path.basename(state.label_path))
                shutil.move(state.label_path, dst_label)

            deleted_current = (self.current_index == idx)
            if self.current_index > idx:
                self.current_index -= 1

            self.undo_stacks_by_path.pop(state.image_path, None)
            self.last_boxes_by_path.pop(state.image_path, None)
            del self.image_states[idx]
            self.index_by_image = {s.image_path: i for i, s in enumerate(self.image_states)}
            if deleted_current:
                self.current_index = min(idx, len(self.image_states) - 1) if self.image_states else -1

            self.refresh_file_list()
            if not self.image_states:
                self.canvas.set_image_and_boxes(QImage(), "", [])
                self.status_file.setText("文件：-")
            else:
                target_row = min(row, self.list_images.count() - 1)
                if target_row >= 0:
                    self.list_images.setCurrentRow(target_row)

            self.log(f"已剔除坏图：{file_name}")
        except Exception as exc:
            self.warn(f"剔除失败：{file_name}，错误：{exc}")

    def load_project(self, images_dir: str, labels_dir: str, classes_path: str) -> bool:
        images_dir = os.path.abspath(images_dir)
        labels_dir = os.path.abspath(labels_dir)
        classes_path = os.path.abspath(classes_path)
        if not os.path.isdir(images_dir):
            self._error_box(f"图片目录不存在：\n{images_dir}")
            return False
        try:
            class_names = load_classes(classes_path)
        except Exception as exc:
            self._error_box(f"加载 classes 失败：\n{exc}")
            return False

        image_paths = [os.path.join(images_dir, n) for n in sorted(os.listdir(images_dir)) if is_image_file(n)]
        if not image_paths:
            self._error_box(f"目录中未找到图片：\n{images_dir}")
            return False

        states: List[ImageState] = []
        for image_path in image_paths:
            size = read_image_size(image_path)
            if size is None:
                self.warn(f"跳过不可读取图片：{image_path}")
                continue
            iw, ih = size
            stem = os.path.splitext(os.path.basename(image_path))[0]
            label_path = os.path.join(labels_dir, f"{stem}.txt")
            has_label_file = os.path.exists(label_path)
            boxes: List[AnnotationBox] = []
            if has_label_file:
                boxes = load_yolo_labels(label_path, iw, ih, len(class_names), self.warn)
                for b in boxes:
                    b.source = "manual"
                    b.conf = None
            states.append(ImageState(image_path=image_path, label_path=label_path, boxes=boxes, has_label_file=has_label_file))

        if not states:
            self._error_box("目录中没有可读取的图片。")
            return False

        self.images_dir, self.labels_dir, self.classes_path = images_dir, labels_dir, classes_path
        self.class_names = class_names
        self.image_states = states
        self.index_by_image = {s.image_path: i for i, s in enumerate(self.image_states)}
        self.undo_stacks_by_path = {s.image_path: [] for s in self.image_states}
        self.last_boxes_by_path = {s.image_path: self._clone_boxes(s.boxes) for s in self.image_states}
        self.current_index = -1
        self.default_class_id = self._resolve_default_class_id()
        self.name_prefix_filter_key = None
        self.lbl_name_prefix_filter.setText("名前筛选：无")

        self._refresh_class_selector(keep_selected=False)
        self._refresh_class_filter_items()
        self.lbl_project.setText(f"项目：{self.images_dir}")
        self.lbl_labels_dir.setText(f"标签目录：{self.labels_dir}")
        self._update_model_status()
        self._enable_actions(True)
        self.refresh_file_list()
        self.log(f"项目加载完成：图片={len(self.image_states)} 类别={len(self.class_names)}")
        return True

    def refresh_file_list(self):
        current = self.current_index
        self.filtered_indices = []
        self._refresh_class_filter_items()
        self.list_images.blockSignals(True)
        self.list_images.clear()

        unlabeled_only = self.chk_unlabeled.isChecked()
        selected_class_id = self.cmb_class_filter.currentData()
        try:
            selected_class_id = int(selected_class_id)
        except (TypeError, ValueError):
            selected_class_id = -1
        for idx, state in enumerate(self.image_states):
            annotated = self._is_annotated(state)
            if unlabeled_only and annotated:
                continue
            if self.name_prefix_filter_key is not None:
                stem = os.path.splitext(os.path.basename(state.image_path))[0].lower()
                if not stem.startswith(self.name_prefix_filter_key):
                    continue
            class_ids = self._state_class_ids(state)
            if selected_class_id >= 0:
                if selected_class_id not in class_ids:
                    continue
            self.filtered_indices.append(idx)
            mark = "[x]" if annotated else "[ ]"
            dirty = "*" if state.dirty else ""
            text = f"{dirty}{mark} {os.path.basename(state.image_path)} ({len(state.boxes)})"
            item = QListWidgetItem(text)
            if state.dirty:
                item.setForeground(QColor(255, 180, 0))
            self.list_images.addItem(item)

        self.list_images.blockSignals(False)
        self.lbl_count.setText(f"显示 {len(self.filtered_indices)} / 总计 {len(self.image_states)}")

        if not self.filtered_indices:
            self.current_index = -1
            self.canvas.set_image_and_boxes(QImage(), "", [])
            self.status_file.setText("文件：-")
            return

        row = 0
        if current >= 0:
            exact_row = -1
            for i, idx in enumerate(self.filtered_indices):
                if idx == current:
                    exact_row = i
                    break
            if exact_row >= 0:
                row = exact_row
            else:
                next_row = -1
                for i, idx in enumerate(self.filtered_indices):
                    if idx > current:
                        next_row = i
                        break
                if next_row >= 0:
                    row = next_row
                else:
                    row = len(self.filtered_indices) - 1
        self.list_images.setCurrentRow(row)

    def _on_list_row_changed(self, row: int):
        if row < 0 or row >= len(self.filtered_indices):
            return
        self._switch_to_index(self.filtered_indices[row])

    def _switch_to_index(self, idx: int):
        if idx < 0 or idx >= len(self.image_states) or idx == self.current_index:
            return
        self._autosave_current_if_dirty()
        self.current_index = idx
        state = self.image_states[idx]
        if state.has_label_file and (not state.boxes) and (not state.dirty):
            self._load_boxes_for_state(state)
        image = QImage(state.image_path)
        if image.isNull():
            self._error_box(f"读取图片失败：\n{state.image_path}")
            return
        self.canvas.set_image_and_boxes(image, state.image_path, state.boxes)
        self.status_file.setText(f"文件：{os.path.basename(state.image_path)}")
        self._on_canvas_selection_changed(None)

    def _autosave_current_if_dirty(self):
        state = self._current_state()
        if state and state.dirty:
            self._save_state(self.current_index, silent=True)

    def _save_state(self, idx: int, silent: bool = False, refresh_ui: bool = True) -> bool:
        if idx < 0 or idx >= len(self.image_states):
            return False
        state = self.image_states[idx]
        size = read_image_size(state.image_path)
        if size is None:
            self.warn(f"无法保存标签，图片不可读取：{state.image_path}")
            return False
        iw, ih = size
        os.makedirs(self.labels_dir, exist_ok=True)

        lines = [line for box in state.boxes if (line := box_to_yolo_line(box, iw, ih)) is not None]
        try:
            with open(state.label_path, "w", encoding="utf-8") as f:
                f.write("\n".join(lines) + ("\n" if lines else ""))
            state.has_label_file = True
            state.dirty = False
            if not silent:
                self.log(f"已保存：{state.label_path}（{len(lines)} 个框）")
            return True
        except Exception as exc:
            self.warn(f"保存失败：{state.label_path}，错误：{exc}")
            return False
        finally:
            if refresh_ui:
                self.refresh_file_list()

    def save_current(self):
        if self.current_index >= 0:
            self._save_state(self.current_index, refresh_ui=True)

    def save_all(self):
        dirty_indices = [i for i, s in enumerate(self.image_states) if s.dirty]
        total = len(dirty_indices)
        if total == 0:
            self.log("没有需要保存的修改。")
            return

        saved = 0
        failed = 0
        self.statusBar().showMessage(f"保存中 0/{total} ...")
        for n, i in enumerate(dirty_indices, start=1):
            if self._save_state(i, silent=True, refresh_ui=False):
                saved += 1
            else:
                failed += 1
            if (n % 20 == 0) or (n == total):
                self.statusBar().showMessage(f"保存中 {n}/{total} ...")
                QApplication.processEvents()

        self.refresh_file_list()
        self.statusBar().showMessage("")
        self.log(f"全部保存完成。成功={saved} 失败={failed} 保存目录={self.labels_dir}")

    def _split_dataset_and_export_yaml(self):
        if self.worker is not None:
            self.warn("批量预标注运行中，暂不能导出数据集。")
            return
        if not self.image_states:
            self.warn("请先加载项目。")
            return
        if not self.class_names:
            self.warn("未检测到类别列表，无法生成YAML。")
            return

        default_out = os.path.abspath(os.path.join(self.images_dir, "..", "dataset_split"))
        dlg = DatasetSplitDialog(self, default_output_dir=default_out)
        if dlg.exec_() != QDialog.Accepted:
            return
        cfg = dlg.values()

        dirty_count = sum(1 for s in self.image_states if s.dirty)
        if dirty_count > 0:
            reply = QMessageBox.question(
                self,
                "先保存再导出",
                f"检测到 {dirty_count} 张图片有未保存修改。\n是否先保存全部再导出？",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.Yes,
            )
            if reply != QMessageBox.Yes:
                self.warn("已取消导出。")
                return
            self.save_all()
            if any(s.dirty for s in self.image_states):
                self.warn("仍有未保存项，导出中止。")
                return

        samples: List[DatasetSample] = []
        for state in self.image_states:
            self._load_boxes_for_state(state, force=True)
            has_boxes = len(state.boxes) > 0
            if cfg.only_with_boxes and not has_boxes:
                continue
            samples.append(
                DatasetSample(
                    image_path=state.image_path,
                    label_path=state.label_path if os.path.isfile(state.label_path) else "",
                    has_boxes=has_boxes,
                )
            )

        if not samples:
            self.warn("没有符合条件的样本可导出。")
            return

        self.status_progress.setMinimum(0)
        self.status_progress.setMaximum(max(1, len(samples) * 2))
        self.status_progress.setValue(0)

        def _progress(done: int, total: int):
            self.status_progress.setMaximum(max(1, total))
            self.status_progress.setValue(done)
            self.statusBar().showMessage(f"导出数据集中 {done}/{total} ...")
            if done % 50 == 0 or done == total:
                QApplication.processEvents()

        try:
            stats = export_split_dataset(
                samples=samples,
                class_names=self.class_names,
                cfg=cfg,
                progress_cb=_progress,
            )
        except Exception as exc:
            self.statusBar().showMessage("")
            self.warn(f"导出失败：{exc}")
            return

        self.statusBar().showMessage("")
        self.status_progress.setMinimum(0)
        self.status_progress.setMaximum(1)
        self.status_progress.setValue(0)

        self.log(
            "数据集导出完成："
            f"train={stats['train_count']} val={stats['val_count']} test={stats['test_count']} "
            f"images={stats['copied_images']} labels={stats['copied_labels']} "
            f"empty_labels={stats['created_empty_labels']} "
            f"yaml={stats['yaml_path']}"
        )
        QMessageBox.information(
            self,
            "导出完成",
            f"数据集目录：{stats['output_dir']}\nYAML：{stats['yaml_path']}",
        )

    def _on_canvas_boxes_changed(self):
        state = self._current_state()
        if state is None:
            return
        self._record_undo_from_last(state)
        state.dirty = True
        self.refresh_file_list()
        self._on_canvas_selection_changed(self.canvas.selected_index)
        self._schedule_auto_save(self.current_index)

    def _on_canvas_selection_changed(self, _selected):
        self.ui_updating = True
        try:
            box = self.canvas.get_selected_box()
            self.cmb_class.setEnabled(box is not None)
            if box is None:
                if 0 <= self.default_class_id < len(self.class_names):
                    self.cmb_class.setCurrentIndex(self.default_class_id)
                self.lbl_conf.setText("置信度：-")
                self.lbl_coords.setText("坐标 XYXY：-")
                return
            if 0 <= box.class_id < len(self.class_names):
                self.cmb_class.setCurrentIndex(box.class_id)
            self.lbl_conf.setText(f"置信度：{'-' if box.conf is None else f'{box.conf:.4f}'}")
            self.lbl_coords.setText(f"坐标 XYXY：{box.x1:.1f}, {box.y1:.1f}, {box.x2:.1f}, {box.y2:.1f}")
        finally:
            self.ui_updating = False

    def _on_selected_class_changed(self, class_id: int):
        if self.ui_updating or class_id < 0:
            return
        box = self.canvas.get_selected_box()
        if box is None:
            return
        state = self._current_state()
        if state is not None:
            self._push_undo_snapshot(state)
        box.class_id = class_id
        box.source = "manual"
        box.conf = None
        if state is not None:
            state.dirty = True
            self._mark_last_snapshot(state)
        self._on_canvas_selection_changed(self.canvas.selected_index)
        self.refresh_file_list()
        self._schedule_auto_save(self.current_index)

    def _ensure_model_available(self) -> bool:
        if self.model_path and os.path.exists(self.model_path):
            return True
        self._choose_model_path()
        return bool(self.model_path and os.path.exists(self.model_path))

    def _set_prelabel_running(self, running: bool):
        self.act_prelabel_current.setEnabled(not running and len(self.image_states) > 0)
        self.act_prelabel_all.setEnabled(not running and len(self.image_states) > 0)
        self.act_prelabel_unlabeled.setEnabled(not running and len(self.image_states) > 0)
        self.act_export_dataset.setEnabled(not running and len(self.image_states) > 0)
        self.act_set_labels_dir.setEnabled(not running and len(self.image_states) > 0)
        self.btn_add_class.setEnabled(not running and len(self.image_states) > 0)
        self.btn_bind_model_for_class.setEnabled(not running and len(self.image_states) > 0)
        self.btn_bulk_remove_class.setEnabled(not running and len(self.image_states) > 0)
        self.btn_bulk_replace_class_filtered.setEnabled(not running and len(self.image_states) > 0)
        self.btn_prune_empty.setEnabled(not running and len(self.image_states) > 0)
        self.btn_remap_class_ids.setEnabled(not running and len(self.image_states) > 0)
        self.btn_configure_class_remap.setEnabled(not running and len(self.image_states) > 0)
        self.chk_auto_save.setEnabled(not running and len(self.image_states) > 0)
        self.cmb_class_filter.setEnabled(not running and len(self.image_states) > 0)
        self.btn_set_name_prefix_filter.setEnabled(not running and len(self.image_states) > 0)
        self.btn_clear_name_prefix_filter.setEnabled(not running and len(self.image_states) > 0)
        self.btn_prelabel_name_prefix.setEnabled(not running and len(self.image_states) > 0)
        self.act_open_images.setEnabled(not running)
        self.act_load_model.setEnabled(not running)
        self.act_stop_prelabel.setEnabled(running)
        # 预标注运行时禁止切换模型
        self.cmb_model_select.setEnabled(
            not running and len(self.loaded_model_paths) > 1
        )

    def _start_prelabel(
        self,
        image_paths: List[str],
        title: str,
        selected_class_ids: Optional[List[int]] = None,
        missing_only: bool = False,
        model_path_override: Optional[str] = None,
        job_scope: Optional[Set[int]] = None,
        force_class_id: Optional[int] = None,
    ):
        if self.worker is not None:
            self.warn("已有预标注任务在运行。")
            return
        if not image_paths:
            self.warn("没有可预标注的图片。")
            return
        if model_path_override:
            run_model_path = os.path.abspath(model_path_override)
            if not os.path.exists(run_model_path):
                self.warn(f"模型不存在：{run_model_path}")
                return
        else:
            if not self._ensure_model_available():
                self.warn("模型路径未设置。")
                return
            run_model_path = os.path.abspath(self.model_path)

        model_scope = set(job_scope) if job_scope is not None else set(
            self.model_scopes_by_path.get(run_model_path, set(range(len(self.class_names))))
        )
        self.prelabel_selected_class_ids = set(selected_class_ids) if selected_class_ids else None
        self.prelabel_missing_only = bool(missing_only)
        self.active_job_scope = model_scope

        # 确定强制映射：优先用调用方传入的，其次读模型全局设置
        run_force_class: Optional[int] = force_class_id
        if run_force_class is None:
            stored = self.model_force_class_by_path.get(run_model_path, -1)
            if stored >= 0:
                run_force_class = stored

        # 精确逐类映射（force_class_id 优先级更高，两者同时存在时忽略 class_remap）
        run_class_remap: Optional[Dict[int, int]] = None
        if run_force_class is None:
            run_class_remap = self.model_class_remap_by_path.get(run_model_path) or None

        self.worker = PrelabelWorker(
            model_path=run_model_path,
            device=self.device,
            image_paths=image_paths,
            conf=self.prelabel_conf,
            iou=self.prelabel_iou,
            class_count=len(self.class_names),
            force_class_id=run_force_class,
            class_remap=run_class_remap,
        )
        self.worker.log_message.connect(self.log)
        self.worker.progress_changed.connect(self._on_prelabel_progress)
        self.worker.image_ready.connect(self._on_prelabel_image_ready)
        self.worker.run_finished.connect(self._on_prelabel_finished)
        self.status_progress.setMinimum(0)
        self.status_progress.setMaximum(len(image_paths))
        self.status_progress.setValue(0)
        mode_text = "（仅补缺）" if self.prelabel_missing_only else ""
        class_text = (
            f" classes={sorted(self.prelabel_selected_class_ids)}"
            if self.prelabel_selected_class_ids
            else ""
        )
        scope_text = [self.class_names[c] for c in sorted(model_scope) if 0 <= c < len(self.class_names)]
        self.log(
            f"{title}{mode_text}开始。数量={len(image_paths)} conf={self.prelabel_conf} "
            f"iou={self.prelabel_iou}{class_text} model={os.path.basename(run_model_path)} scope={scope_text}"
        )
        self._set_prelabel_running(True)
        self.worker.start()

    def _prelabel_current(self):
        state = self._current_state()
        if state:
            self.prelabel_batch_mode = False
            self.prelabel_job_queue = []
            self.prelabel_batch_title = ""
            self.prelabel_batch_success = 0
            self.prelabel_batch_failed = 0
            self._start_prelabel([state.image_path], "预标当前图片")

    def _collect_missing_class_targets(self, selected_class_ids: List[int]) -> List[str]:
        targets: List[str] = []
        selected = set(int(x) for x in selected_class_ids)
        for state in self.image_states:
            self._load_boxes_for_state(state)
            existing_ids = {int(b.class_id) for b in state.boxes}
            if any(cid not in existing_ids for cid in selected):
                targets.append(state.image_path)
        return targets

    def _build_prelabel_jobs(self, selected_class_ids: List[int], missing_only: bool) -> List[dict]:
        jobs_by_model: Dict[str, Set[int]] = {}
        for cid in sorted(set(int(v) for v in selected_class_ids)):
            if cid < 0 or cid >= len(self.class_names):
                continue
            model_path = self.class_model_bindings.get(cid, self.model_path)
            if not model_path:
                self.warn(f"类别 {self.class_names[cid]} 未绑定模型且当前默认模型为空，已跳过。")
                continue
            model_path = os.path.abspath(model_path)
            if not os.path.exists(model_path):
                self.warn(f"类别 {self.class_names[cid]} 绑定模型不存在：{model_path}，已跳过。")
                continue

            model_scope = set(self.model_scopes_by_path.get(model_path, set(range(len(self.class_names)))))
            if cid not in model_scope:
                self.warn(
                    f"类别 {self.class_names[cid]} 不在模型 {os.path.basename(model_path)} 的可处理列表中，已跳过。"
                )
                continue
            jobs_by_model.setdefault(model_path, set()).add(cid)

        jobs: List[dict] = []
        for model_path, class_ids in jobs_by_model.items():
            class_ids_list = sorted(class_ids)
            if missing_only:
                image_paths = self._collect_missing_class_targets(class_ids_list)
            else:
                image_paths = [s.image_path for s in self.image_states]
            if not image_paths:
                continue
            jobs.append(
                {
                    "model_path": model_path,
                    "class_ids": class_ids_list,
                    "scope": set(self.model_scopes_by_path.get(model_path, set(range(len(self.class_names))))),
                    "image_paths": image_paths,
                    "missing_only": missing_only,
                    "force_class": self.model_force_class_by_path.get(model_path, -1),
                    "class_remap": self.model_class_remap_by_path.get(model_path),
                }
            )
        return jobs

    def _prelabel_all(self):
        if not self.class_names:
            self.warn("请先加载项目。")
            return
        dlg = BatchPrelabelDialog(self, self.class_names)
        if dlg.exec_() != QDialog.Accepted:
            return
        selected_ids = dlg.selected_class_ids()
        if not selected_ids:
            self.warn("请至少选择一个类别。")
            return
        missing_only = dlg.missing_only()
        jobs = self._build_prelabel_jobs(selected_ids, missing_only=missing_only)
        if not jobs:
            self.warn("没有可执行的预标任务（请检查类别绑定模型和模型类别屏蔽设置）。")
            return
        self.prelabel_batch_mode = True
        self.prelabel_batch_title = "批量预标（按类别分模型）"
        self.prelabel_batch_success = 0
        self.prelabel_batch_failed = 0
        self.prelabel_job_queue = jobs
        self.log(f"已生成模型分组任务：{[(os.path.basename(j['model_path']), j['class_ids'], len(j['image_paths'])) for j in jobs]}")
        self._start_next_prelabel_job()

    def _prelabel_unlabeled(self):
        self.prelabel_batch_mode = False
        self.prelabel_job_queue = []
        self.prelabel_batch_title = ""
        self.prelabel_batch_success = 0
        self.prelabel_batch_failed = 0
        self._start_prelabel([s.image_path for s in self.image_states if not self._is_annotated(s)], "批量预标（仅未标注）")

    def _start_next_prelabel_job(self):
        if not self.prelabel_job_queue:
            return
        job = self.prelabel_job_queue.pop(0)
        class_names = [self.class_names[c] for c in job["class_ids"] if 0 <= c < len(self.class_names)]
        force_cls = job.get("force_class", -1)
        self._start_prelabel(
            image_paths=job["image_paths"],
            title=f"{self.prelabel_batch_title} - {os.path.basename(job['model_path'])}",
            selected_class_ids=job["class_ids"],
            missing_only=job["missing_only"],
            model_path_override=job["model_path"],
            job_scope=job["scope"],
            force_class_id=force_cls if force_cls >= 0 else None,
        )
        self.log(
            f"开始任务组：model={job['model_path']} classes={class_names} images={len(job['image_paths'])}"
        )

    def _stop_prelabel(self):
        if self.worker is not None:
            self.worker.request_stop()
            self.log("已请求停止批量预标注任务。")

    def _on_prelabel_progress(self, done: int, total: int, image_path: str):
        self.status_progress.setMaximum(max(1, total))
        self.status_progress.setValue(done)
        self.statusBar().showMessage(f"预标注 {done}/{total}：{os.path.basename(image_path)}")

    def _on_prelabel_image_ready(self, image_path: str, detections: object, err: str):
        idx = self.index_by_image.get(image_path)
        if idx is None:
            return
        state = self.image_states[idx]
        if err:
            self.warn(f"预标注失败：{os.path.basename(image_path)} -> {err}")
            return

        old_keys = [b.key() for b in state.boxes]
        model_boxes_all = [
            AnnotationBox(
                class_id=int(d["class_id"]),
                x1=float(d["x1"]),
                y1=float(d["y1"]),
                x2=float(d["x2"]),
                y2=float(d["y2"]),
                conf=float(d["conf"]),
                source="model",
            )
            for d in detections
        ]

        if self.active_job_scope is not None:
            model_boxes_all = [b for b in model_boxes_all if int(b.class_id) in self.active_job_scope]

        selected = self.prelabel_selected_class_ids
        if selected:
            model_boxes_all = [b for b in model_boxes_all if int(b.class_id) in selected]
            if self.prelabel_missing_only:
                existing_ids = {int(b.class_id) for b in state.boxes}
                add_ids = {cid for cid in selected if cid not in existing_ids}
                model_boxes = [b for b in model_boxes_all if int(b.class_id) in add_ids]
                state.boxes[:] = self._merge_boxes_without_duplicates(state.boxes, model_boxes)
            else:
                kept_old = [b for b in state.boxes if int(b.class_id) not in selected]
                state.boxes[:] = kept_old + model_boxes_all
        else:
            # 先清掉旧的模型框，再写入新结果，避免重复预标时坐标微变导致框累积
            manual_boxes = [b for b in state.boxes if b.source == "manual"]
            state.boxes[:] = self._merge_boxes_without_duplicates(manual_boxes, model_boxes_all)

        if old_keys != [b.key() for b in state.boxes]:
            state.dirty = True
            self._mark_last_snapshot(state)
            if self.auto_save_enabled:
                self._save_state(idx, silent=True, refresh_ui=False)
        if idx == self.current_index:
            self.canvas.sync_after_external_update()
            self._on_canvas_selection_changed(self.canvas.selected_index)

    def _on_prelabel_finished(self, success: int, failed: int, canceled: bool):
        self._set_prelabel_running(False)
        if self.worker is not None:
            self.worker.deleteLater()
            self.worker = None
        self.prelabel_batch_success += success
        self.prelabel_batch_failed += failed
        self.active_job_scope = None

        if (not canceled) and self.prelabel_batch_mode and self.prelabel_job_queue:
            self._start_next_prelabel_job()
            return

        total_success = self.prelabel_batch_success if self.prelabel_batch_mode else success
        total_failed = self.prelabel_batch_failed if self.prelabel_batch_mode else failed
        end_title = self.prelabel_batch_title if self.prelabel_batch_mode else "批量预标注"

        self.prelabel_selected_class_ids = None
        self.prelabel_missing_only = False
        self.prelabel_job_queue = []
        self.prelabel_batch_mode = False
        self.prelabel_batch_title = ""
        self.prelabel_batch_success = 0
        self.prelabel_batch_failed = 0

        self.refresh_file_list()
        if self.current_index >= 0:
            self.canvas.sync_after_external_update()
        self.statusBar().showMessage("")
        self.log(f"{end_title}{'已取消' if canceled else '已完成'}。成功={total_success} 失败={total_failed}")

    def _goto_relative(self, delta: int):
        row = self.list_images.currentRow()
        if row < 0:
            return
        target = row + delta
        if 0 <= target < self.list_images.count():
            self.list_images.setCurrentRow(target)

    def keyPressEvent(self, event):
        mods = event.modifiers()
        key = event.key()
        if mods & Qt.ControlModifier and key == Qt.Key_Z:
            self._undo_current()
            event.accept()
            return
        if mods & Qt.ControlModifier and key == Qt.Key_S:
            self.save_current()
            event.accept()
            return
        if mods & Qt.ControlModifier and key == Qt.Key_0:
            self.canvas.reset_zoom()
            event.accept()
            return
        if key == Qt.Key_P:
            if self.canvas.underMouse():
                self._prelabel_current()
            event.accept()
            return
        if key == Qt.Key_A:
            self._goto_relative(-1)
            event.accept()
            return
        if key == Qt.Key_D:
            self._goto_relative(1)
            event.accept()
            return
        if key in (Qt.Key_Delete, Qt.Key_Backspace):
            self.canvas.delete_selected()
            event.accept()
            return
        if key == Qt.Key_Space:
            self._prelabel_current()
            event.accept()
            return
        if Qt.Key_0 <= key <= Qt.Key_9:
            class_id = key - Qt.Key_0
            if class_id < len(self.class_names):
                self.canvas.set_selected_class_id(class_id)
                state = self._current_state()
                if state is not None:
                    state.dirty = True
                self._on_canvas_selection_changed(self.canvas.selected_index)
                self.refresh_file_list()
                self._schedule_auto_save(self.current_index)
                event.accept()
                return
        super().keyPressEvent(event)

    def closeEvent(self, event):
        if self.worker is not None:
            self.worker.request_stop()
            self.worker.wait(3000)
            self.worker = None
        if self._auto_save_timer.isActive():
            self._auto_save_timer.stop()
            self._flush_auto_save()
        dirty_count = sum(1 for s in self.image_states if s.dirty)
        if dirty_count > 0:
            self.log(f"关闭窗口：自动保存脏文件，数量={dirty_count}")
            self.save_all()
        event.accept()
