import os

from PyQt5.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from dataset_splitter import DatasetSplitConfig


class DatasetSplitDialog(QDialog):
    def __init__(self, parent, default_output_dir: str):
        super().__init__(parent)
        self.setWindowTitle("划分数据集并生成YAML")
        self.resize(540, 260)

        layout = QVBoxLayout(self)
        form = QFormLayout()
        layout.addLayout(form)

        self.edit_output = QLineEdit(default_output_dir)
        output_row = QWidget(self)
        output_layout = QHBoxLayout(output_row)
        output_layout.setContentsMargins(0, 0, 0, 0)
        output_layout.addWidget(self.edit_output, 1)
        btn_browse = QPushButton("浏览...", output_row)
        btn_browse.clicked.connect(self._browse_output)
        output_layout.addWidget(btn_browse)
        form.addRow("输出目录：", output_row)

        self.spin_train = QDoubleSpinBox(self)
        self.spin_train.setRange(0.0, 100.0)
        self.spin_train.setDecimals(1)
        self.spin_train.setValue(80.0)

        self.spin_val = QDoubleSpinBox(self)
        self.spin_val.setRange(0.0, 100.0)
        self.spin_val.setDecimals(1)
        self.spin_val.setValue(10.0)

        self.spin_test = QDoubleSpinBox(self)
        self.spin_test.setRange(0.0, 100.0)
        self.spin_test.setDecimals(1)
        self.spin_test.setValue(10.0)

        self.spin_seed = QSpinBox(self)
        self.spin_seed.setRange(0, 999999)
        self.spin_seed.setValue(42)

        self.chk_only_with_boxes = QCheckBox("仅导出有框样本（推荐）", self)
        self.chk_only_with_boxes.setChecked(True)

        form.addRow("Train比例(%)：", self.spin_train)
        form.addRow("Val比例(%)：", self.spin_val)
        form.addRow("Test比例(%)：", self.spin_test)
        form.addRow("随机种子：", self.spin_seed)
        form.addRow("", self.chk_only_with_boxes)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel, parent=self)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _browse_output(self):
        path = QFileDialog.getExistingDirectory(
            self,
            "选择输出目录",
            self.edit_output.text().strip() or os.getcwd(),
        )
        if path:
            self.edit_output.setText(os.path.abspath(path))

    def accept(self):
        output_dir = self.edit_output.text().strip()
        ratio_sum = self.spin_train.value() + self.spin_val.value() + self.spin_test.value()
        if not output_dir:
            QMessageBox.warning(self, "参数错误", "输出目录不能为空。")
            return
        if ratio_sum <= 0:
            QMessageBox.warning(self, "参数错误", "train/val/test 比例之和必须大于0。")
            return
        super().accept()

    def values(self) -> DatasetSplitConfig:
        return DatasetSplitConfig(
            output_dir=os.path.abspath(self.edit_output.text().strip()),
            train_ratio=float(self.spin_train.value()) / 100.0,
            val_ratio=float(self.spin_val.value()) / 100.0,
            test_ratio=float(self.spin_test.value()) / 100.0,
            seed=int(self.spin_seed.value()),
            only_with_boxes=bool(self.chk_only_with_boxes.isChecked()),
        )
