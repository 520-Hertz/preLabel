import argparse
import os
import sys

from PyQt5.QtWidgets import QApplication


if __package__ in (None, ""):
    current_dir = os.path.dirname(os.path.abspath(__file__))
    if current_dir not in sys.path:
        sys.path.insert(0, current_dir)

from main_window import HybridLabelMainWindow  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="混合标注工具（图片 + 模型预标注）")
    parser.add_argument("--images-dir", required=True, help="图片目录（必填）")
    parser.add_argument("--labels-dir", default=None, help="标签目录，默认：<images-dir>/../labels")
    parser.add_argument("--classes", default=None, help="classes.txt 路径，默认：<images-dir>/../classes.txt")
    parser.add_argument("--model", default=None, help="初始模型路径（.pt）")
    parser.add_argument("--device", default="0", help="推理设备，例如 cpu 或 0")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    app = QApplication(sys.argv)
    win = HybridLabelMainWindow(args)
    if not win.initialize_from_args():
        return 1
    win.show()
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())
