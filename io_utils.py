import os
from typing import Callable, List, Optional, Tuple

from PyQt5.QtGui import QImage, QImageReader

from app_types import AnnotationBox


SUPPORTED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def is_image_file(name: str) -> bool:
    return os.path.splitext(name)[1].lower() in SUPPORTED_IMAGE_EXTS


def read_image_size(image_path: str) -> Optional[Tuple[int, int]]:
    reader = QImageReader(image_path)
    size = reader.size()
    if size.isValid() and size.width() > 0 and size.height() > 0:
        return size.width(), size.height()

    image = QImage(image_path)
    if image.isNull():
        return None
    return image.width(), image.height()


def load_classes(classes_path: str) -> List[str]:
    if not os.path.exists(classes_path):
        raise FileNotFoundError(f"未找到 classes 文件：{classes_path}")

    classes: List[str] = []
    with open(classes_path, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if line:
                classes.append(line)
    if not classes:
        raise ValueError("classes 文件为空")
    return classes


def yolo_line_to_box(
    class_id: int,
    cx: float,
    cy: float,
    w: float,
    h: float,
    image_w: int,
    image_h: int,
) -> AnnotationBox:
    bw = w * image_w
    bh = h * image_h
    x1 = cx * image_w - bw / 2.0
    y1 = cy * image_h - bh / 2.0
    x2 = x1 + bw
    y2 = y1 + bh
    box = AnnotationBox(class_id=class_id, x1=x1, y1=y1, x2=x2, y2=y2, source="manual")
    return box.clamp(image_w, image_h)


def load_yolo_labels(
    label_path: str,
    image_w: int,
    image_h: int,
    class_count: int,
    warn: Callable[[str], None],
) -> List[AnnotationBox]:
    boxes: List[AnnotationBox] = []
    if not os.path.exists(label_path):
        return boxes

    with open(label_path, "r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 5:
                warn(f"跳过非法标签行（字段数<5）：{label_path}:{line_no}")
                continue
            try:
                cls = int(float(parts[0]))
                cx, cy, bw, bh = map(float, parts[1:5])
            except ValueError:
                warn(f"跳过非法数值标签行：{label_path}:{line_no}")
                continue

            if cls < 0 or cls >= class_count:
                warn(f"跳过越界类别 [{cls}]：{label_path}:{line_no}")
                continue
            if bw <= 0 or bh <= 0:
                warn(f"跳过非正框尺寸：{label_path}:{line_no}")
                continue

            box = yolo_line_to_box(cls, cx, cy, bw, bh, image_w, image_h)
            if box.area() < 1.0:
                warn(f"跳过过小框：{label_path}:{line_no}")
                continue
            boxes.append(box)
    return boxes


def box_to_yolo_line(box: AnnotationBox, image_w: int, image_h: int) -> Optional[str]:
    if image_w <= 0 or image_h <= 0:
        return None
    b = AnnotationBox(
        class_id=box.class_id,
        x1=box.x1,
        y1=box.y1,
        x2=box.x2,
        y2=box.y2,
        conf=box.conf,
        source=box.source,
    ).normalized().clamp(image_w, image_h)

    bw = b.x2 - b.x1
    bh = b.y2 - b.y1
    if bw < 1.0 or bh < 1.0:
        return None

    cx = (b.x1 + b.x2) / 2.0 / image_w
    cy = (b.y1 + b.y2) / 2.0 / image_h
    nw = bw / image_w
    nh = bh / image_h

    cx = max(0.0, min(1.0, cx))
    cy = max(0.0, min(1.0, cy))
    nw = max(0.0, min(1.0, nw))
    nh = max(0.0, min(1.0, nh))
    return f"{int(b.class_id)} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}"
