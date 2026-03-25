from typing import Dict, List, Optional, Tuple

from PyQt5.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt5.QtGui import QColor, QFont, QImage, QPainter, QPen
from PyQt5.QtWidgets import QWidget

from app_types import AnnotationBox


HANDLE_SIZE = 10.0
MIN_BOX_SIZE = 3.0


class AnnotationCanvas(QWidget):
    boxes_changed = pyqtSignal()
    selection_changed = pyqtSignal(object)  # int | None

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMinimumSize(640, 480)

        self.image: Optional[QImage] = None
        self.image_path: str = ""
        self.boxes: List[AnnotationBox] = []
        self.class_names: List[str] = []
        self.default_class_id: int = 0
        self.selected_index: Optional[int] = None

        self.mode: str = "idle"  # idle | draw | move | resize
        self.resize_handle: Optional[str] = None
        self.start_img_point: Optional[Tuple[float, float]] = None
        self.original_box: Optional[AnnotationBox] = None
        self.temp_box: Optional[AnnotationBox] = None

        # 缩放与平移
        self.zoom_factor: float = 1.0
        self.pan_x: float = 0.0
        self.pan_y: float = 0.0
        self._panning: bool = False
        self._pan_start: Optional[Tuple[float, float]] = None
        self._pan_origin: Optional[Tuple[float, float]] = None

    def set_class_names(self, class_names: List[str]):
        self.class_names = class_names
        self.update()

    def set_default_class_id(self, class_id: int):
        self.default_class_id = max(0, class_id)

    def set_image_and_boxes(self, image: QImage, image_path: str, boxes: List[AnnotationBox]):
        self.image = image
        self.image_path = image_path
        self.boxes = boxes
        self.selected_index = None
        self.mode = "idle"
        self.resize_handle = None
        self.start_img_point = None
        self.original_box = None
        self.temp_box = None
        # 切换图片时还原缩放与平移
        self.zoom_factor = 1.0
        self.pan_x = 0.0
        self.pan_y = 0.0
        self._panning = False
        self._pan_start = None
        self._pan_origin = None
        self.setCursor(Qt.ArrowCursor)
        self.selection_changed.emit(None)
        self.update()

    def sync_after_external_update(self):
        if self.selected_index is not None:
            if self.selected_index < 0 or self.selected_index >= len(self.boxes):
                self.selected_index = None
                self.selection_changed.emit(None)
        self.update()

    def get_selected_box(self) -> Optional[AnnotationBox]:
        if self.selected_index is None:
            return None
        if self.selected_index < 0 or self.selected_index >= len(self.boxes):
            return None
        return self.boxes[self.selected_index]

    def delete_selected(self):
        if self.selected_index is None:
            return
        if self.selected_index < 0 or self.selected_index >= len(self.boxes):
            return
        self.boxes.pop(self.selected_index)
        self.selected_index = None
        self.selection_changed.emit(None)
        self.boxes_changed.emit()
        self.update()

    def set_selected_class_id(self, class_id: int):
        box = self.get_selected_box()
        if box is None:
            return
        box.class_id = int(class_id)
        box.source = "manual"
        box.conf = None
        self.boxes_changed.emit()
        self.update()

    def _transform(self) -> Optional[Tuple[float, float, float, float, float]]:
        if self.image is None or self.image.isNull():
            return None
        iw, ih = self.image.width(), self.image.height()
        if iw <= 0 or ih <= 0:
            return None
        ww, wh = max(1, self.width()), max(1, self.height())
        base_scale = min(ww / iw, wh / ih)
        scale = base_scale * self.zoom_factor
        draw_w = iw * scale
        draw_h = ih * scale
        off_x = (ww - draw_w) / 2.0 + self.pan_x
        off_y = (wh - draw_h) / 2.0 + self.pan_y
        return scale, off_x, off_y, draw_w, draw_h

    def reset_zoom(self):
        """还原到适窗缩放（Ctrl+0）"""
        self.zoom_factor = 1.0
        self.pan_x = 0.0
        self.pan_y = 0.0
        self.update()

    def _view_to_image(self, vx: float, vy: float, clamp: bool = True) -> Optional[Tuple[float, float]]:
        t = self._transform()
        if t is None or self.image is None:
            return None
        scale, off_x, off_y, _, _ = t
        if scale <= 0:
            return None
        x = (vx - off_x) / scale
        y = (vy - off_y) / scale
        if clamp:
            x = max(0.0, min(float(self.image.width()), x))
            y = max(0.0, min(float(self.image.height()), y))
        return x, y

    def _image_to_view(self, ix: float, iy: float) -> Optional[Tuple[float, float]]:
        t = self._transform()
        if t is None:
            return None
        scale, off_x, off_y, _, _ = t
        return ix * scale + off_x, iy * scale + off_y

    def _is_inside_draw_area(self, vx: float, vy: float) -> bool:
        t = self._transform()
        if t is None:
            return False
        _, off_x, off_y, draw_w, draw_h = t
        return (off_x <= vx <= off_x + draw_w) and (off_y <= vy <= off_y + draw_h)

    def _box_view_rect(self, box: AnnotationBox) -> Optional[QRectF]:
        p1 = self._image_to_view(box.x1, box.y1)
        p2 = self._image_to_view(box.x2, box.y2)
        if p1 is None or p2 is None:
            return None
        x1, y1 = p1
        x2, y2 = p2
        return QRectF(min(x1, x2), min(y1, y2), abs(x2 - x1), abs(y2 - y1))

    def _handle_rects(self, rect: QRectF) -> Dict[str, QRectF]:
        hs = HANDLE_SIZE
        cx = rect.center().x()
        cy = rect.center().y()
        x1 = rect.left()
        x2 = rect.right()
        y1 = rect.top()
        y2 = rect.bottom()
        return {
            "tl": QRectF(x1 - hs / 2, y1 - hs / 2, hs, hs),
            "tm": QRectF(cx - hs / 2, y1 - hs / 2, hs, hs),
            "tr": QRectF(x2 - hs / 2, y1 - hs / 2, hs, hs),
            "mr": QRectF(x2 - hs / 2, cy - hs / 2, hs, hs),
            "br": QRectF(x2 - hs / 2, y2 - hs / 2, hs, hs),
            "bm": QRectF(cx - hs / 2, y2 - hs / 2, hs, hs),
            "bl": QRectF(x1 - hs / 2, y2 - hs / 2, hs, hs),
            "ml": QRectF(x1 - hs / 2, cy - hs / 2, hs, hs),
        }

    def _selected_handle_at(self, vx: float, vy: float) -> Optional[str]:
        box = self.get_selected_box()
        if box is None:
            return None
        rect = self._box_view_rect(box)
        if rect is None:
            return None
        pt = QPointF(vx, vy)
        for name, hrect in self._handle_rects(rect).items():
            if hrect.contains(pt):
                return name
        return None

    def _box_index_at(self, vx: float, vy: float) -> Optional[int]:
        pt = QPointF(vx, vy)
        for idx in range(len(self.boxes) - 1, -1, -1):
            rect = self._box_view_rect(self.boxes[idx])
            if rect is not None and rect.contains(pt):
                return idx
        return None

    def _select_index(self, idx: Optional[int]):
        if idx == self.selected_index:
            return
        self.selected_index = idx
        self.selection_changed.emit(idx)
        self.update()

    def _resize_from_handle(
        self, base: AnnotationBox, handle: str, ix: float, iy: float
    ) -> AnnotationBox:
        box = AnnotationBox(
            class_id=base.class_id,
            x1=base.x1,
            y1=base.y1,
            x2=base.x2,
            y2=base.y2,
            conf=base.conf,
            source=base.source,
        )
        if handle in ("tl", "tm", "tr"):
            box.y1 = iy
        if handle in ("bl", "bm", "br"):
            box.y2 = iy
        if handle in ("tl", "ml", "bl"):
            box.x1 = ix
        if handle in ("tr", "mr", "br"):
            box.x2 = ix
        return box

    def paintEvent(self, event):
        _ = event
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        p.fillRect(self.rect(), QColor(32, 32, 32))

        if self.image is None or self.image.isNull():
            p.setPen(QColor(180, 180, 180))
            p.drawText(self.rect(), Qt.AlignCenter, "未加载图片")
            return

        t = self._transform()
        if t is None:
            return
        _, off_x, off_y, draw_w, draw_h = t
        target = QRectF(off_x, off_y, draw_w, draw_h)
        p.drawImage(target, self.image)

        p.setFont(QFont("Consolas", 9))
        for idx, box in enumerate(self.boxes):
            rect = self._box_view_rect(box)
            if rect is None:
                continue

            if idx == self.selected_index:
                color = QColor(255, 215, 0)
                width = 3
            elif box.source == "model":
                color = QColor(0, 190, 255)
                width = 2
            else:
                color = QColor(0, 220, 0)
                width = 2

            p.setPen(QPen(color, width))
            p.drawRect(rect)

            class_text = str(box.class_id)
            if 0 <= box.class_id < len(self.class_names):
                class_text = self.class_names[box.class_id]
            conf_text = f"{box.conf:.2f}" if box.conf is not None else "手工"
            text = f"{class_text} {conf_text}"
            tw = p.fontMetrics().horizontalAdvance(text) + 8
            th = p.fontMetrics().height() + 4
            tx = rect.left()
            ty = max(0.0, rect.top() - th)
            p.fillRect(QRectF(tx, ty, tw, th), color)
            p.setPen(QColor(0, 0, 0))
            p.drawText(QRectF(tx + 4, ty + 2, tw - 4, th - 2), Qt.AlignVCenter, text)

        if self.temp_box is not None:
            temp_rect = self._box_view_rect(self.temp_box)
            if temp_rect is not None:
                p.setPen(QPen(QColor(255, 120, 0), 2, Qt.DashLine))
                p.drawRect(temp_rect)

        selected_box = self.get_selected_box()
        if selected_box is not None:
            selected_rect = self._box_view_rect(selected_box)
            if selected_rect is not None:
                p.setPen(QPen(QColor(255, 255, 255), 1))
                p.setBrush(QColor(255, 255, 255))
                for hrect in self._handle_rects(selected_rect).values():
                    p.drawRect(hrect)

    def mousePressEvent(self, event):
        if self.image is None or self.image.isNull():
            return

        # 中键：开始平移
        if event.button() == Qt.MiddleButton:
            self._panning = True
            self._pan_start = (float(event.x()), float(event.y()))
            self._pan_origin = (self.pan_x, self.pan_y)
            self.setCursor(Qt.ClosedHandCursor)
            return

        if event.button() != Qt.LeftButton:
            return
        vx, vy = event.x(), event.y()
        if not self._is_inside_draw_area(vx, vy):
            return
        img_point = self._view_to_image(vx, vy, clamp=True)
        if img_point is None:
            return
        ix, iy = img_point
        self.setFocus()

        handle = self._selected_handle_at(vx, vy)
        if handle is not None and self.selected_index is not None:
            self.mode = "resize"
            self.resize_handle = handle
            self.start_img_point = (ix, iy)
            self.original_box = AnnotationBox(**self.boxes[self.selected_index].__dict__)
            return

        hit_idx = self._box_index_at(vx, vy)
        if hit_idx is not None:
            self._select_index(hit_idx)
            self.mode = "move"
            self.start_img_point = (ix, iy)
            self.original_box = AnnotationBox(**self.boxes[hit_idx].__dict__)
            return

        self._select_index(None)
        self.mode = "draw"
        self.start_img_point = (ix, iy)
        self.temp_box = AnnotationBox(
            class_id=self.default_class_id,
            x1=ix,
            y1=iy,
            x2=ix,
            y2=iy,
            conf=None,
            source="manual",
        )
        self.update()

    def mouseMoveEvent(self, event):
        # 中键平移模式
        if self._panning and self._pan_start is not None and self._pan_origin is not None:
            dx = float(event.x()) - self._pan_start[0]
            dy = float(event.y()) - self._pan_start[1]
            self.pan_x = self._pan_origin[0] + dx
            self.pan_y = self._pan_origin[1] + dy
            self.update()
            return

        if self.image is None or self.image.isNull() or self.mode == "idle":
            return
        img_point = self._view_to_image(event.x(), event.y(), clamp=True)
        if img_point is None:
            return
        ix, iy = img_point
        iw, ih = self.image.width(), self.image.height()

        if self.mode == "draw" and self.temp_box is not None:
            self.temp_box.x2 = ix
            self.temp_box.y2 = iy
            self.update()
            return

        if self.mode == "move" and self.selected_index is not None and self.original_box is not None:
            if self.start_img_point is None:
                return
            sx, sy = self.start_img_point
            dx, dy = ix - sx, iy - sy
            box = self.boxes[self.selected_index]
            box.x1 = self.original_box.x1 + dx
            box.y1 = self.original_box.y1 + dy
            box.x2 = self.original_box.x2 + dx
            box.y2 = self.original_box.y2 + dy
            box.clamp(iw, ih)
            self.update()
            return

        if (
            self.mode == "resize"
            and self.selected_index is not None
            and self.original_box is not None
            and self.resize_handle is not None
        ):
            box = self._resize_from_handle(self.original_box, self.resize_handle, ix, iy)
            box.clamp(iw, ih)
            cur = self.boxes[self.selected_index]
            cur.x1, cur.y1, cur.x2, cur.y2 = box.x1, box.y1, box.x2, box.y2
            self.update()

    def mouseReleaseEvent(self, event):
        # 中键：结束平移
        if event.button() == Qt.MiddleButton:
            self._panning = False
            self._pan_start = None
            self._pan_origin = None
            self.setCursor(Qt.ArrowCursor)
            return

        if event.button() != Qt.LeftButton:
            return

        changed = False
        if self.mode == "draw":
            if self.temp_box is not None and self.image is not None:
                box = self.temp_box.normalized().clamp(self.image.width(), self.image.height())
                if (box.x2 - box.x1) >= MIN_BOX_SIZE and (box.y2 - box.y1) >= MIN_BOX_SIZE:
                    box.source = "manual"
                    box.conf = None
                    self.boxes.append(box)
                    self._select_index(len(self.boxes) - 1)
                    changed = True
            self.temp_box = None
        elif self.mode in ("move", "resize"):
            box = self.get_selected_box()
            if box is not None:
                box.source = "manual"
                box.conf = None
                changed = True

        self.mode = "idle"
        self.resize_handle = None
        self.start_img_point = None
        self.original_box = None
        if changed:
            self.boxes_changed.emit()
        self.update()

    def wheelEvent(self, event):
        """Ctrl+滚轮：以鼠标为中心放大/缩小；普通滚轮交由父级处理。"""
        if not (event.modifiers() & Qt.ControlModifier):
            event.ignore()
            return
        if self.image is None or self.image.isNull():
            return
        t = self._transform()
        if t is None:
            return

        scale_old, off_x_old, off_y_old, _, _ = t
        cursor_x = float(event.x())
        cursor_y = float(event.y())

        # 光标下对应的图像坐标（不裁切，保留缩放中心精度）
        img_x = (cursor_x - off_x_old) / scale_old
        img_y = (cursor_y - off_y_old) / scale_old

        # 每格滚动放大/缩小 15%，范围限制在 [0.05, 50]
        delta = event.angleDelta().y()
        factor = 1.15 if delta > 0 else (1.0 / 1.15)
        self.zoom_factor = max(0.05, min(50.0, self.zoom_factor * factor))

        # 重算偏移，使光标下的图像点保持不动
        iw, ih = self.image.width(), self.image.height()
        ww, wh = max(1, self.width()), max(1, self.height())
        base_scale = min(ww / iw, wh / ih)
        scale_new = base_scale * self.zoom_factor
        draw_w_new = iw * scale_new
        draw_h_new = ih * scale_new

        off_x_new = cursor_x - img_x * scale_new
        off_y_new = cursor_y - img_y * scale_new
        self.pan_x = off_x_new - (ww - draw_w_new) / 2.0
        self.pan_y = off_y_new - (wh - draw_h_new) / 2.0

        event.accept()
        self.update()
