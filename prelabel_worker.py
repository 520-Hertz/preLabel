from typing import Dict, List, Optional

from PyQt5.QtCore import QThread, pyqtSignal


class PrelabelWorker(QThread):
    progress_changed = pyqtSignal(int, int, str)  # done, total, image_path
    image_ready = pyqtSignal(str, object, str)  # image_path, detections(list[dict]), err
    run_finished = pyqtSignal(int, int, bool)  # success, failed, canceled
    log_message = pyqtSignal(str)

    def __init__(
        self,
        model_path: str,
        device: str,
        image_paths: List[str],
        conf: float,
        iou: float,
        class_count: int,
        force_class_id: Optional[int] = None,
        class_remap: Optional[Dict[int, int]] = None,
    ):
        super().__init__()
        self.model_path = model_path
        self.device = device
        self.image_paths = image_paths
        self.conf = conf
        self.iou = iou
        self.class_count = class_count          # 项目类别数，用于校验映射后的 class_id
        self.force_class_id = force_class_id    # 不为 None 时，将所有输出强制映射到此项目类别
        self.class_remap = class_remap or {}    # {模型class_id: 项目class_id}，精确逐类映射
        self._stop_requested = False

    def request_stop(self):
        self._stop_requested = True

    def run(self):
        success = 0
        failed = 0
        canceled = False
        total = len(self.image_paths)
        model = None

        try:
            try:
                from ultralytics import YOLO
            except Exception as exc:
                err = f"导入 ultralytics 失败：{exc}"
                self.log_message.emit(err)
                for i, p in enumerate(self.image_paths, start=1):
                    self.progress_changed.emit(i, total, p)
                    self.image_ready.emit(p, [], err)
                self.run_finished.emit(0, total, False)
                return

            model = YOLO(self.model_path)
            self.log_message.emit(f"模型加载成功：{self.model_path}")

            # 用模型自身的类别数做合法性过滤，避免误丢弃多类别专项模型的输出
            model_class_count = (
                len(model.names)
                if hasattr(model, "names") and model.names
                else max(self.class_count, 1000)
            )
            if self.force_class_id is not None:
                self.log_message.emit(
                    f"强制类别映射已启用：模型所有输出 → 项目类别 [{self.force_class_id}]，"
                    f"模型类别数={model_class_count}"
                )
            elif self.class_remap:
                self.log_message.emit(
                    f"精确类别映射已启用：{self.class_remap}，模型类别数={model_class_count}"
                )

            for i, image_path in enumerate(self.image_paths, start=1):
                if self._stop_requested:
                    canceled = True
                    break

                detections: List[Dict] = []
                err = ""
                try:
                    results = model.predict(
                        source=image_path,
                        conf=self.conf,
                        iou=self.iou,
                        device=self.device,
                        verbose=False,
                    )
                    if not results:
                        err = "无检测结果"
                    else:
                        result = results[0]
                        boxes = getattr(result, "boxes", None)
                        if boxes is not None and len(boxes) > 0:
                            for j in range(len(boxes)):
                                cls_id = int(boxes.cls[j].item())
                                det_conf = float(boxes.conf[j].item())

                                # 用模型真实类别数校验原始 class_id
                                if cls_id < 0 or cls_id >= model_class_count:
                                    continue

                                # 映射到项目类别 ID
                                # 优先级：force_class_id > class_remap > 原始 cls_id
                                if self.force_class_id is not None:
                                    proj_cls_id = self.force_class_id
                                elif self.class_remap:
                                    proj_cls_id = self.class_remap.get(cls_id, -1)
                                    if proj_cls_id < 0:
                                        continue  # 未配置映射的类别直接丢弃
                                else:
                                    proj_cls_id = cls_id

                                # 校验映射后的 class_id 对项目是否合法
                                if proj_cls_id < 0 or proj_cls_id >= self.class_count:
                                    continue

                                xyxy = boxes.xyxy[j].cpu().numpy().tolist()
                                if len(xyxy) < 4:
                                    continue
                                x1, y1, x2, y2 = map(float, xyxy[:4])
                                if x2 <= x1 or y2 <= y1:
                                    continue
                                detections.append(
                                    {
                                        "class_id": proj_cls_id,
                                        "x1": x1,
                                        "y1": y1,
                                        "x2": x2,
                                        "y2": y2,
                                        "conf": det_conf,
                                    }
                                )
                except Exception as exc:
                    err = str(exc)

                if err:
                    failed += 1
                else:
                    success += 1
                self.image_ready.emit(image_path, detections, err)
                self.progress_changed.emit(i, total, image_path)
        finally:
            if model is not None:
                del model
            self.run_finished.emit(success, failed, canceled)
