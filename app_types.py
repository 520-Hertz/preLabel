from dataclasses import dataclass, field
from typing import List, Optional, Tuple


@dataclass
class AnnotationBox:
    class_id: int
    x1: float
    y1: float
    x2: float
    y2: float
    conf: Optional[float] = None
    source: str = "manual"  # manual | model

    def normalized(self) -> "AnnotationBox":
        nx1, nx2 = sorted([self.x1, self.x2])
        ny1, ny2 = sorted([self.y1, self.y2])
        self.x1, self.x2 = nx1, nx2
        self.y1, self.y2 = ny1, ny2
        return self

    def clamp(self, width: float, height: float) -> "AnnotationBox":
        self.x1 = max(0.0, min(float(width), self.x1))
        self.x2 = max(0.0, min(float(width), self.x2))
        self.y1 = max(0.0, min(float(height), self.y1))
        self.y2 = max(0.0, min(float(height), self.y2))
        return self.normalized()

    def area(self) -> float:
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)

    def key(self) -> Tuple[int, int, int, int, int, str]:
        return (
            int(self.class_id),
            int(round(self.x1)),
            int(round(self.y1)),
            int(round(self.x2)),
            int(round(self.y2)),
            str(self.source),
        )


@dataclass
class ImageState:
    image_path: str
    label_path: str
    boxes: List[AnnotationBox] = field(default_factory=list)
    dirty: bool = False
    has_label_file: bool = False

