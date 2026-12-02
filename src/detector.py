"""YOLO 人员检测封装。"""

from __future__ import annotations

from dataclasses import dataclass

from ultralytics import YOLO

PERSON_CLASS_ID = 0  # COCO 数据集中 person（人）的类别编号


@dataclass
class Detection:
    """一个检测结果：边界框坐标 + 置信度。"""

    x1: int
    y1: int
    x2: int
    y2: int
    confidence: float

    @property
    def center(self) -> tuple[int, int]:
        """边界框中心点，用于判断是否进入警戒区域。"""
        return (self.x1 + self.x2) // 2, (self.y1 + self.y2) // 2


class PersonDetector:
    def __init__(self, weights: str, confidence: float = 0.5, device: str = ""):
        self.model = YOLO(weights)
        self.confidence = confidence
        self.device = device or None

    def detect(self, frame) -> list[Detection]:
        results = self.model(
            frame,
            conf=self.confidence,
            classes=[PERSON_CLASS_ID],
            device=self.device,
            verbose=False,
        )
        detections: list[Detection] = []
        if not results:
            return detections
        boxes = results[0].boxes
        if boxes is None:
            return detections
        for box in boxes:
            x1, y1, x2, y2 = (int(v) for v in box.xyxy[0].tolist())
            conf = float(box.conf[0])
            detections.append(Detection(x1, y1, x2, y2, conf))
        return detections
