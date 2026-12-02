"""报警处理：冷却控制、报警截图、日志记录、声音提醒。"""

from __future__ import annotations

import logging
import time
from datetime import datetime
from pathlib import Path

import cv2

from .detector import Detection


class Alerter:
    def __init__(
        self,
        log_file: str,
        snapshot_dir: str,
        cooldown: float = 5,
        save_snapshot: bool = True,
        sound: bool = True,
    ):
        self.cooldown = cooldown
        self.save_snapshot = save_snapshot
        self.snapshot_dir = Path(snapshot_dir)
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)

        self.logger = logging.getLogger("intrusion")
        self.logger.setLevel(logging.INFO)
        if not self.logger.handlers:
            formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
            file_handler = logging.FileHandler(log_file, encoding="utf-8")
            file_handler.setFormatter(formatter)
            stream_handler = logging.StreamHandler()
            stream_handler.setFormatter(formatter)
            self.logger.addHandler(file_handler)
            self.logger.addHandler(stream_handler)

        self._last_alert = 0.0
        self._winsound = None
        if sound:
            try:
                import winsound

                self._winsound = winsound
            except ImportError:
                self._winsound = None  # 非 Windows 系统静默跳过

    def trigger(self, frame, detections: list[Detection], source_name: str = "") -> bool:
        """触发一次报警；冷却期内返回 False。"""
        now = time.time()
        if now - self._last_alert < self.cooldown:
            return False
        self._last_alert = now

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        confs = ", ".join(f"{d.confidence:.2f}" for d in detections)
        snapshot_path = ""
        if self.save_snapshot:
            snapshot_path = str(self.snapshot_dir / f"alert_{stamp}.jpg")
            cv2.imwrite(snapshot_path, frame)

        self.logger.warning(
            "入侵预警！来源=%s 人数=%d 置信度=%s 截图=%s",
            source_name or "unknown",
            len(detections),
            confs,
            snapshot_path or "未保存",
        )

        if self._winsound is not None:
            try:
                self._winsound.Beep(1000, 400)
            except RuntimeError:
                pass
        return True
