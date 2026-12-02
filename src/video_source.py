"""视频源适配：支持本地摄像头序号、图片/视频文件、RTSP/HTTP 网络流。"""

from __future__ import annotations

from pathlib import Path

import cv2

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def is_image_source(source: str) -> bool:
    return Path(source).suffix.lower() in IMAGE_EXTS


def open_capture(source: str) -> cv2.VideoCapture:
    if source.isdigit():
        cap = cv2.VideoCapture(int(source))  # 纯数字视为本地摄像头序号
    else:
        cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频源: {source}")
    return cap
