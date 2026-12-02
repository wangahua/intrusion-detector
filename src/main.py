"""命令行入口：整合检测、ROI 判断、绘制与报警。

用法：
  python run.py --source 0                  # 本地摄像头
  python run.py --source photo.jpg          # 图片文件
  python run.py --source video.mp4          # 视频文件
  python run.py --source rtsp://192.0.2.1/stream  # RTSP 网络流
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2

from .alerter import Alerter
from .config import PROJECT_ROOT, load_config
from .detector import Detection, PersonDetector
from .video_source import is_image_source, open_capture


def parse_roi(roi, width: int, height: int):
    """配置中的归一化坐标（0~1）转为像素坐标。"""
    if not roi:
        return None
    x1, y1, x2, y2 = roi
    return int(x1 * width), int(y1 * height), int(x2 * width), int(y2 * height)


def in_roi(detection: Detection, roi) -> bool:
    if roi is None:
        return True
    cx, cy = detection.center
    x1, y1, x2, y2 = roi
    return x1 <= cx <= x2 and y1 <= cy <= y2


def draw(frame, detections: list[Detection], roi, fps: float = 0.0):
    """在画面上绘制检测框、ROI 和 FPS。"""
    for det in detections:
        intruding = in_roi(det, roi)
        color = (0, 0, 255) if intruding else (0, 200, 0)  # 红=入侵，绿=未入侵
        cv2.rectangle(frame, (det.x1, det.y1), (det.x2, det.y2), color, 2)
        label = f"Person {det.confidence:.2f}"
        cv2.putText(
            frame, label, (det.x1, max(det.y1 - 8, 20)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2,
        )
    if roi is not None:
        cv2.rectangle(frame, (roi[0], roi[1]), (roi[2], roi[3]), (0, 165, 255), 2)
        cv2.putText(
            frame, "Alert ROI", (roi[0], max(roi[1] - 8, 20)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2,
        )
    cv2.putText(
        frame, f"FPS: {fps:.1f}", (10, 28),
        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2,
    )
    return frame


def resolve_source(source: str) -> str:
    """相对路径依次按当前目录、项目根目录解析。"""
    if source.isdigit() or "://" in source:
        return source
    path = Path(source)
    if path.is_absolute():
        return source
    for candidate in (Path.cwd() / path, PROJECT_ROOT / path):
        if candidate.exists():
            return str(candidate.resolve())
    return str((Path.cwd() / path).resolve())


def run_image(source: str, detector: PersonDetector, alerter: Alerter, cfg) -> None:
    frame = cv2.imread(source)
    if frame is None:
        raise RuntimeError(f"无法读取图片: {source}")
    height, width = frame.shape[:2]
    roi = parse_roi(cfg.get("roi"), width, height)

    detections = detector.detect(frame)
    intruders = [d for d in detections if in_roi(d, roi)]
    draw(frame, detections, roi)
    if intruders:
        alerter.trigger(frame, intruders, source_name=source)

    out_path = Path(source).with_name(f"{Path(source).stem}_result.jpg")
    cv2.imwrite(str(out_path), frame)
    print(f"检测完成：共 {len(detections)} 人，入侵 {len(intruders)} 人，结果图：{out_path}")


def run_stream(source: str, detector: PersonDetector, alerter: Alerter, cfg, output_path) -> None:
    cap = open_capture(source)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    roi = parse_roi(cfg.get("roi"), width, height)

    writer = None
    if output_path:
        writer = cv2.VideoWriter(
            output_path, cv2.VideoWriter_fourcc(*"mp4v"), 20, (width, height)
        )

    fps = 0.0
    prev_time = time.time()
    print("检测运行中，按 q 键退出")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            detections = detector.detect(frame)
            intruders = [d for d in detections if in_roi(d, roi)]
            if intruders:
                alerter.trigger(frame, intruders, source_name=source)

            now = time.time()
            fps = 0.9 * fps + 0.1 * (1.0 / max(now - prev_time, 1e-6))
            prev_time = now
            draw(frame, detections, roi, fps)

            if writer is not None:
                writer.write(frame)
            cv2.imshow("Intrusion Detector (press q to quit)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()


def main() -> int:
    parser = argparse.ArgumentParser(description="基于 YOLO 的人员入侵预警系统")
    parser.add_argument("--source", "-s", default="0",
                        help="摄像头序号(0)、图片/视频文件路径、或 rtsp:// 流地址")
    parser.add_argument("--config", "-c", default=None, help="配置文件路径")
    parser.add_argument("--conf", type=float, default=None, help="覆盖配置中的置信度阈值")
    parser.add_argument("--no-sound", action="store_true", help="关闭声音报警")
    parser.add_argument("--output", "-o", default=None, help="结果视频保存路径（视频/流模式）")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.conf is not None:
        cfg["model"]["confidence"] = args.conf
    if args.no_sound:
        cfg["alert"]["sound"] = False

    detector = PersonDetector(
        cfg["model"]["weights"],
        confidence=cfg["model"]["confidence"],
        device=cfg["model"].get("device", ""),
    )
    alerter = Alerter(
        cfg["alert"]["log_file"],
        cfg["alert"]["snapshot_dir"],
        cooldown=cfg["alert"].get("cooldown", 5),
        save_snapshot=cfg["alert"].get("save_snapshot", True),
        sound=cfg["alert"].get("sound", True),
    )

    source = resolve_source(args.source)
    if is_image_source(source):
        run_image(source, detector, alerter, cfg)
    else:
        run_stream(source, detector, alerter, cfg, args.output)
    return 0
