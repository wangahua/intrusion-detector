# 人员入侵预警系统（Intrusion Detector）

基于 **YOLOv8 深度学习目标检测**的人员入侵预警项目：实时识别画面中的"人"，当人员进入警戒区域时自动触发报警，支持本地摄像头、图片/视频文件和 RTSP 网络监控流三种输入。

## 功能特性

- 🎯 **精准识别**：YOLOv8 只检测"人"，过滤光影变化、树枝晃动、动物等传统运动检测的常见误报
- 📷 **三种输入源**：本地摄像头、图片/视频文件、RTSP/HTTP 网络流，一条命令切换
- 🟧 **警戒区域（ROI）**：可自定义画面中的矩形警戒区，人员进入才报警
- 🔔 **多种报警方式**：画面红框标注、报警截图、日志记录、声音蜂鸣
- ⏱️ **报警冷却**：可配置最小报警间隔，避免持续刷屏
- 💻 **CPU 可运行**：默认使用轻量模型 yolov8n，无需 GPU 也能实时检测

## 效果展示

对示例图片 `assets/bus.jpg` 的检测结果：准确识别 3 名人员并触发预警。

![检测结果](assets/bus_result.jpg)

## 项目结构

```
intrusion-detector/
├── run.py               # 便捷启动入口
├── config.yaml          # 全局配置（模型、报警、ROI）
├── requirements.txt     # 依赖清单
├── src/
│   ├── main.py          # 主程序：参数解析、流程编排
│   ├── detector.py      # YOLO 检测封装
│   ├── alerter.py       # 报警：截图 / 日志 / 声音 / 冷却
│   ├── video_source.py  # 视频源适配
│   └── config.py        # 配置加载
├── models/              # 模型文件（不入库，自动/手动下载）
├── assets/              # 测试图片与示例结果
├── alerts/              # 报警截图（运行时生成）
└── logs/                # 报警日志（运行时生成）
```

## 环境要求

- Python 3.9 ~ 3.12
- 依赖库：ultralytics、opencv-python、torch（CPU 版即可）、numpy、PyYAML

## 安装

```bash
# 1. 克隆项目
git clone https://github.com/wangahua/intrusion-detector.git
cd intrusion-detector

# 2. 安装依赖
pip install -r requirements.txt
```

模型文件 `models/yolov8n.pt` 首次运行时会自动下载；若网络无法访问 GitHub，可手动下载后放入 `models/` 目录：

> https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt

## 快速开始

```bash
# 本地摄像头实时检测（0 为摄像头序号）
python run.py --source 0

# 检测单张图片，结果保存为 *_result.jpg
python run.py --source assets/bus.jpg

# 检测视频文件
python run.py --source video.mp4

# RTSP 网络监控流
python run.py --source rtsp://admin:password@192.168.1.10:554/stream

# 保存检测结果视频
python run.py --source 0 --output output.mp4

# 关闭声音 / 临时调整置信度
python run.py --source 0 --no-sound --conf 0.6
```

视频/摄像头模式下，按 **q** 键退出。

## 配置说明（config.yaml）

| 配置项 | 说明 |
|---|---|
| `model.weights` | 模型文件路径 |
| `model.confidence` | 置信度阈值，越高越严格，默认 0.5 |
| `model.device` | 留空自动选择；`cpu` 强制 CPU，`0` 使用第一块 NVIDIA 显卡 |
| `alert.cooldown` | 两次报警最小间隔（秒），默认 5 |
| `alert.save_snapshot` | 是否保存报警截图 |
| `alert.sound` | 是否声音报警（非 Windows 自动跳过） |
| `roi` | 归一化警戒区 `[x1, y1, x2, y2]`，取值 0~1；留空 `[]` 表示整幅画面 |

ROI 示例（只警戒画面中间区域）：

```yaml
roi: [0.25, 0.2, 0.75, 0.95]
```

## 报警产物

- **截图**：`alerts/alert_YYYYMMDD_HHMMSS.jpg`
- **日志**：`logs/alerts.log`，记录时间、来源、人数、置信度和截图路径

## 常见问题

1. **CPU 运行卡顿？** 保持默认的 yolov8n 模型，并适当提高 `confidence`；有 NVIDIA 显卡可将 `device` 设为 `0`。
2. **误报较多？** 提高置信度阈值，或设置 ROI 缩小警戒范围。
3. **模型下载失败？** 多为网络原因，按上文手动下载模型放入 `models/` 即可。

## 许可证

MIT
