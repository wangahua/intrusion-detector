"""配置加载：读取 config.yaml，并把相对路径解析为基于项目根目录的绝对路径。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = PROJECT_ROOT / "config.yaml"


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    path = Path(config_path) if config_path else DEFAULT_CONFIG
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    with open(path, "r", encoding="utf-8") as f:
        cfg: dict[str, Any] = yaml.safe_load(f) or {}

    model_cfg = cfg.setdefault("model", {})
    weights = model_cfg.get("weights", "models/yolov8n.pt")
    if not Path(weights).is_absolute():
        model_cfg["weights"] = str(PROJECT_ROOT / weights)

    alert_cfg = cfg.setdefault("alert", {})
    for key, default in (("log_file", "logs/alerts.log"), ("snapshot_dir", "alerts")):
        value = alert_cfg.get(key, default)
        if not Path(value).is_absolute():
            alert_cfg[key] = str(PROJECT_ROOT / value)
    return cfg
