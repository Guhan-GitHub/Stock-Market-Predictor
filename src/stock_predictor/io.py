from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import joblib


@dataclass(frozen=True)
class ModelArtifact:
    model_type: str
    ticker: str
    start: str
    end: str
    features: list[str]
    target: str
    created_at_utc: str
    train_rows: int
    test_rows: int
    metrics: Dict[str, Any]


def save_joblib(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, path)


def load_joblib(path: Path) -> Any:
    return joblib.load(path)


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")


def save_artifact_json(path: Path, artifact: ModelArtifact) -> None:
    save_json(path, asdict(artifact))


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def try_load_latest_model(models_dir: Path, ticker: str) -> Optional[Path]:
    candidates = sorted(models_dir.glob(f"{ticker.upper()}_*.joblib"), key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0] if candidates else None

