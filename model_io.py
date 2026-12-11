from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

import joblib

CONFIG_REL = Path("config") / "model_config.json"
PARAMS_REL = Path("saved_models") / "preprocess_params.json"
ARTIFACT_DIR = "saved_models"


class ArtifactError(RuntimeError):
    def __init__(self, code: str, detail: str = ""):
        self.code = code
        self.detail = detail
        super().__init__(f"{code}: {detail}" if detail else code)


@dataclass(frozen=True)
class Bundle:
    config: Dict[str, Any]
    params: Dict[str, Any]
    model: Any
    sha256: str

    @property
    def stamp(self) -> Dict[str, str]:
        return {
            "sha256_8": self.sha256[:8],
            "exported_at": str(self.config["model"].get("exported_at", "")),
        }


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_bundle(repo_dir: str | Path | None = None) -> Bundle:
    root = Path(repo_dir) if repo_dir is not None else Path(__file__).resolve().parent

    config_path = root / CONFIG_REL
    if not config_path.is_file():
        raise ArtifactError("config_missing", CONFIG_REL.as_posix())
    try:
        config = json.loads(config_path.read_text("utf-8"))
    except Exception as exc:
        raise ArtifactError("config_unreadable", type(exc).__name__) from exc

    artifact_path = root / ARTIFACT_DIR / config["model"]["artifact"]
    params_path = root / PARAMS_REL
    for path in (artifact_path, params_path):
        if not path.is_file():
            raise ArtifactError("artifact_missing", path.name)

    from preprocess import load_params

    params = load_params(params_path)
    try:
        model = joblib.load(artifact_path)
    except Exception as exc:
        print(f"[irp] model load failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise ArtifactError("model_unloadable", type(exc).__name__) from exc

    return Bundle(config=config, params=params, model=model, sha256=sha256_file(artifact_path))
