from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import dataclass
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any, Dict, List, Mapping, Tuple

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
    repo_dir: Path
    env_mismatches: Tuple[str, ...]

    @property
    def model_artifact(self) -> str:
        return self.config["model"]["artifact"]

    @property
    def sha256(self) -> str:
        return self.config["artifacts"][self.model_artifact]["sha256"]

    @property
    def stamp(self) -> Dict[str, str]:
        return {
            "sha256_8": self.sha256[:8],
            "exported_at": str(self.config["model"].get("exported_at", "unknown")),
            "schema": str(self.config.get("schema_version", "1")),
        }


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_config(repo_dir: Path) -> Dict[str, Any]:
    path = repo_dir / CONFIG_REL
    if not path.is_file():
        raise ArtifactError("config_missing", str(path))
    try:
        with open(path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
    except json.JSONDecodeError as exc:
        raise ArtifactError("config_corrupt", str(exc)) from exc
    for key in ("model", "artifacts", "operating_points", "bands", "inputs", "population"):
        if key not in cfg:
            raise ArtifactError("config_corrupt", f"缺少字段 {key}")
    return cfg


def verify_artifacts(cfg: Mapping[str, Any], repo_dir: Path) -> None:
    for name, meta in cfg["artifacts"].items():
        path = repo_dir / ARTIFACT_DIR / name
        if not path.is_file():
            raise ArtifactError("artifact_missing", name)
        data = path.read_bytes()
        if "bytes" in meta and len(data) != int(meta["bytes"]):
            raise ArtifactError("artifact_size_mismatch", name)
        digest = hashlib.sha256(data).hexdigest()
        if digest != meta["sha256"]:
            raise ArtifactError("artifact_hash_mismatch", name)


def check_env(cfg: Mapping[str, Any]) -> Tuple[str, ...]:
    env = cfg.get("env", {})
    mismatches: List[str] = []

    expected_python = env.get("python")
    if expected_python:
        allowed = expected_python if isinstance(expected_python, (list, tuple)) else [expected_python]
        allowed = [str(item) for item in allowed]
        actual_python = f"{sys.version_info.major}.{sys.version_info.minor}"
        if actual_python not in allowed:
            reference = env.get("python_reference", "")
            mismatches.append(
                f"python: {actual_python} 不在允许集合 {allowed} 内"
                + (f"（论文环境 {reference}）" if reference else "")
            )

    for package in ("scikit-learn", "catboost"):
        expected = env.get(package)
        if not expected:
            continue
        try:
            actual = importlib_metadata.version(package)
        except importlib_metadata.PackageNotFoundError:
            mismatches.append(f"{package}: 未安装 (期望 {expected})")
            continue
        if actual != expected:
            mismatches.append(f"{package}: {actual} != {expected}")
    if mismatches and env.get("strict", True):
        raise ArtifactError("env_mismatch", " | ".join(mismatches))
    return tuple(mismatches)


def _load_model(path: Path):
    try:
        from sklearn.exceptions import InconsistentVersionWarning
    except Exception:
        InconsistentVersionWarning = None

    import warnings

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            model = joblib.load(path)
        except Exception as exc:
            raise ArtifactError("model_unloadable", f"{type(exc).__name__}: {exc}") from exc

    if InconsistentVersionWarning is not None:
        offenders = [w for w in caught if issubclass(w.category, InconsistentVersionWarning)]
        if offenders:
            raise ArtifactError(
                "artifact_version_mismatch",
                "工件由不同版本的 scikit-learn 序列化；请按 requirements.txt 部署（版本须与 config/env 一致）",
            )
    return model


def load_bundle(repo_dir: str | Path | None = None) -> Bundle:
    root = Path(repo_dir) if repo_dir is not None else Path(__file__).resolve().parent
    cfg = load_config(root)
    verify_artifacts(cfg, root)
    env_mismatches = check_env(cfg)

    from preprocess import load_params

    params_path = root / PARAMS_REL
    if not params_path.is_file():
        raise ArtifactError("artifact_missing", PARAMS_REL.as_posix())
    params = load_params(params_path)

    model_path = root / ARTIFACT_DIR / cfg["model"]["artifact"]
    model = _load_model(model_path)

    n_features = getattr(model, "n_features_in_", None)
    expected = int(cfg["model"].get("n_features", 16))
    if n_features != expected:
        raise ArtifactError("feature_count_mismatch", f"{n_features} != {expected}")
    if len(params["features"]) != expected:
        raise ArtifactError("feature_count_mismatch", "preprocess_params.json")

    return Bundle(config=cfg, params=params, model=model, repo_dir=root,
                  env_mismatches=env_mismatches)
