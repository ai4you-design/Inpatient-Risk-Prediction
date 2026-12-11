from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

import numpy as np

IADL_STEP_YEARS = 3.0
IADL_CHANGE_MIN = -5.0 / IADL_STEP_YEARS
IADL_CHANGE_MAX = 5.0 / IADL_STEP_YEARS


class InputError(ValueError):
    def __init__(self, errors: Sequence[Mapping[str, Any]]):
        self.errors = list(errors)
        super().__init__("; ".join(str(e.get("reason")) for e in self.errors))


def load_params(path: str | Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        params = json.load(f)
    missing = {"features", "binary", "multiclass", "scaler"} - set(params)
    if missing:
        raise ValueError(f"preprocess_params.json 缺少字段: {sorted(missing)}")
    if len(params["features"]) != 16:
        raise ValueError(f"特征数应为 16，实际 {len(params['features'])}")
    return params


def derive_iadl_change(iadl_now: float, iadl_prev: float) -> float:
    change = (float(iadl_now) - float(iadl_prev)) / IADL_STEP_YEARS
    if not (IADL_CHANGE_MIN - 1e-9 <= change <= IADL_CHANGE_MAX + 1e-9):
        raise InputError([{
            "field": "iadl_change",
            "reason": "out_of_range",
            "min": round(IADL_CHANGE_MIN, 6),
            "max": round(IADL_CHANGE_MAX, 6),
        }])
    return change


def _as_choice_number(value: Any) -> float:
    if isinstance(value, bool):
        raise ValueError("bool")
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    if isinstance(value, str):
        return float(value.strip())
    raise ValueError(f"not a number: {value!r}")


def build_matrix(raw: Mapping[str, Any], params: Mapping[str, Any]) -> np.ndarray:
    col: Dict[str, float] = {}

    binary_map = params["binary"]["mapping"]
    for name in params["binary"]["columns"]:
        column_map = binary_map[name]
        value = _as_choice_number(raw[name])
        key = str(int(round(value)))
        if key not in column_map:
            raise InputError([{"field": name, "reason": "not_allowed_value",
                               "allowed": sorted(column_map)}])
        col[name] = float(column_map[key])

    multi = params["multiclass"]
    code = int(round(_as_choice_number(raw[multi["column"]])))
    categories = [int(c) for c in multi["categories"]]
    if code not in categories:
        raise InputError([{"field": multi["column"], "reason": "not_allowed_value",
                           "allowed": categories}])
    prefix = multi["dummy_prefix"]
    for i, category in enumerate(categories, start=1):
        col[f"{prefix}{i}"] = 1.0 if code == category else 0.0

    scaler = params["scaler"]
    for j, name in enumerate(scaler["columns"]):
        col[name] = (float(_as_choice_number(raw[name])) - float(scaler["mean"][j])) \
            / float(scaler["scale"][j])

    features: List[str] = list(params["features"])
    missing = [f for f in features if f not in col]
    if missing:
        raise InputError([{"field": f, "reason": "missing"} for f in missing])
    return np.array([[col[f] for f in features]], dtype=np.float64)


def risk_band(prob: float, operating: Mapping[str, Any]) -> str:
    if prob < float(operating["low_max"]):
        return "low"
    if prob < float(operating["high_min"]):
        return "mid"
    return "high"


def validate_inputs(raw: Mapping[str, Any], inputs_cfg: Mapping[str, Any]) -> List[Dict[str, Any]]:
    errors: List[Dict[str, Any]] = []
    for field, spec in inputs_cfg.items():
        if field not in raw or raw[field] is None:
            errors.append({"field": field, "reason": "missing"})
            continue
        try:
            value = _as_choice_number(raw[field])
        except (TypeError, ValueError):
            errors.append({"field": field, "reason": "not_a_number"})
            continue
        kind = spec.get("type", "float")
        if kind in ("int", "choice") and abs(value - round(value)) > 1e-9:
            errors.append({"field": field, "reason": "not_integer"})
            continue
        choices = spec.get("choices")
        if choices is not None:
            if int(round(value)) not in [int(c) for c in choices]:
                errors.append({"field": field, "reason": "not_allowed_value",
                               "allowed": list(choices)})
            continue
        lo, hi = spec.get("min"), spec.get("max")
        if lo is not None and value < lo - 1e-9:
            errors.append({"field": field, "reason": "out_of_range", "min": lo, "max": hi})
        elif hi is not None and value > hi + 1e-9:
            errors.append({"field": field, "reason": "out_of_range", "min": lo, "max": hi})
    return errors
