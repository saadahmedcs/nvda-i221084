from __future__ import annotations

import math
from typing import Any

import pandas as pd


def _to_bar_records(bars: pd.DataFrame | list[dict[str, Any]]) -> list[dict[str, Any]]:
    if isinstance(bars, pd.DataFrame):
        if bars.empty:
            return []
        return bars.to_dict(orient="records")
    return list(bars)


def build_causal_dataset(
    bars: pd.DataFrame | list[dict[str, Any]], min_history: int = 20
) -> tuple[list[list[float]], list[int], list[str]]:
    """Build strictly causal features X, binary next-day targets y, and feature dates.

    Only rows with at least `min_history` prior valid bars (so rolling windows are well-defined)
    and a known next bar (`i < len(records) - 1`) are included in X and y.
    """
    records = _to_bar_records(bars)
    n = len(records)
    if n < min_history + 2:
        return [], [], []

    log_ret_1d: list[float] = [0.0] * n
    for i in range(1, n):
        prev_close = float(records[i - 1]["close"])
        curr_close = float(records[i]["close"])
        log_ret_1d[i] = math.log(curr_close / prev_close)

    features: list[list[float]] = []
    targets: list[int] = []
    dates: list[str] = []

    for i in range(min_history, n - 1):
        c_i = float(records[i]["close"])
        h_i = float(records[i]["high"])
        l_i = float(records[i]["low"])
        v_i = float(records[i]["volume"])

        ret_1d = log_ret_1d[i]
        ret_5d = math.log(c_i / float(records[i - 5]["close"]))
        ret_20d = math.log(c_i / float(records[i - 20]["close"]))
        hl_range = (h_i - l_i) / c_i

        vol_window = log_ret_1d[i - 9 : i + 1]
        mean_r = sum(vol_window) / len(vol_window)
        var_r = sum((x - mean_r) ** 2 for x in vol_window) / len(vol_window)
        vol_10d = math.sqrt(var_r)

        vols = [float(records[j]["volume"]) for j in range(i - 19, i + 1)]
        mean_vol = sum(vols) / len(vols)
        vol_ratio_20d = (v_i / mean_vol) if mean_vol > 0 else 1.0

        next_close = float(records[i + 1]["close"])
        label = 1 if next_close > c_i else 0

        features.append([ret_1d, ret_5d, ret_20d, hl_range, vol_10d, vol_ratio_20d])
        targets.append(label)
        dates.append(str(records[i]["date"]))

    return features, targets, dates


def build_latest_feature_row(
    bars: pd.DataFrame | list[dict[str, Any]], min_history: int = 20
) -> list[float] | None:
    """Compute the feature vector for the latest available bar using only past bars."""
    records = _to_bar_records(bars)
    n = len(records)
    if n < min_history + 1:
        return None

    log_ret_1d: list[float] = [0.0] * n
    for i in range(1, n):
        prev_close = float(records[i - 1]["close"])
        curr_close = float(records[i]["close"])
        log_ret_1d[i] = math.log(curr_close / prev_close)

    i = n - 1
    c_i = float(records[i]["close"])
    h_i = float(records[i]["high"])
    l_i = float(records[i]["low"])
    v_i = float(records[i]["volume"])

    ret_1d = log_ret_1d[i]
    ret_5d = math.log(c_i / float(records[i - 5]["close"]))
    ret_20d = math.log(c_i / float(records[i - 20]["close"]))
    hl_range = (h_i - l_i) / c_i

    vol_window = log_ret_1d[i - 9 : i + 1]
    mean_r = sum(vol_window) / len(vol_window)
    var_r = sum((x - mean_r) ** 2 for x in vol_window) / len(vol_window)
    vol_10d = math.sqrt(var_r)

    vols = [float(records[j]["volume"]) for j in range(i - 19, i + 1)]
    mean_vol = sum(vols) / len(vols)
    vol_ratio_20d = (v_i / mean_vol) if mean_vol > 0 else 1.0

    return [ret_1d, ret_5d, ret_20d, hl_range, vol_10d, vol_ratio_20d]