"""核对晴空实验的离网训练范围和四个变体共用的早停样本。

运行：.venv/bin/python -m pytest tests/test_clearsky_regime.py -q
"""

import lightgbm  # noqa: F401  # 在其他科学计算库之前加载。

import pandas as pd
import pytest

from src import clearsky_regime_check
from src.clearsky_features import CLEARSKY_FEATURE_COLUMNS
from src.config import TIMEZONE
from src.dataset import assign_splits
from src.features import FEATURE_COLUMNS


@pytest.fixture
def features() -> pd.DataFrame:
    times = pd.DatetimeIndex([
        "2026-05-12 12:00",  # 并网训练
        "2026-05-13 12:00",  # 离网训练
        "2026-05-13 22:00",  # 夜间训练
        "2026-06-01 09:00",  # 完整的验证样本
        "2026-06-01 09:05",  # 只有晴空特征缺失
        "2026-06-01 09:10",  # 原有特征缺失
        "2026-06-01 09:15",  # 目标值缺失
        "2026-06-01 22:00",  # 夜间验证
        "2026-06-21 12:00",  # 测试样本
    ], tz=TIMEZONE, name="target_time")
    rows = pd.DataFrame(1.0, index=times, columns=FEATURE_COLUMNS + CLEARSKY_FEATURE_COLUMNS)
    rows["actual"] = 100.0
    rows["split"] = assign_splits(times)
    rows["regime"] = "offgrid"
    rows["is_day"] = True
    rows.loc[times[0], ["regime", "is_offgrid"]] = ["grid", 0.0]
    rows.loc[times[[2, 7]], "is_day"] = False
    rows.loc[times[4], "csi_0"] = float("nan")
    rows.loc[times[5], "yesterday"] = float("nan")
    rows.loc[times[6], "actual"] = float("nan")
    return rows


@pytest.fixture
def fit_calls(monkeypatch, features):
    calls = []

    class RecordingModel:
        best_iteration_ = 5

        def __init__(self, params, n_estimators):
            self.train_scope = params.train_scope

        def fit(self, inputs, actual, *, eval_X=None, eval_y=None, callbacks=None):
            calls.append({
                "scope": self.train_scope,
                "train_X": inputs,
                "train_y": actual,
                "eval_X": eval_X,
                "eval_y": eval_y,
            })
            return self

    # 用记录样本的模型代替建树，检查真实的早停和重训路径。
    monkeypatch.setattr(clearsky_regime_check.lightgbm_model, "make_model", RecordingModel)
    clearsky_regime_check.fit_variants(features, horizon=3)
    return calls


def test_offgrid_variants_fit_only_offgrid_training_rows(features, fit_calls) -> None:
    expected = features.iloc[[1]]
    offgrid_calls = [call for call in fit_calls if call["scope"] == "offgrid"]
    assert len(offgrid_calls) == 4
    for call in offgrid_calls:
        pd.testing.assert_index_equal(call["train_X"].index, expected.index)
        pd.testing.assert_series_equal(call["train_y"], expected["actual"])


def test_all_variants_use_the_same_early_stopping_samples(features, fit_calls) -> None:
    early_calls = [call for call in fit_calls if call["eval_X"] is not None]
    assert len(early_calls) == 4
    assert {(call["scope"], tuple(call["train_X"].columns)) for call in early_calls} == {
        (scope, tuple(columns))
        for scope in ("all", "offgrid")
        for columns in (FEATURE_COLUMNS, FEATURE_COLUMNS + CLEARSKY_FEATURE_COLUMNS)
    }

    # 原有特征齐全就保留，包括只有晴空特征缺失的目标时刻。
    expected = features.iloc[[3, 4]]
    for call in early_calls:
        pd.testing.assert_frame_equal(call["eval_X"], expected[call["train_X"].columns])
        pd.testing.assert_series_equal(call["eval_y"], expected["actual"])
