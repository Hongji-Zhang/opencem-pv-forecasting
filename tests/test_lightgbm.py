"""用人工特征检查 LightGBM 训练的可复现性和目标时刻划分。

运行：.venv/bin/python -m pytest tests/test_lightgbm.py -q
"""

import numpy as np
import pandas as pd

from src import lightgbm_model
from src.config import TIMEZONE
from src.dataset import assign_splits
from src.features import FEATURE_COLUMNS

HORIZON = 3


def make_feature_rows() -> pd.DataFrame:
    """三组样本有同样的功率关系，各组按目标时刻划分。"""
    samples_per_split = 64
    train_start = "2026-05-31 18:40"
    validation_start = "2026-06-01 00:00"
    test_start = "2026-06-21 00:00"
    ranges = [
        pd.date_range(start, periods=samples_per_split, freq="5min", tz=TIMEZONE)
        for start in (train_start, validation_start, test_start)
    ]
    times = ranges[0].append(ranges[1:]).rename("target_time")
    features = pd.DataFrame(1.0, index=times, columns=FEATURE_COLUMNS)
    recent_power = np.tile(np.linspace(50, 550, samples_per_split), len(ranges))
    features["lag_0"] = recent_power
    features["actual"] = np.where(recent_power < 300, recent_power * 0.4, recent_power * 0.7)
    features["split"] = assign_splits(times)
    validation = features["split"].eq("validation")
    validation_power = features.loc[validation, "actual"]
    # 缩小验证集的功率波动，让误差在达到迭代上限之前就不再下降。
    features.loc[validation, "actual"] = 0.65 * validation_power + 0.35 * validation_power.mean()
    # 两个边界附近也设为白天，以检查是否按目标时刻过滤这些完整样本。
    features["is_day"] = True
    features["regime"] = "offgrid"
    features["curtailment"] = "free"
    return features


def test_lightgbm_predictions_are_exactly_reproducible() -> None:
    features = make_feature_rows()
    params = lightgbm_model.LightGBMConfig("all", "l2", 15, 20)
    first_model, _ = lightgbm_model.fit_final_model(features, params, HORIZON)
    second_model, _ = lightgbm_model.fit_final_model(features, params, HORIZON)
    test_inputs = features.loc[features["split"].eq("test"), FEATURE_COLUMNS]

    first_predictions = first_model.predict(test_inputs)
    second_predictions = second_model.predict(test_inputs)

    assert np.ptp(first_predictions) > 0
    np.testing.assert_array_equal(first_predictions, second_predictions)


def test_final_lightgbm_fit_uses_only_training_targets(monkeypatch) -> None:
    features = make_feature_rows()
    params = lightgbm_model.LightGBMConfig("all", "l2", 15, 20)
    actual_early_stop = lightgbm_model.fit_with_early_stopping
    actual_fit = lightgbm_model.fit_lightgbm
    early_stop_calls = []
    fit_calls = []

    def record_early_stop(training, validation, params):
        early_stop_calls.append((training.index.copy(), validation.index.copy()))
        return actual_early_stop(training, validation, params)

    def record_fit(training, params, n_estimators):
        fit_calls.append((training.index.copy(), n_estimators))
        return actual_fit(training, params, n_estimators)

    monkeypatch.setattr(lightgbm_model, "fit_with_early_stopping", record_early_stop)
    monkeypatch.setattr(lightgbm_model, "fit_lightgbm", record_fit)
    _, best_iteration = lightgbm_model.fit_final_model(features, params, HORIZON)

    # 核对早停和最终拟合各自看到的目标时刻，并确认最终拟合使用早停选好的轮数。
    [(early_train_times, validation_times)] = early_stop_calls
    [(final_train_times, n_estimators)] = fit_calls
    expected_train = features.index[features["split"].eq("train")]
    expected_validation = features.index[features["split"].eq("validation")]
    pd.testing.assert_index_equal(early_train_times, expected_train)
    pd.testing.assert_index_equal(validation_times, expected_validation)
    pd.testing.assert_index_equal(final_train_times, expected_train)
    assert 0 < n_estimators == best_iteration < 2000
