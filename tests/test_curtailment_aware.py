"""核对限发特征、组合公式，以及训练与预测的时间边界。

运行：.venv/bin/python -m pytest tests/test_curtailment_aware.py -q
"""

import numpy as np
import pandas as pd
import pytest

from src.config import TIMEZONE
from src.curtailment_aware import (
    add_censor_context,
    add_state_features,
    augment_censored_training,
    combine_predictions,
    fit_censored_eval_state,
    fit_curtailment_offset,
    free_ratio_history,
    make_censor_aware_features,
    make_censored_eval_features,
    make_masked_features,
    predict_recent_output,
)
from src.dataset import INTERVAL
from src.features import LAG_COLUMNS, make_features


@pytest.fixture
def data() -> pd.DataFrame:
    times = pd.date_range("2026-06-21 11:00", periods=24, freq=INTERVAL, tz=TIMEZONE)
    return pd.DataFrame({
        "pv1power": 100.0 + np.arange(len(times)),
        "battsoc": 80.0,
        "outsumw": 70.0,
        "battery_power_w": 0.0,
        "solar_elevation": 40.0,
        "split": "validation",
        "is_day": True,
        "regime": "offgrid",
        "curtailment": "free",
    }, index=times)


def make_state_table(data: pd.DataFrame, horizon: int) -> pd.DataFrame:
    table = add_state_features(make_features(data, horizon), data, horizon)
    # 晴空辐照不依赖 SOC，这里用固定值专门测试掩码。
    table["cs_target"] = 600.0
    return table


def test_masked_lags_count_and_latest_free_lag(data: pd.DataFrame) -> None:
    horizon = 3
    prediction_time = data.index[11]
    target_time = prediction_time + horizon * INTERVAL
    for k, soc in ((0, 95.0), (1, 99.0), (2, np.nan), (3, 94.9), (11, 96.0)):
        data.loc[prediction_time - k * INTERVAL, "battsoc"] = soc

    table = make_state_table(data, horizon)
    masked = make_masked_features(table).loc[target_time]

    assert masked[["lag_0", "lag_1", "lag_11"]].isna().all()
    assert masked["lag_3"] == data.loc[prediction_time - 3 * INTERVAL, "pv1power"]
    assert masked["n_curtailed_lags"] == 3
    # SOC 缺失的 lag_2 不能当作已知不限发，最近的不限发值来自 lag_3。
    assert masked["last_free_lag"] == masked["lag_3"]
    assert masked["cs_target"] == 600.0
    # 掩码只用于可发功率模型，分类器仍使用当前实测功率。
    assert table.loc[target_time, "lag_0"] == data.loc[prediction_time, "pv1power"]
    assert table.loc[target_time, "soc_lag_0"] == 95.0
    assert table.loc[target_time, "soc_slope"] == 15.0
    assert table.loc[target_time, "pv_minus_load_0"] == 41.0

    data.loc[:prediction_time, "battsoc"] = 100.0
    all_curtailed = make_masked_features(make_state_table(data, horizon)).loc[target_time]
    assert all_curtailed[LAG_COLUMNS].isna().all()
    assert all_curtailed["n_curtailed_lags"] == 12
    assert pd.isna(all_curtailed["last_free_lag"])


@pytest.mark.parametrize(
    ("method", "expected"),
    [
        ("structured_expect", [100.0, 40.0, 70.0, 69.994, 100.0]),
        ("structured_hard", [100.0, 40.0, 100.0, 40.0, 100.0]),
    ],
)
def test_combination_formula(method: str, expected: list[float]) -> None:
    a_hat = np.array([100.0, 100.0, 100.0, 100.0, 100.0])
    # 硬切换在 0.5 时不限发，刚超过 0.5 就切到限发输出。
    p_hat = np.array([0.0, 1.0, 0.5, 0.5001, 1.0])
    c_hat = np.array([40.0, 40.0, 40.0, 40.0, 150.0])
    np.testing.assert_allclose(combine_predictions(a_hat, p_hat, c_hat, method), expected)


def test_offset_uses_only_curtailed_daytime_training_rows() -> None:
    table = pd.DataFrame({
        "split": ["train"] * 5 + ["validation", "test"],
        "is_day": [True, True, True, True, False, True, True],
        "curtailment": ["curtailed"] * 3 + ["free"] + ["curtailed"] * 3,
        "actual": [230.0, 290.0, 185.0, 999.0, 999.0, 999.0, 999.0],
        "load_0": 200.0,
    })
    assert fit_curtailment_offset(table) == 30.0  # 中位数取自 30、90、-15 W。

    heldout = table["split"].isin(["validation", "test"])
    table.loc[heldout, ["actual", "load_0"]] = [-2000.0, 5000.0]
    assert fit_curtailment_offset(table) == 30.0


@pytest.mark.parametrize(("most_recent_lag", "expected_offset"), [(0, -88.0), (2, -15.0)])
def test_recent_output_uses_latest_observed_curtailed_offset(
    data: pd.DataFrame, most_recent_lag: int, expected_offset: float,
) -> None:
    horizon = 3
    prediction_time = data.index[12]
    target_time = prediction_time + horizon * INTERVAL
    latest = prediction_time - most_recent_lag * INTERVAL
    older = prediction_time - 11 * INTERVAL
    data.loc[older, ["battsoc", "outsumw", "curtailment"]] = [99.0, 300.0, "curtailed"]
    data.loc[latest, ["battsoc", "outsumw", "curtailment"]] = [95.0, 125.0, "curtailed"]
    data.loc[prediction_time, "outsumw"] = 200.0

    before = make_state_table(data, horizon).loc[[target_time]]
    changed = data.copy()
    future = changed.index > prediction_time
    changed.loc[future, ["pv1power", "outsumw", "battsoc", "curtailment"]] = [
        999.0, 123.0, 100.0, "curtailed",
    ]
    after = make_state_table(changed, horizon).loc[[target_time]]

    # 最近一次限发要用那一刻的负载算偏移，再加到发出预测时的负载上。
    assert before.at[target_time, "last_curtailed_offset"] == expected_offset
    assert before.at[target_time, "n_curtailed_lags"] == 2
    expected = 200.0 + expected_offset
    assert predict_recent_output(before, -54.0).at[target_time] == expected
    assert after.at[target_time, "actual"] != before.at[target_time, "actual"]
    columns = ["last_curtailed_offset", "n_curtailed_lags"]
    pd.testing.assert_frame_equal(before[columns], after[columns], check_exact=True)
    assert predict_recent_output(after, -54.0).at[target_time] == expected


def test_recent_output_falls_back_when_no_curtailed_lag(data: pd.DataFrame) -> None:
    horizon = 3
    prediction_time = data.index[12]
    target_time = prediction_time + horizon * INTERVAL
    data.loc[prediction_time, "outsumw"] = 180.0
    # lag_12 已经太旧，目标时刻则还没到，两笔限发都不能用。
    outside = [prediction_time - 12 * INTERVAL, target_time]
    data.loc[outside, ["battsoc", "curtailment"]] = [100.0, "curtailed"]

    table = make_state_table(data, horizon).loc[[target_time]]
    assert table.at[target_time, "n_curtailed_lags"] == 0
    assert pd.isna(table.at[target_time, "last_curtailed_offset"])
    assert predict_recent_output(table, -27.5).at[target_time] == 152.5


@pytest.mark.parametrize("horizon", [1, 3, 6, 12])
def test_future_soc_does_not_affect_model_features(data: pd.DataFrame, horizon: int) -> None:
    prediction_time = data.index[11]
    target_time = prediction_time + horizon * INTERVAL
    before = make_state_table(data, horizon)

    changed = data.copy()
    future = changed.index > prediction_time
    changed.loc[future, "battsoc"] = 100.0
    changed.loc[future, "curtailment"] = "curtailed"
    after = make_state_table(changed, horizon)

    assert before.loc[target_time, "curtailment"] != after.loc[target_time, "curtailment"]
    pd.testing.assert_series_equal(
        make_masked_features(before).loc[target_time],
        make_masked_features(after).loc[target_time],
        check_exact=True,
    )
    classifier_features = [f"soc_lag_{k}" for k in range(6)] + ["soc_slope", "pv_minus_load_0"]
    pd.testing.assert_series_equal(
        before.loc[target_time, classifier_features], after.loc[target_time, classifier_features],
        check_exact=True,
    )


@pytest.fixture
def censor_data(data: pd.DataFrame) -> pd.DataFrame:
    # 补够 36 步历史，并给第一条测试目标加一笔昨日同时刻的读数。
    times = pd.date_range(data.index[0], periods=48, freq=INTERVAL)
    extended = data.reindex(times, method="ffill")
    extended["pv1power"] = 100.0 + np.arange(len(times))
    yesterday = times[-5] - pd.Timedelta(days=1)
    extended.loc[yesterday] = extended.iloc[0]
    extended.loc[yesterday, "pv1power"] = 75.0
    return extended.sort_index()


def make_censor_test_inputs(data: pd.DataFrame, cs_target: pd.Series, horizon: int):
    table = add_state_features(make_features(data, horizon), data, horizon)
    table["cs_target"] = cs_target
    table = add_censor_context(table, data, cs_target, horizon)
    return table, free_ratio_history(data, cs_target, horizon, a=0.5)


def test_censor_aware_keeps_load_and_mode_but_excludes_battery_inputs(censor_data: pd.DataFrame) -> None:
    horizon = 3
    targets = censor_data.index[-5:]
    cs_target = pd.Series(400.0, index=censor_data.index)
    table, ratios = make_censor_test_inputs(censor_data, cs_target, horizon)
    rows, history = table.loc[targets], ratios.loc[targets]

    features = make_censor_aware_features(rows, history)
    augmented, _ = augment_censored_training(rows, history)

    assert {"soc_0", "batt_power_0"}.isdisjoint(features.columns)
    assert {"load_0", "is_offgrid"}.issubset(features.columns)
    pd.testing.assert_index_equal(augmented.columns, features.columns)


def test_censor_aware_features_use_only_eligible_past_readings(censor_data: pd.DataFrame) -> None:
    horizon = 3
    target = censor_data.index[-5]
    prediction = target - horizon * INTERVAL
    oldest = prediction - 36 * INTERVAL
    recently_limited = (censor_data.index > oldest) & (censor_data.index < prediction)
    yesterday = target - pd.Timedelta(days=1)
    censor_data.loc[recently_limited | (censor_data.index == yesterday), ["battsoc", "curtailment"]] = [
        95.0, "curtailed",
    ]
    cs_target = pd.Series(400.0, index=censor_data.index)
    cs_target.loc[[oldest, target]] = [20.0, 600.0]
    table, ratios = make_censor_test_inputs(censor_data, cs_target, horizon)
    features = make_censor_aware_features(table.loc[[target]], ratios.loc[[target]]).loc[target]

    assert features["lag_0"] == censor_data.at[prediction, "pv1power"]
    assert features[LAG_COLUMNS[1:]].isna().all()
    assert pd.isna(features["yesterday"])
    assert features["n_curtailed_lags"] == 11
    assert features["cs_now"] == 400.0
    assert features["cs_target"] == 600.0
    # 当前观测虽然不限发，比值仍只回看严格早于预测时刻的 1 到 36 步。
    assert features["steps_since_free"] == 36
    assert features["last_free_ratio"] == pytest.approx(censor_data.at[oldest, "pv1power"] / 10.0)

    cs_target.loc[oldest] = 19.9
    table, ratios = make_censor_test_inputs(censor_data, cs_target, horizon)
    features = make_censor_aware_features(table.loc[[target]], ratios.loc[[target]]).loc[target]
    # 低于 20 的观测不用，37 步前也不在窗口内。
    assert features["steps_since_free"] == 37
    assert pd.isna(features["last_free_ratio"])


def test_censored_augmentation_keeps_labels_and_recalculates_history(censor_data: pd.DataFrame) -> None:
    horizon = 3
    targets = censor_data.index[[-5, -1]]
    predictions = targets - horizon * INTERVAL
    # 种子 0 的前两条副本遮 11 步和 8 步。实际限发里各放一笔在遮罩内、一笔在外。
    for prediction, already_censored in zip(predictions, ((1, 11), (2, 8))):
        limited = [prediction - lag * INTERVAL for lag in already_censored]
        censor_data.loc[limited, ["battsoc", "curtailment"]] = [95.0, "curtailed"]
    censor_data["split"] = "train"
    cs_target = pd.Series(400.0, index=censor_data.index)
    table, ratios = make_censor_test_inputs(censor_data, cs_target, horizon)
    training = table.loc[targets]
    history = ratios.loc[targets]
    x, y = augment_censored_training(training, history)

    assert len(x) == len(y) == 2 * len(training)
    np.testing.assert_array_equal(y, np.tile(training["actual"].to_numpy(), 2))
    clean = make_censor_aware_features(training, history).reset_index(drop=True)
    pd.testing.assert_frame_equal(x.iloc[:len(training)].reset_index(drop=True), clean, check_exact=True)

    for index, (depth, prediction) in enumerate(zip((11, 8), predictions)):
        copy = x.iloc[len(training) + index]
        assert copy[LAG_COLUMNS[:depth]].isna().all()
        # 刚在遮罩外的 lag 也已经实际限发，不可作为最近不限发点。
        assert copy["n_curtailed_lags"] == depth + 1
        assert copy["steps_since_free"] == depth + 1
        free_time = prediction - (depth + 1) * INTERVAL
        assert copy["last_free_ratio"] == pytest.approx(censor_data.at[free_time, "pv1power"] / 200.0)

    assert x.iloc[len(training)]["yesterday"] == 75.0


def test_censored_evaluation_masks_history_but_never_changes_targets(censor_data: pd.DataFrame) -> None:
    horizon = 3
    target = censor_data.index[-5]
    prediction = target - horizon * INTERVAL
    cs_target = pd.Series(400.0, index=censor_data.index)
    table, ratios = make_censor_test_inputs(censor_data, cs_target, horizon)
    row = table.loc[[target]].copy()
    original = row.copy()
    censored_state = {"soc_0": 98.0, "batt_power_0": -3.0}
    features = make_censored_eval_features(row, ratios.loc[[target]], censored_state)

    assert original.at[target, "yesterday"] == 75.0
    assert original.loc[target, LAG_COLUMNS].notna().all()
    for candidate in ("A_plain", "A_masked", "A_censor_aware"):
        assert features[candidate].loc[target, LAG_COLUMNS + ["yesterday"]].isna().all()
        assert "actual" not in features[candidate]
    assert pd.isna(features["A_masked"].at[target, "last_free_lag"])
    assert features["A_masked"].at[target, "n_curtailed_lags"] == 12
    assert features["A_censor_aware"].at[target, "n_curtailed_lags"] == 12
    assert features["A_censor_aware"].at[target, "steps_since_free"] == 12
    free_time = prediction - 12 * INTERVAL
    assert features["A_censor_aware"].at[target, "last_free_ratio"] == pytest.approx(
        censor_data.at[free_time, "pv1power"] / 200.0,
    )
    pd.testing.assert_frame_equal(row, original, check_exact=True)

    # 预测发出后即使出现新功率或状态，也只能影响目标值和评估分组，不能反改输入。
    censor_data.loc[censor_data.index > prediction, ["pv1power", "battsoc", "curtailment"]] = [
        999.0, 100.0, "curtailed",
    ]
    changed, ratios = make_censor_test_inputs(censor_data, cs_target, horizon)
    changed_row = changed.loc[[target]].copy()
    changed_features = make_censored_eval_features(changed_row, ratios.loc[[target]], censored_state)
    assert changed_row.at[target, "actual"] == 999.0 != original.at[target, "actual"]
    assert changed_row.at[target, "curtailment"] == "curtailed"
    for candidate in features:
        pd.testing.assert_frame_equal(features[candidate], changed_features[candidate], check_exact=True)


def test_censored_evaluation_uses_train_daytime_curtailed_battery_medians(censor_data: pd.DataFrame) -> None:
    targets = censor_data.index[-9:]
    censor_data.loc[targets, "split"] = ["train"] * 5 + ["validation", "test", "validation", "test"]
    censor_data.loc[targets, "is_day"] = [True, True, True, True, False, True, True, True, True]
    censor_data.loc[targets, "curtailment"] = ["curtailed"] * 3 + ["free"] + ["curtailed"] * 3 + ["free"] * 2
    censor_data.loc[targets, "battsoc"] = [95.0, 100.0, 97.0, 30.0, 99.0, 96.0, 96.0, 70.0, 60.0]
    censor_data.loc[targets, "battery_power_w"] = [-12.0, 6.0, -3.0, 444.0, -99.0, 222.0, 111.0, 440.0, 330.0]
    cs_target = pd.Series(400.0, index=censor_data.index)
    table, ratios = make_censor_test_inputs(censor_data, cs_target, horizon=3)

    # 只取同时满足训练、白天、限发的三笔当时读数，不取提前 3 步的电池状态。
    censored_state = fit_censored_eval_state(censor_data)
    assert censored_state == {"soc_0": 97.0, "batt_power_0": -3.0}

    evaluation = table.loc[targets[-2:]].copy()
    features = make_censored_eval_features(evaluation, ratios, censored_state)
    for candidate in ("A_plain", "A_masked"):
        for column, median in censored_state.items():
            assert features[candidate][column].eq(median).all()
            assert evaluation[column].ne(median).all()

    aware = features["A_censor_aware"]
    ordinary = make_censor_aware_features(evaluation, ratios)
    pd.testing.assert_index_equal(aware.columns, ordinary.columns)
    assert censored_state.keys().isdisjoint(aware.columns)
