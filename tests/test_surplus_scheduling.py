"""验证调度记账、策略公式和验证集选参的时间边界。

运行：.venv/bin/python -m pytest tests/test_surplus_scheduling.py -q
"""

import numpy as np
import pandas as pd
import pytest

from src.config import TIMEZONE
from src.surplus_scheduling import (
    add_surplus,
    decision_inputs,
    energy_account,
    policy_power,
    select_parameters,
    summarize_test_available,
    success_criteria,
)


@pytest.fixture
def policy_frame() -> pd.DataFrame:
    return pd.DataFrame({
        "soc_0": [94.0, 95.0, 99.0, 95.0],
        "load_0": [500.0, 500.0, 600.0, 400.0],
        "clearsky_available": [1500.0, 3000.0, 600.0, 200.0],
        "a_hat": [800.0, 900.0, 3200.0, 300.0],
        "a_hat_cens": [1500.0, 580.0, 5500.0, 400.0],
        "c_hat": [300.0, 500.0, 300.0, 400.0],
        "p_hat": [0.5, 0.25, 1.0, 1.0],
        "s_main": [300.0, 0.0, 1430.0, 20.0],
    }, index=pd.date_range("2026-07-01 10:00", periods=4, freq="5min", tz=TIMEZONE))


def test_energy_account_matches_hand_calculation() -> None:
    load = np.array([0.0, 600.0, 900.0, 960.0])
    surplus = np.array([900.0, 900.0, 300.0, 0.0])
    solar, battery, score = energy_account(load, surplus)

    # 第三个区间是 300 W 光伏加 600 W 电池，分别运行 1/12 小时。
    np.testing.assert_allclose(solar, [0.0, 0.050, 0.025, 0.0])
    np.testing.assert_allclose(battery, [0.0, 0.0, 0.050, 0.080])
    np.testing.assert_allclose(score, [0.0, 0.050, -0.025, -0.080])
    more_penalty = energy_account(load, surplus, penalty=2.0)[2]
    np.testing.assert_allclose(more_penalty, [0.0, 0.050, -0.075, -0.160])


def test_surplus_scales_available_power_before_subtracting_observed_pv() -> None:
    data = pd.DataFrame({
        "battsoc": [94.0, 95.0, 100.0],
        "pv1power": [400.0, 400.0, 1200.0],
        "available_w": [850.0, 850.0, 850.0],
        "clearsky_available": [1200.0, 1200.0, 1200.0],
    })

    result = add_surplus(data)

    # 不限发时即使估计有余量也不记。限发时当天估计和敏感性系数先相乘。
    np.testing.assert_allclose(result["s_main"], [0, 450, 0])
    np.testing.assert_allclose(result["s_low"], [0, 322.5, 0])
    np.testing.assert_allclose(result["s_high"], [0, 600, 0])
    np.testing.assert_allclose(result["s_clear"], [0, 800, 0])


def test_available_power_diagnostic_groups_test_rows_and_pairs_pr25_estimates() -> None:
    frame = pd.DataFrame({
        "split": ["validation"] + ["test"] * 8,
        "battsoc": [100, 95, 96, 100, 98, 94, 94.9, 94, np.nan],
        "a_hat": [9000, 100, 200, 300, np.nan, 400, 800, np.nan, 9000],
        "a_hat_cens": [9000, 600, 900, 1200, np.nan, 1200, 1600, np.nan, 9000],
        "available_w": [9000, 1300, 1700, np.nan, 1700, 1250, np.nan, 1, 9000],
    })

    # 预测和 PR #25 都有结果时才能成对比较。缺少 PR #25 的行仍计入预测中位数。
    expected = pd.DataFrame({
        "split": ["test", "test"],
        "horizon": [1, 1],
        "curtailment": ["curtailed", "free"],
        "n_predictions": [3, 2],
        "a_hat_median_w": [200.0, 600.0],
        "a_hat_cens_median_w": [900.0, 1400.0],
        "n_paired": [2, 1],
        "a_hat_cens_paired_median_w": [750.0, 1200.0],
        "pr25_available_paired_median_w": [1500.0, 1250.0],
    })
    pd.testing.assert_frame_equal(summarize_test_available(frame), expected, check_exact=True)


def test_policy_formulas_and_power_limits(policy_frame: pd.DataFrame) -> None:
    np.testing.assert_array_equal(policy_power(policy_frame, "reactive", 500), [0, 500, 500, 500])
    # 晴空策略受预测时刻 SOC 限制，结构化策略只用预测的限发概率和余量。
    np.testing.assert_array_equal(policy_power(policy_frame, "clearsky", 0.5), [0, 1000, 0, 0])
    np.testing.assert_array_equal(policy_power(policy_frame, "structured_v1", 0.5), [125, 50, 1000, 0])
    np.testing.assert_array_equal(policy_power(policy_frame, "structured_cens", 0.5), [300, 10, 1000, 0])


@pytest.mark.parametrize("penalty", [0.5, 1.0, 2.0])
def test_oracle_uses_no_battery_and_bounds_every_policy(
    policy_frame: pd.DataFrame, penalty: float,
) -> None:
    surplus = policy_frame["s_main"].to_numpy()
    oracle = policy_power(policy_frame, "oracle")
    np.testing.assert_array_equal(oracle, [300, 0, 1000, 20])
    _, battery, oracle_score = energy_account(oracle, surplus, penalty=penalty)
    assert np.all(battery == 0.0)

    for policy, parameter in (
        ("none", None), ("reactive", 500), ("clearsky", 0.5),
        ("structured_v1", 0.5), ("structured_cens", 0.5),
    ):
        load = policy_power(policy_frame, policy, parameter)
        _, _, score = energy_account(load, surplus, penalty=penalty)
        assert np.all(score <= oracle_score)
        if policy == "none":
            assert np.all(score == 0.0)


def test_reactive_uses_prediction_time_soc_not_target_soc() -> None:
    times = pd.date_range("2026-07-01 10:00", periods=3, freq="5min", tz=TIMEZONE)
    data = pd.DataFrame({"battsoc": [96.0, 90.0, 100.0], "outsumw": [300.0, 400.0, 500.0]}, index=times)
    target_times = times[1:2]

    def aligned_frame(source: pd.DataFrame) -> pd.DataFrame:
        return decision_inputs(source, target_times).join(source[["battsoc", "outsumw"]])

    before = aligned_frame(data)
    assert before.at[times[1], "soc_0"] == 96.0
    assert before.at[times[1], "load_0"] == 300.0
    np.testing.assert_array_equal(policy_power(before, "reactive", 500), [500])

    # 目标时刻跨过 95% 门槛，不能改变五分钟前已做的决定。
    changed = data.copy()
    changed.loc[times[1], ["battsoc", "outsumw"]] = [100.0, 999.0]
    after = aligned_frame(changed)
    assert before.at[times[1], "battsoc"] != after.at[times[1], "battsoc"]
    np.testing.assert_array_equal(policy_power(after, "reactive", 500), [500])

    # 相反，改动真正可见的预测时刻 SOC，策略应该随之关闭负载。
    changed.at[times[0], "battsoc"] = 94.0
    np.testing.assert_array_equal(policy_power(aligned_frame(changed), "reactive", 500), [0])


def test_parameter_selection_uses_only_validation() -> None:
    times = pd.DatetimeIndex([
        "2026-06-20 10:00", "2026-06-20 10:05", "2026-06-21 10:00",
        "2026-06-21 10:05", "2026-06-21 10:10", "2026-06-21 10:15",
    ], tz=TIMEZONE)
    frame = pd.DataFrame({
        "split": ["validation"] * 2 + ["test"] * 4,
        "soc_0": 95.0,
        "load_0": 0.0,
        "clearsky_available": 1000.0,
        "a_hat": 1000.0,
        "a_hat_cens": 500.0,
        "c_hat": 0.0,
        "p_hat": 1.0,
        "s_main": [250.0] * 2 + [1000.0] * 4,
    }, index=times)
    chosen, selection = select_parameters(frame)
    # 验证集刚好能供给 250 W。若把测试也混入，原表反而会选到 1000 W。
    assert chosen["reactive"] == 250
    assert chosen["clearsky"] == chosen["structured_v1"] == 0.25
    assert chosen["structured_cens"] == 0.5

    changed = frame.copy()
    changed.loc[changed["split"] == "test", "s_main"] = 0.0
    changed_chosen, changed_selection = select_parameters(changed)
    assert changed_chosen == chosen
    pd.testing.assert_frame_equal(changed_selection, selection, check_exact=True)


def test_success_criteria_keep_same_rule_and_mark_later_rounds_exploratory() -> None:
    ci = pd.DataFrame({
        "comparison": [
            "structured_v1 - reactive", "structured_v1 - clearsky",
            "structured_cens - reactive", "structured_cens - clearsky",
        ],
        "ci_low_kwh_per_day": [0.1, 0.0, 0.1, 0.2],
    })
    policies = success_criteria(ci)["policies"]
    assert not policies["structured_v1"]["passed"]
    assert not policies["structured_v1"]["exploratory"]
    assert policies["structured_cens"]["passed"]
    assert policies["structured_cens"]["exploratory"]
    assert "第 2、3 轮" in policies["structured_cens"]["note"]
    assert "看到前一轮测试集结果之后" in policies["structured_cens"]["note"]
