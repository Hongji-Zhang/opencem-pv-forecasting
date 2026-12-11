"""转变分析的单元测试：状态分类、误差减少的占比和按天重抽。"""

import numpy as np
import pandas as pd

from src import transition_analysis as ta


def make_rows() -> pd.DataFrame:
    """两天、每天四个样本，四类状态各出现两次。"""
    times = pd.to_datetime(
        ["2026-06-21 10:00", "2026-06-21 10:05", "2026-06-21 10:10", "2026-06-21 10:15",
         "2026-06-22 10:00", "2026-06-22 10:05", "2026-06-22 10:10", "2026-06-22 10:15"]
    ).tz_localize("Asia/Shanghai")
    return pd.DataFrame({
        "target_time": times,
        "issue_soc": [50, 50, 99, 99] * 2,
        "target_soc": [50, 99, 99, 50] * 2,
        "actual": [100.0] * 8,
        # 持续性误差：10、40、20、0；LightGBM 误差：5、10、10、0。
        "persistence": [110, 140, 120, 100] * 2,
        "lightgbm": [105, 110, 110, 100] * 2,
    })


def test_state_pair_labels_and_missing():
    issue = pd.Series([10, 96, 96, np.nan])
    target = pd.Series([96, 96, 10, 50])
    pairs = ta.state_pair(issue, target)
    assert pairs.tolist()[:3] == ["free→full", "full→full", "full→free"]
    assert pd.isna(pairs.iloc[3])


def test_threshold_is_inclusive():
    pairs = ta.state_pair(pd.Series([95.0]), pd.Series([94.9]))
    assert pairs.iloc[0] == "full→free"


def test_shares_sum_to_one_and_match_hand_calculation():
    table = ta.decompose(make_rows()).set_index("state")
    # 每天的减少量：5 + 30 + 10 + 0 = 45。
    assert np.isclose(table["reduction_share"].sum(), 1.0)
    assert np.isclose(table.loc["free→full", "reduction_share"], 30 / 45)
    assert np.isclose(table.loc["free→free", "persistence_mae_w"], 10.0)
    assert table.loc["full→full", "n_samples"] == 2


def test_bootstrap_identical_days_gives_degenerate_interval():
    # 两天完全一样，任何重抽的占比都等于点估计。
    ci = ta.bootstrap_shares(make_rows()).set_index("state")
    assert np.isclose(ci.loc["free→full", "share_ci_low"], 30 / 45)
    assert np.isclose(ci.loc["free→full", "share_ci_high"], 30 / 45)
