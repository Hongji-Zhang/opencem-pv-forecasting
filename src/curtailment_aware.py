"""把光伏预测拆成可发功率、限发概率和限发时的输出，并与第一阶段配对比较。

运行：.venv/bin/python src/curtailment_aware.py
白天沿用第一阶段的太阳高度角 > 5° 定义。夜间直接复制第一阶段 LightGBM
的预测（非负持续性预测，缺测则仍缺测），不单独预测三个组成部分。
另外模拟历史输入被截断，单独选择供调度使用的可发功率估计，不改变 S1。
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, early_stopping
from matplotlib.dates import DateFormatter, HourLocator
from matplotlib.ticker import PercentFormatter
from sklearn.metrics import roc_auc_score

if __package__:
    from . import config, dataset, lightgbm_model, linear_model, offgrid_curtailment
    from .bootstrap import BootstrapMAE, Interval, block_dates, bootstrap_mae
    from .clearsky import interval_clearsky_ghi
    from .features import FEATURE_COLUMNS, LAG_COLUMNS, make_features
else:
    import config
    import dataset
    import lightgbm_model
    import linear_model
    import offgrid_curtailment
    from bootstrap import BootstrapMAE, Interval, block_dates, bootstrap_mae
    from clearsky import interval_clearsky_ghi
    from features import FEATURE_COLUMNS, LAG_COLUMNS, make_features

HORIZONS = lightgbm_model.HORIZONS
MAIN_HORIZON = lightgbm_model.MAIN_HORIZON
OUT_DIR = config.RESULTS_DIR / "curtailment_aware"
HELDOUT_PATH = config.PROCESSED_DIR / "heldout_predictions.parquet"
PREDICTIONS_PATH = config.PROCESSED_DIR / "curtailment_aware_predictions.parquet"
BASE_PARAMS = lightgbm_model.LightGBMConfig("all", "l1", 31, 50)
CURTAILMENT_SOC = 95
SOC_LAG_COLUMNS = [f"soc_lag_{k}" for k in range(len(LAG_COLUMNS))]
CENSOR_HISTORY_STEPS = 36
CENSOR_STATE_COLUMNS = ["soc_0", "batt_power_0"]
CENSOR_BASE_COLUMNS = [column for column in FEATURE_COLUMNS if column not in CENSOR_STATE_COLUMNS]
CENSOR_COLUMNS = CENSOR_BASE_COLUMNS + [
    "n_curtailed_lags", "cs_now", "cs_target", "last_free_ratio", "steps_since_free",
]
CENSORED_CANDIDATES = ("A_plain", "A_masked", "A_censor_aware", "cs_climatology")
CLASSIFIER_COLUMNS = FEATURE_COLUMNS + SOC_LAG_COLUMNS[:6] + ["soc_slope", "pv_minus_load_0"]
LIMITED_COLUMNS = FEATURE_COLUMNS + ["last_curtailed_offset", "n_curtailed_lags"]
COMBINATIONS = ("structured_expect", "structured_hard")
STRUCTURED_MODELS = ("structured", "structured_v1")
KEYS = ["target_time", "horizon"]
METADATA = ["split", "actual", "is_day", "curtailment"]
PREDICTION_COLUMNS = KEYS + METADATA + [
    "persistence", "lightgbm", *STRUCTURED_MODELS, "a_hat", "p_hat", "c_hat", "a_hat_cens",
]

DAY_SUBSETS = ("day", "day_curtailed", "day_free", "day_transition")
SKILL_SUBSETS = ("day", "day_curtailed", "day_free")
POWER_MODELS = ("persistence", "lightgbm", *STRUCTURED_MODELS)
EVAL_MODELS = (*POWER_MODELS, "a_hat")
COMMON_COLUMNS = ("actual", *POWER_MODELS)
SCORE_KEYS = ["split", "horizon", "subset", "model"]
BOOTSTRAP_REPEATS = 2000
BOOTSTRAP_SEED = 0
NONINFERIORITY_MARGIN_W = 3.0
MIN_CLASSIFIER_AUC = 0.9


def add_state_features(table: pd.DataFrame, data: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """在预测时刻及之前查 SOC 和负载，保留原功率供分类器使用。"""
    result = table.copy()
    prediction_times = table.index - horizon * dataset.INTERVAL
    last_offset = np.full(len(result), np.nan)
    n_curtailed_lags = np.zeros(len(result), dtype=int)
    for lag, (soc_column, power_column) in enumerate(zip(SOC_LAG_COLUMNS, LAG_COLUMNS)):
        observations = data[["battsoc", "outsumw"]].reindex(prediction_times - lag * dataset.INTERVAL)
        result[soc_column] = observations["battsoc"].to_numpy()
        curtailed = observations["battsoc"].ge(CURTAILMENT_SOC).fillna(False).to_numpy(dtype=bool)
        # 从 lag_0 往前找，只记录第一个限发点。光伏与负载必须来自同一时刻。
        latest = curtailed & (n_curtailed_lags == 0)
        load = observations["outsumw"].to_numpy()
        last_offset[latest] = result[power_column].to_numpy()[latest] - load[latest]
        n_curtailed_lags += curtailed
    result["last_curtailed_offset"] = last_offset
    result["n_curtailed_lags"] = n_curtailed_lags
    result["soc_slope"] = result["soc_lag_0"] - result["soc_lag_5"]
    result["pv_minus_load_0"] = result["lag_0"] - result["load_0"]
    return result


def make_masked_features(table: pd.DataFrame) -> pd.DataFrame:
    """只在可发功率的输入里遮住已知限发的滞后功率。"""
    features = table[FEATURE_COLUMNS].copy()
    soc = table[SOC_LAG_COLUMNS].astype(float).set_axis(LAG_COLUMNS, axis=1)
    curtailed = soc.ge(CURTAILMENT_SOC)
    free = soc.lt(CURTAILMENT_SOC)
    # lag_0 最新。只取第一个确认不限发的滞后，那笔功率若缺测就留空。
    first_free = free & free.cumsum(axis=1).eq(1)
    features["last_free_lag"] = features[LAG_COLUMNS].where(first_free).sum(axis=1, min_count=1)
    features[LAG_COLUMNS] = features[LAG_COLUMNS].mask(curtailed)
    features["n_curtailed_lags"] = curtailed.sum(axis=1)
    features["cs_target"] = table["cs_target"]
    return features


def add_censor_context(
    table: pd.DataFrame, data: pd.DataFrame, cs_target: pd.Series, horizon: int,
) -> pd.DataFrame:
    """补上预测时刻的晴空辐照，以及与 yesterday 功率同一时刻的 SOC。"""
    prediction_times = table.index - horizon * dataset.INTERVAL
    yesterday_times = table.index - pd.Timedelta(days=1)
    return table.assign(
        cs_now=cs_target.reindex(prediction_times).to_numpy(),
        cs_target=cs_target.reindex(table.index),
        yesterday_soc=data["battsoc"].reindex(yesterday_times).to_numpy(),
    )


def free_power_ratio(data: pd.DataFrame, cs_target: pd.Series, a: float) -> pd.Series:
    """只有确认不限发且辐照足够的观测才能当作天气与晴空的比值。"""
    usable = data["battsoc"].lt(CURTAILMENT_SOC) & cs_target.ge(offgrid_curtailment.MIN_GHI)
    return data["pv1power"] / (a * cs_target.where(usable))


def free_ratio_history(
    data: pd.DataFrame, cs_target: pd.Series, horizon: int, a: float,
) -> pd.DataFrame:
    """按准确时间戳取发出预测前 1 到 36 步的比值，断档仍保留为缺测。"""
    ratios = free_power_ratio(data, cs_target, a)
    prediction_times = data.index - horizon * dataset.INTERVAL
    return pd.DataFrame({
        step: ratios.reindex(prediction_times - step * dataset.INTERVAL).to_numpy()
        for step in range(1, CENSOR_HISTORY_STEPS + 1)
    }, index=data.index.rename("target_time"))


def make_censor_aware_features(
    table: pd.DataFrame, ratio_history: pd.DataFrame, censor_depth: int | np.ndarray = 0,
    censor_yesterday: bool = False,
) -> pd.DataFrame:
    """把真实和模拟的限发合在一起，并从剩下的历史中重找最近的比值。"""
    # 不把电池状态直接交给模型。充电功率会让模型从负载反推出被遮住的光伏功率。
    features = table[CENSOR_BASE_COLUMNS].copy()
    depths = np.broadcast_to(censor_depth, (len(table),))[:, None]
    soc = table[SOC_LAG_COLUMNS].astype(float).set_axis(LAG_COLUMNS, axis=1)
    curtailed = soc.ge(CURTAILMENT_SOC) | (np.arange(len(LAG_COLUMNS)) < depths)
    features[LAG_COLUMNS] = features[LAG_COLUMNS].mask(curtailed)
    features["yesterday"] = features["yesterday"].mask(
        table["yesterday_soc"].ge(CURTAILMENT_SOC).fillna(False) | censor_yesterday,
    )
    features["n_curtailed_lags"] = curtailed.sum(axis=1)
    features[["cs_now", "cs_target"]] = table[["cs_now", "cs_target"]]

    steps = np.arange(1, CENSOR_HISTORY_STEPS + 1)
    ratios = ratio_history.loc[table.index, steps].to_numpy()
    # 深度 m 截掉的是 0 到 m−1，所以第 m 步仍然可用。
    eligible = np.isfinite(ratios) & (steps >= depths)
    closest = eligible.argmax(axis=1)
    has_free = eligible.any(axis=1)
    features["last_free_ratio"] = np.where(has_free, ratios[np.arange(len(table)), closest], np.nan)
    features["steps_since_free"] = np.where(has_free, steps[closest], CENSOR_HISTORY_STEPS + 1)
    return features[CENSOR_COLUMNS]


def augment_censored_training(
    training: pd.DataFrame, ratio_history: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series]:
    """每个样本加一份假限发的历史，目标仍用同一笔不限发实测。"""
    depths = np.random.default_rng(0).integers(1, len(LAG_COLUMNS) + 1, size=len(training))
    original = make_censor_aware_features(training, ratio_history)
    censored = make_censor_aware_features(training, ratio_history, censor_depth=depths)
    inputs = pd.concat([original, censored], ignore_index=True)
    labels = pd.concat([training["actual"], training["actual"]], ignore_index=True)
    return inputs, labels


def make_censored_eval_features(
    table: pd.DataFrame, ratio_history: pd.DataFrame, censored_state: dict[str, float],
) -> dict[str, pd.DataFrame]:
    """遮住最近 12 笔和昨日功率，并把电池状态换成训练集的限发典型值。"""
    # 只改模型输入的副本，不能用不限发状态提示模型，也不能改真实分组或目标值。
    simulated = table.assign(**censored_state)
    plain = simulated[FEATURE_COLUMNS].copy()
    plain[LAG_COLUMNS + ["yesterday"]] = np.nan
    masked = make_masked_features(simulated)
    masked[LAG_COLUMNS + ["yesterday", "last_free_lag"]] = np.nan
    masked["n_curtailed_lags"] = len(LAG_COLUMNS)
    aware = make_censor_aware_features(
        simulated, ratio_history, censor_depth=len(LAG_COLUMNS), censor_yesterday=True,
    )
    return {"A_plain": plain, "A_masked": masked, "A_censor_aware": aware}


def combine_predictions(a_hat, p_hat, c_hat, method: str) -> np.ndarray:
    """用同一组组成部分做期望值组合或硬切换。"""
    a_hat, p_hat, c_hat = np.asarray(a_hat), np.asarray(p_hat), np.asarray(c_hat)
    limited = np.minimum(a_hat, c_hat)
    if method == "structured_expect":
        return p_hat * limited + (1 - p_hat) * a_hat
    if method == "structured_hard":
        return np.where(p_hat > 0.5, limited, a_hat)
    raise ValueError(f"未知组合方式：{method}")


def daytime_rows(table: pd.DataFrame, split: str, state: str | None = None) -> pd.DataFrame:
    """按目标时刻筛分组，状态列不会进入模型。"""
    keep = table["split"].eq(split) & table["is_day"]
    if state is not None:
        keep &= table["curtailment"].eq(state).fillna(False)
    return table.loc[keep]


def fit_censored_eval_state(data: pd.DataFrame) -> dict[str, float]:
    """只用训练集白天限发时的原始 5 分钟读数，每列分别忽略缺测。"""
    # 取限发当时的电池状态。不能用提前 h 步的读数，那时电池可能还没满。
    curtailed = daytime_rows(data, "train", "curtailed")
    medians = curtailed[["battsoc", "battery_power_w"]].median()
    if not np.isfinite(medians).all():
        raise ValueError("训练集没有足够的白天限发读数来估计典型电池状态。")
    return {"soc_0": float(medians["battsoc"]), "batt_power_0": float(medians["battery_power_w"])}


def fit_curtailment_offset(table: pd.DataFrame) -> float:
    """δ 只从训练集白天限发行的实测功率与发出时负载算出。"""
    rows = daytime_rows(table, "train", "curtailed").dropna(subset=["actual", "load_0"])
    if rows.empty:
        raise ValueError("训练集没有可以估计 δ 的白天限发样本。")
    return float((rows["actual"] - rows["load_0"]).median())


def make_component_model(n_estimators: int, *, classifier: bool):
    """继承第一阶段的建树配置，只更换分类的目标函数和评估指标。"""
    regression = lightgbm_model.make_model(BASE_PARAMS, n_estimators)
    if not classifier:
        return regression
    params = regression.get_params()
    params.update(objective="binary", metric="binary_logloss")
    return LGBMClassifier(**params)


def fit_component(train_x, train_y, valid_x, valid_y, *, classifier: bool = False):
    """验证集只用来选树的棵数。确定棵数后，仅用训练集重训。"""
    model = make_component_model(lightgbm_model.MAX_ESTIMATORS, classifier=classifier)
    model.fit(
        train_x, train_y, eval_X=valid_x, eval_y=valid_y,
        callbacks=[early_stopping(lightgbm_model.PATIENCE, first_metric_only=True, verbose=False)],
    )
    best_iteration = model.best_iteration_
    final_model = make_component_model(best_iteration, classifier=classifier)
    final_model.fit(train_x, train_y)
    return final_model, best_iteration


def predict_available(model, features: pd.DataFrame) -> np.ndarray:
    """沿用第一阶段的非负裁剪，避免把负数解释成可发功率。"""
    return np.maximum(model.predict(features), 0.0)


def absolute_error(predicted, actual) -> float:
    """比较已经对齐且有值的验证集标签和预测。"""
    return float(np.abs(np.asarray(predicted) - np.asarray(actual)).mean())


def fit_available_power(table: pd.DataFrame, horizon: int):
    """两种 A 共用同一批不限发的训练行和验证行。"""
    training = linear_model.select_training_rows(table, BASE_PARAMS.train_scope, horizon)
    training = training.loc[training["curtailment"].eq("free").fillna(False)]
    validation = daytime_rows(table, "validation", "free").dropna(subset=FEATURE_COLUMNS + ["actual"])
    if training.empty or validation.empty:
        raise ValueError(f"h={horizon} 缺少白天不限发的训练或验证样本。")

    variants = {"A_plain": table[FEATURE_COLUMNS], "A_masked": make_masked_features(table)}
    models, selection = {}, []
    for name, features in variants.items():
        model, best_iteration = fit_component(
            features.loc[training.index], training["actual"], features.loc[validation.index], validation["actual"],
        )
        model_mae = absolute_error(predict_available(model, features.loc[validation.index]), validation["actual"])
        models[name] = model
        selection.append({
            "horizon": horizon, "component": "A", "candidate": name, "validation_subset": "day_free",
            "mae_w": model_mae, "n_samples": len(validation), "best_iteration": best_iteration,
        })
    winner = mark_selected(selection)
    features = variants[winner["candidate"]]

    # 只打乱训练标签，保持特征、训练/验证划分、早停和评估样本不变。
    if horizon == MAIN_HORIZON:
        shuffled = np.random.default_rng(0).permutation(training["actual"].to_numpy())
        shuffled_model, _ = fit_component(
            features.loc[training.index], shuffled, features.loc[validation.index], validation["actual"],
        )
        shuffled_mae = absolute_error(
            predict_available(shuffled_model, features.loc[validation.index]), validation["actual"],
        )
        print(f"h={horizon} {winner['candidate']} 验证集白天不限发 MAE：原标签 {winner['mae_w']:.9f} W，"
              f"打乱训练标签（种子 0）{shuffled_mae:.9f} W。", flush=True)
    return models, variants, winner["candidate"], selection


def score_censored_candidates(
    rows: pd.DataFrame, split: str, horizon: int, models: dict, ordinary: dict,
    censored: dict, climatology: pd.Series,
) -> list[dict]:
    """同一批有真值的目标分别用原历史和模拟截断历史预测。"""
    scores = []
    for name in CENSORED_CANDIDATES:
        if name == "cs_climatology":
            normal_prediction = censored_prediction = climatology.loc[rows.index]
        else:
            normal_prediction = predict_available(models[name], ordinary[name].loc[rows.index])
            censored_prediction = predict_available(models[name], censored[name])
        scores.append({
            "split": split, "horizon": horizon, "candidate": name,
            "censored_mae_w": absolute_error(censored_prediction, rows["actual"]),
            "ordinary_mae_w": absolute_error(normal_prediction, rows["actual"]),
            "n_samples": len(rows),
        })
    return scores


def estimate_censored_available(
    table: pd.DataFrame, horizon: int, models: dict, ordinary: dict,
    ratio_history: pd.DataFrame, climatology: pd.Series, prediction_index: pd.Index,
    censored_state: dict[str, float],
) -> tuple[np.ndarray, list[dict]]:
    """训练新候选，用验证集模拟截断选赢家，再报告测试表现。"""
    training = daytime_rows(table, "train", "free").dropna(subset=["actual"])
    validation = daytime_rows(table, "validation", "free").dropna(subset=["actual"])
    if training.empty or validation.empty:
        raise ValueError(f"h={horizon} 缺少截断实验所需的训练集或验证集白天不限发实测。")

    train_x, train_y = augment_censored_training(training, ratio_history)
    validation_x = make_censored_eval_features(validation, ratio_history, censored_state)
    aware, _ = fit_component(train_x, train_y, validation_x["A_censor_aware"], validation["actual"])
    models = {**models, "A_censor_aware": aware}
    ordinary = {**ordinary, "A_censor_aware": make_censor_aware_features(table, ratio_history)}

    validation_scores = score_censored_candidates(
        validation, "validation", horizon, models, ordinary, validation_x, climatology,
    )
    winner = min(validation_scores, key=lambda row: row["censored_mae_w"])["candidate"]
    test = daytime_rows(table, "test", "free").dropna(subset=["actual"])
    if test.empty:
        raise ValueError(f"h={horizon} 缺少截断实验所需的测试集白天不限发实测。")
    test_scores = score_censored_candidates(
        test, "test", horizon, models, ordinary,
        make_censored_eval_features(test, ratio_history, censored_state), climatology,
    )
    scores = validation_scores + test_scores
    for row in scores:
        row["selected_on_validation"] = row["candidate"] == winner
        # 两个分区都用同一份训练集常数。没有这两列的候选不受影响。
        row["train_day_curtailed_soc_0_median_pct"] = censored_state["soc_0"]
        row["train_day_curtailed_batt_power_0_median_w"] = censored_state["batt_power_0"]

    # 回放用实际可见的历史。人工截断只用于选候选和测出候选的弱点。
    if winner == "cs_climatology":
        return climatology.loc[prediction_index].to_numpy(), scores
    return predict_available(models[winner], ordinary[winner].loc[prediction_index]), scores


def fit_probability(table: pd.DataFrame) -> LGBMClassifier:
    """标签来自已知的目标 SOC，输入只包含发出时及之前的观测和已知太阳位置。"""
    training = daytime_rows(table, "train").dropna(subset=["curtailment"])
    validation = daytime_rows(table, "validation").dropna(subset=["curtailment"])
    train_y = training["curtailment"].eq("curtailed").astype(int)
    valid_y = validation["curtailment"].eq("curtailed").astype(int)
    if train_y.nunique() != 2 or valid_y.nunique() != 2:
        raise ValueError("限发分类器的训练与验证样本各自都需要有限发和不限发两类。")
    model, _ = fit_component(
        training[CLASSIFIER_COLUMNS], train_y, validation[CLASSIFIER_COLUMNS], valid_y, classifier=True,
    )
    return model


def mark_selected(selection: list[dict]) -> dict:
    """在候选中标记验证 MAE 最小者，同分时按候选声明顺序。"""
    winner = min(selection, key=lambda row: row["mae_w"])
    for row in selection:
        row["selected"] = row is winner
    return winner


def predict_recent_output(table: pd.DataFrame, delta: float) -> pd.Series:
    """没有可用的最近限发偏移时，退回训练集的固定偏移 δ。"""
    return table["load_0"] + table["last_curtailed_offset"].fillna(delta)


def predict_limited_output(table: pd.DataFrame, candidate: str, delta: float, model) -> pd.Series:
    """四种 Ĉ 共用这套预测公式，验证和测试的算式一致。"""
    if candidate == "C_load":
        return table["load_0"]
    if candidate == "C_load_plus":
        return table["load_0"] + delta
    if candidate == "C_recent":
        return predict_recent_output(table, delta)
    if candidate == "C_lgbm":
        return pd.Series(model.predict(table[LIMITED_COLUMNS]), index=table.index)
    raise ValueError(f"未知限发输出候选：{candidate}")


def select_limited_output(table: pd.DataFrame, horizon: int):
    """从训练集拟合 δ 和限发回归，只按验证集白天限发 MAE 选择 Ĉ。"""
    delta = fit_curtailment_offset(table)
    training = daytime_rows(table, "train", "curtailed").dropna(subset=["actual"])
    validation = daytime_rows(table, "validation", "curtailed").dropna(subset=["actual", "load_0"])
    if validation.empty:
        raise ValueError(f"h={horizon} 验证集没有可以比较 Ĉ 的白天限发样本。")
    # 每个候选用同一批验证样本；历史偏移缺失时让树自己处理 NaN。
    model, best_iteration = fit_component(
        training[LIMITED_COLUMNS], training["actual"], validation[LIMITED_COLUMNS], validation["actual"],
    )
    selection = []
    for name in ("C_load", "C_load_plus", "C_recent", "C_lgbm"):
        predicted = predict_limited_output(validation, name, delta, model)
        selection.append({
            "horizon": horizon, "component": "C", "candidate": name, "validation_subset": "day_curtailed",
            "mae_w": absolute_error(predicted, validation["actual"]), "n_samples": len(validation),
            "offset_w": {"C_load": 0.0, "C_load_plus": delta}.get(name),
            "best_iteration": best_iteration if name == "C_lgbm" else None,
        })
    return mark_selected(selection)["candidate"], delta, model, selection


def predict_components(
    table: pd.DataFrame, horizon: int, ratio_history: pd.DataFrame, climatology: pd.Series,
    censored_state: dict[str, float],
):
    """训练一个提前量的组成部分，再保存验证集和测试集的预测。"""
    available_models, available_features, a_candidate, a_selection = fit_available_power(table, horizon)
    classifier = fit_probability(table)
    c_candidate, delta, c_model, c_selection = select_limited_output(table, horizon)

    heldout = table.loc[table["split"].isin(["validation", "test"])]
    predictions = heldout[METADATA].copy()
    predictions["horizon"] = horizon
    day = heldout.loc[heldout["is_day"]]
    # Â 沿用原始特征齐全的预测样本。遮掉的限发 lag 仍交给 LightGBM。
    a_inputs = day.dropna(subset=FEATURE_COLUMNS).index
    predictions["a_hat"] = np.nan
    predictions.loc[a_inputs, "a_hat"] = predict_available(
        available_models[a_candidate], available_features[a_candidate].loc[a_inputs],
    )
    # 新列沿用 S1 的有效预测范围，调度两版就能在同一批时间点评分。
    censored_prediction, censored_scores = estimate_censored_available(
        table, horizon, available_models, available_features, ratio_history, climatology, a_inputs, censored_state,
    )
    predictions["a_hat_cens"] = np.nan
    predictions.loc[a_inputs, "a_hat_cens"] = censored_prediction
    # v1 固定用 A_plain 和训练集偏移，不受新候选的验证排名影响。
    predictions["a_hat_v1"] = predictions["a_hat"]
    if a_candidate != "A_plain":
        predictions.loc[a_inputs, "a_hat_v1"] = predict_available(
            available_models["A_plain"], available_features["A_plain"].loc[a_inputs],
        )
    predictions["p_hat"] = np.nan
    predictions.loc[day.index, "p_hat"] = classifier.predict_proba(day[CLASSIFIER_COLUMNS])[:, 1]
    predictions["c_hat"] = predict_limited_output(day, c_candidate, delta, c_model)
    predictions["c_hat_v1"] = predict_limited_output(day, "C_load_plus", delta, c_model)
    # 只在两端状态都已知的白天区间判断是否发生切换。
    now_soc = heldout["soc_lag_0"]
    target_state = heldout["curtailment"]
    predictions["day_transition"] = (
        heldout["is_day"] & now_soc.notna() & target_state.notna()
        & now_soc.ge(CURTAILMENT_SOC).ne(target_state.eq("curtailed").fillna(False))
    )
    return predictions.reset_index(), a_selection + c_selection, censored_scores


def select_combination(predictions: pd.DataFrame) -> tuple[str, list[dict]]:
    """两个组合用 h=3 验证集白天的相同样本比较，四个提前量共用胜者。"""
    main_horizon = predictions.loc[predictions["horizon"].eq(MAIN_HORIZON)]
    day = daytime_rows(main_horizon, "validation").dropna(subset=["actual", "a_hat", "p_hat", "c_hat"])
    if day.empty:
        raise ValueError("主提前量没有可以选择组合方式的验证集白天样本。")
    selection = []
    for method in COMBINATIONS:
        values = combine_predictions(day["a_hat"], day["p_hat"], day["c_hat"], method)
        selection.append({
            "horizon": MAIN_HORIZON, "component": "structured", "candidate": method, "validation_subset": "day",
            "mae_w": absolute_error(values, day["actual"]), "n_samples": len(day),
        })
    return mark_selected(selection)["candidate"], selection


def align_predictions(predictions: pd.DataFrame, heldout: pd.DataFrame, method: str) -> pd.DataFrame:
    """以目标时刻和提前量接上第一阶段的预测，并核对实测与分组未变。"""
    columns = KEYS + METADATA + ["persistence", "lightgbm", "ridge", "rnn_seed0"]
    aligned = predictions.merge(
        heldout[columns], on=KEYS, how="outer", validate="one_to_one", suffixes=("", "_phase1"), indicator=True,
    )
    if not aligned["_merge"].eq("both").all():
        raise ValueError("结构化预测与第一阶段预测的 (target_time, horizon) 时间网格不一致。")
    phase1_metadata = aligned[[f"{column}_phase1" for column in METADATA]].set_axis(METADATA, axis=1)
    pd.testing.assert_frame_equal(aligned[METADATA], phase1_metadata, check_dtype=False, check_exact=True)

    for model, a_col, c_col, combination in (
        ("structured", "a_hat", "c_hat", method),
        ("structured_v1", "a_hat_v1", "c_hat_v1", "structured_expect"),
    ):
        components = [a_col, "p_hat", c_col]
        daytime = aligned["is_day"] & aligned[components].notna().all(axis=1)
        aligned[model] = aligned["lightgbm"].where(~aligned["is_day"])
        a_hat, p_hat, c_hat = (aligned.loc[daytime, col] for col in components)
        aligned.loc[daytime, model] = combine_predictions(a_hat, p_hat, c_hat, combination)
    # comparison.csv 用第一阶段的四模型交集。冻结这份历史范围，避免换样本后误比 MAE。
    aligned["phase1_available"] = aligned[["ridge", "rnn_seed0"]].notna().all(axis=1)
    return aligned[PREDICTION_COLUMNS + ["a_hat_v1", "day_transition", "phase1_available"]]


def common_score_rows(predictions: pd.DataFrame) -> pd.DataFrame:
    """实测和两种基线、两版结构化预测都存在才参与配对评分。"""
    return predictions.dropna(subset=list(COMMON_COLUMNS))


def evaluation_subsets(group: pd.DataFrame) -> dict[str, pd.Series]:
    """白天沿用第一阶段定义，转态子集仅取预测到目标之间状态已知且不同的样本。"""
    day = group["is_day"]
    return {
        "all": pd.Series(True, index=group.index),
        "day": day,
        "day_curtailed": day & group["curtailment"].eq("curtailed").fillna(False),
        "day_free": day & group["curtailment"].eq("free").fillna(False),
        "day_transition": day & group["day_transition"].fillna(False),
    }


def score_power(common: pd.DataFrame) -> pd.DataFrame:
    """以相同样本算 MAE 和 RMSE，A 只在白天不限发时与实测比较。"""
    rows = []
    for (split, horizon), group in common.groupby(["split", "horizon"], sort=False):
        for subset, mask in evaluation_subsets(group).items():
            selected = group.loc[mask]
            for model in EVAL_MODELS:
                # 限发时实测被截断，不是 A 的真值，因此不为 A 记误差。
                errors = selected[model] - selected["actual"]
                meaningful = model != "a_hat" or subset == "day_free"
                if not meaningful:
                    errors = errors.iloc[:0]
                if errors.isna().any():
                    raise ValueError(f"{split} h={horizon} {subset} 缺少 {model} 的共同样本预测")
                rows.append({
                    "split": split, "horizon": horizon, "subset": subset, "model": model,
                    "mae_w": errors.abs().mean(), "rmse_w": errors.pow(2).mean() ** 0.5,
                    "n_samples": len(errors) if meaningful else pd.NA,
                })
    return pd.DataFrame(rows)


def check_phase1_baselines(metrics: pd.DataFrame) -> None:
    """对账第一阶段持续性和 LightGBM 的共同样本量及 MAE。"""
    path = config.RESULTS_DIR / "rnn" / "comparison.csv"
    reference = pd.read_csv(path).set_index(SCORE_KEYS)
    check = metrics.loc[
        metrics["model"].isin(["persistence", "lightgbm"])
        & metrics["subset"].isin(["all", *SKILL_SUBSETS])
    ].set_index(SCORE_KEYS)
    baseline = reference.loc[check.index]
    gap = (check["mae_w"] - baseline["mae_w"]).abs()
    matches = gap.le(1e-6) & check["n_samples"].eq(baseline["n_samples"])
    if not matches.all():
        key = matches.index[~matches.fillna(False)][0]
        raise ValueError(f"第一阶段对账失败：{key} 的 MAE 差值为 {gap.at[key]:.9g} W")
    print(f"第一阶段对账通过：{len(check)} 组，MAE 最大差值 {gap.max():.3g} W。", flush=True)


def ci_record(
    split: str, horizon: int, subset: str, result: BootstrapMAE,
    comparison: str, statistic: str, interval: Interval,
) -> dict:
    """保存配对点估计、95% CI 和实际参加重抽的天数。"""
    return {
        "split": split, "horizon": horizon, "subset": subset, "comparison": comparison,
        "statistic": statistic, "unit": "fraction" if statistic == "mae_skill" else "W",
        "estimate": interval.estimate, "ci_low": interval.ci_low, "ci_high": interval.ci_high,
        "n_samples": result.n_samples, "n_days": result.n_days,
    }


def score_intervals(common: pd.DataFrame) -> pd.DataFrame:
    """每个子集只重抽一次，组内所有 MAE 差值和技能分数使用同一批天。"""
    rows = []
    for (split, horizon), group in common.groupby(["split", "horizon"], sort=False):
        subsets = evaluation_subsets(group)
        for subset in DAY_SUBSETS:
            selected = group.loc[subsets[subset]]
            models = (*POWER_MODELS, "a_hat", "a_hat_v1") if subset == "day_free" else POWER_MODELS
            # 已按目标时刻选好子集，bootstrap 只负责在其中按日期重抽。
            result = bootstrap_mae(
                selected, models, "day", n_boot=BOOTSTRAP_REPEATS, seed=BOOTSTRAP_SEED,
            )
            info = (split, horizon, subset, result)
            for model in STRUCTURED_MODELS:
                rows.append(ci_record(
                    *info, f"{model} - lightgbm", "mae_difference", result.difference(model, "lightgbm"),
                ))
                if subset == "day":
                    rows.append(ci_record(*info, model, "mae", result.mae(model)))
            if subset == "day_free":
                for model in ("a_hat", "a_hat_v1"):
                    rows.append(ci_record(
                        *info, f"{model} - lightgbm", "mae_difference", result.difference(model, "lightgbm"),
                    ))
            # 限发 / 不限发的测试集技能分数也保存，方便复查图里的点和区间。
            if subset == "day" or (split == "test" and subset in SKILL_SUBSETS):
                for model in (*STRUCTURED_MODELS, "lightgbm"):
                    rows.append(ci_record(
                        *info, f"{model} vs persistence", "mae_skill",
                        result.skill(model, "persistence"),
                    ))
    return pd.DataFrame(rows)


def score_classifier(predictions: pd.DataFrame) -> pd.DataFrame:
    """用白天状态已知且有 p_hat 的行评价分类，不要求实测功率或基线存在。"""
    known_status = predictions["curtailment"].isin(["free", "curtailed"])
    usable = predictions["is_day"] & known_status & predictions["p_hat"].notna()
    rows = []
    for (split, horizon), group in predictions.loc[usable].groupby(
        ["split", "horizon"], sort=False
    ):
        label = group["curtailment"].eq("curtailed").astype(int)
        p_hat = group["p_hat"]
        rows.append({
            "split": split, "horizon": horizon, "auc": roc_auc_score(label, p_hat),
            "brier_score": (p_hat - label).pow(2).mean(),
            "n_samples": len(group), "positive_rate": label.mean(),
        })
    return pd.DataFrame(rows)


def build_success_criteria(ci: pd.DataFrame, classifier: pd.DataFrame) -> dict:
    """只用 h=3 的测试集决定是否达到 S1 标准，其余提前量只供参考。"""
    indexed_ci = ci.set_index(["split", "horizon", "subset", "comparison"])
    indexed_classifier = classifier.set_index(["split", "horizon"])

    def values(horizon: int, model: str) -> dict:
        a_hat = "a_hat_v1" if model == "structured_v1" else "a_hat"
        comparisons = {
            "structured_minus_lightgbm": ("day", f"{model} - lightgbm"),
            "a_hat_minus_lightgbm": ("day_free", f"{a_hat} - lightgbm"),
        }
        results = {}
        for name, (subset, comparison) in comparisons.items():
            row = indexed_ci.loc[("test", horizon, subset, comparison)]
            results[name] = {
                "subset": subset, "estimate_w": float(row["estimate"]),
                "ci_low_w": float(row["ci_low"]), "ci_high_w": float(row["ci_high"]),
            }
        classification = indexed_classifier.loc[("test", horizon)]
        results["p_hat_classifier"] = {
            "subset": "day", "auc": float(classification["auc"]),
            "brier_score": float(classification["brier_score"]),
        }
        return results

    criteria = {model: values(MAIN_HORIZON, model) for model in STRUCTURED_MODELS}
    for model_criteria in criteria.values():
        for name, result in model_criteria.items():
            if name == "p_hat_classifier":
                passed = result["auc"] >= MIN_CLASSIFIER_AUC
                result["rule"] = f"AUC >= {MIN_CLASSIFIER_AUC:g}"
            else:
                passed = result["ci_high_w"] < NONINFERIORITY_MARGIN_W
                result["rule"] = f"95% CI upper bound < +{NONINFERIORITY_MARGIN_W:g} W"
            result["status"] = "通过" if passed else "不通过"

    return {
        "split": "test", "main_horizon": MAIN_HORIZON,
        "bootstrap_repeats": BOOTSTRAP_REPEATS, "bootstrap_seed": BOOTSTRAP_SEED,
        "test_reuse_note": "v2 是在看到 v1 的测试集结果后提出的，因此 v2 的测试集结果不是严格的事先检验。",
        "criteria": criteria,
        "other_horizons": {
            str(h): {model: values(h, model) for model in STRUCTURED_MODELS}
            for h in HORIZONS if h != MAIN_HORIZON
        },
    }


def plot_skill_ci(ci: pd.DataFrame, path: Path) -> None:
    """画测试集三个白天子集的技能分数，0 表示与持续性相当。"""
    titles = ("All daylight", "Curtailed daylight", "Uncurtailed daylight")
    models = (
        ("lightgbm", "LightGBM", "#0072B2", "o", -1.4),
        ("structured_v1", "Structured v1", "#7455A5", "^", 0),
        ("structured", "Structured v2", "#B84900", "s", 1.4),
    )
    test_skill = ci.loc[ci["split"].eq("test") & ci["statistic"].eq("mae_skill")]
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.3), sharey=True, layout="constrained")
    minutes_per_step = int(dataset.INTERVAL / pd.Timedelta(minutes=1))
    fig.suptitle("Test set · MAE skill vs. persistence (95% day-bootstrap CIs)")
    for ax, subset, title in zip(axes, SKILL_SUBSETS, titles):
        for model, label, color, marker, offset in models:
            rows = test_skill.loc[
                test_skill["subset"].eq(subset)
                & test_skill["comparison"].eq(f"{model} vs persistence")
            ]
            x = rows["horizon"] * minutes_per_step + offset
            # 百分位区间不一定包住点估计，因此区间和点分别绘制。
            ax.vlines(x, rows["ci_low"], rows["ci_high"], color=color, linewidth=1.5)
            ax.scatter(x, rows["estimate"], color=color, marker=marker, label=label, zorder=3)
        ax.axhline(0, color="0.4", linestyle="--", linewidth=1)
        ax.set(title=title, xticks=np.array(HORIZONS) * minutes_per_step)
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("MAE skill vs. persistence (%)")
    axes[0].yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    axes[0].legend(loc="best")
    fig.supxlabel("Forecast horizon (min)")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_example_days(predictions: pd.DataFrame, common: pd.DataFrame, path: Path) -> None:
    """按测试集整天的日 MAE 差值排名，画最小、中位、最大三个日期。"""
    main_test = common.loc[common["split"].eq("test") & common["horizon"].eq(MAIN_HORIZON)]
    actual = main_test["actual"]
    error_delta = (main_test["structured"] - actual).abs() - (main_test["lightgbm"] - actual).abs()
    dates = block_dates(main_test["target_time"])
    day_delta = error_delta.groupby(dates, sort=True).mean()
    # 测试集开头的午夜整点可能只是前一天的最后一个区间，不把它当成代表日。
    day_delta = day_delta.loc[dates[main_test["is_day"]].unique()].sort_index()
    # 同差值时维持日期顺序，选中间名次的一天而非对两天曲线取平均。
    day_delta = day_delta.sort_values(kind="stable")
    ranked = day_delta.iloc[[0, len(day_delta) // 2, -1]]

    test = predictions.loc[predictions["split"].eq("test") & predictions["horizon"].eq(MAIN_HORIZON)]
    plot_days = block_dates(test["target_time"])
    fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharey=True, layout="constrained")
    horizon_minutes = int(MAIN_HORIZON * dataset.INTERVAL / pd.Timedelta(minutes=1))
    fig.suptitle(f"Test set examples · {horizon_minutes}-min forecast · ranked by v2 minus LightGBM")
    lines = (
        ("actual", "Measured PV", "#202124", "-"),
        ("lightgbm", "LightGBM", "#0072B2", "-"),
        ("structured", "Structured v2", "#B84900", "-"),
        ("structured_v1", "Structured v1", "#7455A5", "--"),
        ("a_hat", "Available PV estimate", "#008A72", "--"),
    )
    for ax, name, (date, delta) in zip(axes, ("Minimum", "Median rank", "Maximum"), ranked.items()):
        group = test.loc[plot_days.eq(date)].sort_values("target_time")
        for model, label, color, style in lines:
            ax.plot(group["target_time"], group[model], label=label, color=color, linestyle=style)
        ax.set(title=f"{date:%Y-%m-%d} · {name} daily MAE difference ({delta:+.1f} W)",
               ylabel="PV power (W)", xlim=(date, date + pd.Timedelta(days=1)))
        ax.xaxis.set_major_locator(HourLocator(interval=4, tz=config.TIMEZONE))
        ax.xaxis.set_major_formatter(DateFormatter("%H:%M", tz=config.TIMEZONE))
        ax.grid(axis="y", alpha=0.25)
        prob = ax.twinx()
        prob.plot(group["target_time"], group["p_hat"], color="#767676", linestyle=":",
                  linewidth=1.5, label="Curtailment probability")
        prob.set(ylabel="Curtailment probability", ylim=(0, 1), yticks=[0, 0.5, 1])
        prob.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        if ax is axes[0]:
            ax.legend(handles=ax.lines + prob.lines, loc="upper left", ncols=2)
    axes[-1].set_xlabel(f"Local target time ({config.TIMEZONE})")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def evaluate_heldout(scoring_predictions: pd.DataFrame, predictions: pd.DataFrame) -> None:
    """用第一阶段覆盖范围做功率比较，分类评估和曲线允许使用完整预测。"""
    common = common_score_rows(scoring_predictions)
    metrics = score_power(common)
    check_phase1_baselines(metrics)
    ci = score_intervals(common)
    classifier = score_classifier(predictions)
    criteria = build_success_criteria(ci, classifier)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, table in (("metrics", metrics), ("ci", ci), ("classifier", classifier)):
        table.to_csv(OUT_DIR / f"{name}.csv", index=False, float_format="%.9f")
    (OUT_DIR / "success_criteria.json").write_text(
        json.dumps(criteria, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )
    plot_skill_ci(ci, OUT_DIR / "skill_ci.png")
    plot_example_days(predictions, common, OUT_DIR / "example_days.png")


def main() -> None:
    """按提前量预测；只用验证集选择，然后对齐、评分并保存供后续调度使用。"""
    plt.switch_backend("Agg")
    data = pd.read_parquet(dataset.DATASET_PATH)
    heldout = pd.read_parquet(HELDOUT_PATH)
    # 晴空 GHI 只依赖站点与时钟。同一个目标区间在四个提前量上共用。
    cs_target = interval_clearsky_ghi(data.index)
    # a 和 PR #25 一样在离网训练分钟上拟合，r̄ 只看训练集的不限发白天区间。
    a = offgrid_curtailment.fit_clear_sky_envelope(offgrid_curtailment.load_minutes())
    train_day = data["split"].eq("train") & data["is_day"]
    r_bar = free_power_ratio(data, cs_target, a).loc[train_day].median()
    if not np.isfinite(r_bar):
        raise ValueError("训练集没有可用来估计晴空比值的不限发白天实测。")
    climatology = a * cs_target * r_bar
    censored_state = fit_censored_eval_state(data)

    parts, selection, censored_eval = [], [], []
    for horizon in HORIZONS:
        table = add_state_features(make_features(data, horizon), data, horizon)
        table = add_censor_context(table, data, cs_target, horizon)
        ratios = free_ratio_history(data, cs_target, horizon, a)
        predictions, candidates, censored_scores = predict_components(table, horizon, ratios, climatology, censored_state)
        parts.append(predictions)
        selection.extend(candidates)
        censored_eval.extend(censored_scores)

    predictions = pd.concat(parts, ignore_index=True)
    method, combinations = select_combination(predictions)
    selection.extend(combinations)
    aligned = align_predictions(predictions, heldout, method)
    out_selection = pd.DataFrame(selection)

    evaluate_heldout(aligned.loc[aligned["phase1_available"]], aligned)
    out_selection.to_csv(OUT_DIR / "selection.csv", index=False, float_format="%.9f")
    out_censored = pd.DataFrame(censored_eval)
    out_censored.to_csv(OUT_DIR / "censored_input_eval.csv", index=False, float_format="%.9f")
    aligned[PREDICTION_COLUMNS].to_parquet(PREDICTIONS_PATH, engine="pyarrow", index=False)
    print("验证集选择：", flush=True)
    print(out_selection.loc[out_selection["selected"], ["horizon", "candidate", "mae_w"]].to_string(index=False))
    censor_winners = out_censored["split"].eq("validation") & out_censored["selected_on_validation"]
    print("截断输入的验证集选择：", flush=True)
    print(out_censored.loc[censor_winners, ["horizon", "candidate", "censored_mae_w"]].to_string(index=False))
    print(f"已保存结果到 {OUT_DIR.relative_to(config.ROOT)}，逐样本预测 {len(aligned):,} 行。")


if __name__ == "__main__":
    main()
