"""在 CPU 上训练 GRU / LSTM，并和三种既有方法比较光伏预测。

运行：.venv/bin/python src/rnn_model.py
"""

from copy import deepcopy
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from time import perf_counter

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

if __package__:
    from . import baseline, config, dataset, evaluate, lightgbm_model, linear_model
    from .features import make_features
    from .sequences import make_windows
else:
    import baseline
    import config
    import dataset
    import evaluate
    import lightgbm_model
    import linear_model
    from features import make_features
    from sequences import make_windows

# 本机先载入 LightGBM，再载入 PyTorch，避免两套 OpenMP 库冲突。
import torch
from torch import nn

MAX_EPOCHS = 100
PATIENCE = 10
BATCH_SIZE = 256
# 单线程避免按此顺序载入后，Adam 仍卡在多线程的张量更新。
CPU_THREADS = 1
HIDDEN_SIZE = 32
Windows = tuple[np.ndarray, np.ndarray, np.ndarray, pd.DatetimeIndex, pd.DataFrame]


HORIZONS = baseline.HORIZONS
MAIN_HORIZON = baseline.MAIN_HORIZON
SEEDS = (0, 1, 2, 3, 4)
SEED_SUBSETS = ("day", "day_curtailed", "day_free")
OUT_DIR = config.RESULTS_DIR / "rnn"
# 验证集和测试集上各模型的逐样本预测，供后续脚本（例如晴空持续性）单独计分，不提交。
HELDOUT_PREDICTIONS_PATH = config.PROCESSED_DIR / "heldout_predictions.parquet"
MODEL_COLUMNS = ("persistence", "ridge", "lightgbm", "rnn")
SCORE_GROUPS = ["split", "horizon", "subset"]

# 沿用 #7 和 #9 已在验证集上选出的配置。
RIDGE_SCOPE = "offgrid"
RIDGE_ALPHA = 0.1
LIGHTGBM_PARAMS = lightgbm_model.LightGBMConfig("all", "l1", 31, 50)
LIGHTGBM_H3_ITERATION = 384


@dataclass(frozen=True)
class RNNConfig:
    cell: str
    length: int
    train_scope: str


@dataclass(frozen=True)
class RNNScaler:
    seq_mean: np.ndarray
    seq_std: np.ndarray
    known_mean: np.ndarray
    known_std: np.ndarray
    y_mean: float
    y_std: float

    def inputs(self, X_seq: np.ndarray, X_known: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        """用同一组训练集统计量变换历史序列和目标时刻已知量。"""
        seq = (X_seq - self.seq_mean) / self.seq_std
        known = (X_known - self.known_mean) / self.known_std
        sequence = torch.from_numpy(seq.astype(np.float32, copy=False))
        known_at_target = torch.from_numpy(known.astype(np.float32, copy=False))
        return sequence, known_at_target


def fit_scaler(X_seq: np.ndarray, X_known: np.ndarray, y: np.ndarray) -> RNNScaler:
    """从传入的训练样本计算统计量，每个历史通道跨所有窗口和步共享一组数。"""
    seq_mean = X_seq.mean(axis=(0, 1), dtype=np.float64).astype(np.float32)
    seq_std = X_seq.std(axis=(0, 1), dtype=np.float64).astype(np.float32)
    known_mean = X_known.mean(axis=0, dtype=np.float64).astype(np.float32)
    known_std = X_known.std(axis=0, dtype=np.float64).astype(np.float32)
    # 仅用离网样本时，运行模式可能恒为 1，避免标准化时除以零。
    seq_std[seq_std == 0] = 1
    known_std[known_std == 0] = 1
    y_mean = float(y.mean(dtype=np.float64))
    y_std = float(y.std(dtype=np.float64)) or 1.0
    return RNNScaler(seq_mean, seq_std, known_mean, known_std, y_mean, y_std)


class RNNModel(nn.Module):
    def __init__(self, cell: str) -> None:
        super().__init__()
        recurrent = {"GRU": nn.GRU, "LSTM": nn.LSTM}[cell.upper()]
        self.recurrent = recurrent(input_size=8, hidden_size=HIDDEN_SIZE, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(HIDDEN_SIZE + 4, HIDDEN_SIZE), nn.ReLU(), nn.Linear(HIDDEN_SIZE, 1),
        )

    def forward(self, sequence: torch.Tensor, known: torch.Tensor) -> torch.Tensor:
        outputs, _ = self.recurrent(sequence)
        # 单层单向网络在最后一步的输出就是该步隐藏状态。
        last_hidden = outputs[:, -1, :]
        return self.head(torch.cat([last_hidden, known], dim=1)).squeeze(1)


@dataclass(frozen=True)
class RNNFit:
    model: RNNModel
    scaler: RNNScaler
    history: pd.DataFrame
    best_epoch: int
    train_n_samples: int
    seconds: float


@torch.inference_mode()
def _predict_w(
    model: RNNModel, scaler: RNNScaler, sequence: torch.Tensor, known: torch.Tensor,
) -> np.ndarray:
    """分批预测，将标准化输出转回 W，再裁剪到非负。"""
    model.eval()
    predictions = np.empty(len(sequence), dtype=np.float32)
    for start in range(0, len(sequence), BATCH_SIZE):
        batch = slice(start, start + BATCH_SIZE)
        output = model(sequence[batch], known[batch])
        predictions[batch] = (output * scaler.y_std + scaler.y_mean).clamp_min(0).numpy()
    return predictions


def fit_rnn(
    windows: Windows,
    params: RNNConfig,
    seed: int = 0,
    max_epochs: int = MAX_EPOCHS,
) -> RNNFit:
    """用训练集白天拟合，在验证集白天按瓦数 MAE 早停。"""
    start = perf_counter()
    X_seq, X_known, y, _, groups = windows
    training = groups["split"].eq("train") & groups["is_day"]
    if params.train_scope == "offgrid":
        # 沿用 Ridge 和 LightGBM，以目标时刻的运行模式筛选训练范围。
        training &= groups["regime"].eq("offgrid")
    validation = groups["split"].eq("validation") & groups["is_day"]
    train = training.to_numpy(dtype=bool, na_value=False)
    val = validation.to_numpy(dtype=bool, na_value=False)
    if not train.any() or not val.any():
        raise ValueError("训练集和验证集都需要窗口完整的白天样本。")
    if max_epochs < 1:
        raise ValueError("至少需要训练一个 epoch。")

    torch.set_num_threads(CPU_THREADS)
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.use_deterministic_algorithms(True)
    permutation = torch.Generator(device="cpu").manual_seed(seed)

    train_seq, train_known, train_y = X_seq[train], X_known[train], y[train]
    scaler = fit_scaler(train_seq, train_known, train_y)
    train_seq, train_known = scaler.inputs(train_seq, train_known)
    train_targets = torch.from_numpy(((train_y - scaler.y_mean) / scaler.y_std).astype(np.float32))
    val_seq, val_known = scaler.inputs(X_seq[val], X_known[val])
    val_y = y[val].astype(np.float64)

    model = RNNModel(params.cell).to("cpu")
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.L1Loss()
    history = []
    best_mae = float("inf")
    best_epoch = 0
    best_weights = None
    for epoch in range(1, max_epochs + 1):
        model.train()
        loss_sum = 0.0
        # 只换训练窗口之间的顺序，窗口内部的时间顺序和各集的归属保持原样。
        order = torch.randperm(len(train_targets), generator=permutation, device="cpu")
        for batch in order.split(BATCH_SIZE):
            optimizer.zero_grad()
            predicted = model(train_seq[batch], train_known[batch])
            loss = loss_fn(predicted, train_targets[batch])
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(batch)

        val_prediction = _predict_w(model, scaler, val_seq, val_known)
        val_mae = float(np.abs(val_prediction - val_y).mean())
        history.append((epoch, loss_sum / len(train_targets), val_mae))
        if val_mae < best_mae:
            best_mae = val_mae
            best_epoch = epoch
            # 保存独立副本，后面继续更新模型时保留这个 epoch 的权重。
            best_weights = deepcopy(model.state_dict())
        if epoch - best_epoch >= PATIENCE:
            break

    if best_weights is None:
        raise ValueError("验证集白天 MAE 无法计算，未选出最佳 epoch。")
    model.load_state_dict(best_weights)
    curve = pd.DataFrame(history, columns=["epoch", "train_loss", "validation_mae_w"])
    return RNNFit(model, scaler, curve, best_epoch, len(train_targets), perf_counter() - start)


def predict_day(fit: RNNFit, X_seq: np.ndarray, X_known: np.ndarray) -> np.ndarray:
    """用已恢复最佳权重的模型，预测窗口完整的白天样本。"""
    sequence, known = fit.scaler.inputs(X_seq, X_known)
    return _predict_w(fit.model, fit.scaler, sequence, known)


def build_windows(data: pd.DataFrame, horizon: int, length: int) -> Windows:
    """构造窗口并报告剔除数，白天训练前还会按目标时刻筛选。"""
    windows = make_windows(data, horizon, length)
    groups = windows[-1]
    counts = groups.attrs["n_dropped_by_split"]
    by_split = "，".join(f"{split} {counts.get(split, 0):,}" for split in dataset.SPLIT_RANGES)
    print(
        f"h={horizon} L={length}：完整样本 {len(groups):,}，"
        f"剔除 {groups.attrs['n_dropped']:,}（{by_split}）",
        flush=True,
    )
    return windows


def search_validation(data: pd.DataFrame) -> pd.DataFrame:
    """只凭 h=3 验证集白天误差选出八组中的一组。"""
    validation_candidates = data["split"].eq("validation") & data["is_day"]
    rows = []
    for length in (12, 36):
        windows = build_windows(data, MAIN_HORIZON, length)
        groups = windows[-1]
        validation = groups["split"].eq("validation") & groups["is_day"]
        for cell, train_scope in product(("GRU", "LSTM"), linear_model.TRAINING_SCOPES):
            params = RNNConfig(cell, length, train_scope)
            fit = fit_rnn(windows, params, seed=0)
            best_mae = fit.history["validation_mae_w"].min()
            rows.append({
                "cell": cell,
                "length": length,
                "train_scope": train_scope,
                "mae_w": best_mae,
                "best_epoch": fit.best_epoch,
                "epochs_run": len(fit.history),
                "train_n_samples": fit.train_n_samples,
                "train_seconds": fit.seconds,
                "n_samples": int(validation.sum()),
                "n_dropped": int(validation_candidates.sum() - validation.sum()),
            })
            print(
                f"  {cell:4s} L={length} {train_scope:7s}：验证白天 MAE {best_mae:.2f} W，"
                f"最佳第 {fit.best_epoch}/{len(fit.history)} 轮，耗时 {fit.seconds:.1f} 秒",
                flush=True,
            )

    search = pd.DataFrame(rows)
    search["selected"] = search.index == search["mae_w"].idxmin()
    return search


def make_rnn_predictions(fit: RNNFit, windows: Windows, features: pd.DataFrame) -> pd.Series:
    """白天使用完整窗口，夜间沿用持续性；缺测行保留给 evaluate 计数。"""
    sequence, known, _, target_times, groups = windows
    prediction = features["lag_0"].where(~features["is_day"]).clip(lower=0)
    # 白天有窗口的目标才交给网络，且只预测当前请求的时间范围。
    day = groups["is_day"].to_numpy(dtype=bool) & target_times.isin(features.index)
    if day.any():
        prediction.loc[target_times[day]] = predict_day(fit, sequence[day], known[day])
    return prediction


def shared_prediction_mask(predictions: pd.DataFrame) -> pd.Series:
    """找出四种方法都能给出预测的目标时刻。"""
    return predictions[list(MODEL_COLUMNS)].notna().all(axis=1)


def score_common_samples(predictions: pd.DataFrame) -> pd.DataFrame:
    """四种方法使用同一批可评分的目标，技能分数也使用这批持续性预测。"""
    shared = shared_prediction_mask(predictions)
    common = predictions[linear_model.EVALUATION_COLUMNS + ["horizon"]].copy()
    metrics = []
    for model in MODEL_COLUMNS:
        common["prediction"] = predictions[model].where(shared)
        scores = evaluate.evaluate(common)
        scores.insert(0, "model", model)
        metrics.append(scores)

    comparison = pd.concat(metrics, ignore_index=True)
    reference = metrics[0][SCORE_GROUPS + ["mae_w", "rmse_w"]].rename(
        columns={"mae_w": "persistence_mae_w", "rmse_w": "persistence_rmse_w"},
    )
    comparison = comparison.merge(reference, on=SCORE_GROUPS, validate="many_to_one")
    for metric in ("mae", "rmse"):
        error = comparison.pop(f"persistence_{metric}_w")
        comparison[f"{metric}_skill"] = 1 - comparison[f"{metric}_w"] / error.where(error.ne(0))
    return comparison


def score_seeds(
    test: pd.DataFrame, features: pd.DataFrame, windows: Windows,
    fits: dict[int, RNNFit], test_scores: pd.DataFrame,
) -> pd.DataFrame:
    """五个种子都用该提前量四方比较中的同一批测试集白天样本。"""
    shared = shared_prediction_mask(test) & test["actual"].notna()
    common = test.loc[
        shared & test["is_day"], linear_model.EVALUATION_COLUMNS + ["horizon"]
    ].copy()
    common_features = features.loc[common.index]
    persistence = test_scores.loc[test_scores["model"].eq("persistence")].set_index("subset")
    rows = []
    for seed, fit in fits.items():
        # 种子 0 直接用四方比较里的预测，其他种子也在这批样本上评分。
        if seed == 0:
            common["prediction"] = test.loc[common.index, "rnn"]
        else:
            common["prediction"] = make_rnn_predictions(fit, windows, common_features)
        if common["prediction"].isna().any():
            raise ValueError(f"种子 {seed} 没有覆盖四方比较用的样本。")
        scores = evaluate.evaluate(common)
        scores = scores.loc[scores["subset"].isin(SEED_SUBSETS)].copy()
        reference = scores["subset"].map(persistence["mae_w"])
        scores["mae_skill"] = 1 - scores["mae_w"] / reference.where(reference.ne(0))
        scores["seed"] = seed
        scores["best_epoch"] = fit.best_epoch
        rows.append(scores)

    columns = ["horizon", "seed", "subset", "mae_w", "rmse_w", "mae_skill", "n_samples", "best_epoch"]
    return pd.concat(rows, ignore_index=True)[columns]


def summarize_seeds(variation: pd.DataFrame, test_scores: pd.DataFrame) -> pd.DataFrame:
    """按提前量和子集汇总五个种子，并与同样本的 LightGBM 比较。"""
    groups = ["horizon", "subset"]
    # pandas 的 std 默认用 ddof=1，计算样本标准差。
    summary = variation.groupby(groups, sort=False)["mae_w"].agg(
        gru_mean_mae_w="mean", gru_std_mae_w="std", gru_min_mae_w="min", gru_max_mae_w="max",
    ).reset_index()
    lightgbm = test_scores.loc[test_scores["model"].eq("lightgbm"), groups + ["mae_w"]]
    lightgbm = lightgbm.rename(columns={"mae_w": "lightgbm_mae_w"})
    summary = summary.merge(lightgbm, on=groups, how="left", validate="one_to_one")
    summary["delta_mae_w"] = summary["gru_mean_mae_w"] - summary["lightgbm_mae_w"]
    return summary


def plot_learning_curve(fit: RNNFit, path: Path) -> None:
    """纵轴各自保留单位，标出保留权重的轮次和训练结束的轮次。"""
    history = fit.history
    end = int(history["epoch"].iloc[-1])
    fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True, layout="constrained")
    fig.suptitle("RNN learning curves (15-minute horizon, seed 0)")
    for ax, column, label, color in (
        (axes[0], "train_loss", "Training L1 (standardized)", "#0072b2"),
        (axes[1], "validation_mae_w", "Validation daytime MAE (W)", "#d55e00"),
    ):
        ax.plot(history["epoch"], history[column], color=color)
        ax.axvline(fit.best_epoch, color="#00846a", linestyle="--",
                   label=f"Best epoch ({fit.best_epoch})")
        ax.axvline(end, color="#626874", linestyle=":", label=f"Training end ({end})")
        ax.set_ylabel(label)
        ax.grid(alpha=0.25)
    axes[0].legend()
    axes[1].set_xlabel("Epoch")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_test_days(predictions: pd.DataFrame, path: Path) -> None:
    """按原方法选出同三个测试日，画出实测和三条预测线。"""
    days = baseline.select_test_days(predictions)
    fig, axes = plt.subplots(len(days), 1, figsize=(11, 9), sharey=True, layout="constrained")
    fig.suptitle("15-minute-ahead PV forecasts on three test days")
    for position, (ax, (label, date, energy)) in enumerate(zip(axes, days)):
        end = date + pd.Timedelta(days=1)
        day = predictions.loc[(predictions.index > date) & (predictions.index <= end)]
        ax.plot(day.index, day["actual"], color="#202631", lw=1.7, label="Actual")
        ax.plot(day.index, day["persistence"], color="#0072b2", lw=1.2,
                linestyle="--", label="Persistence")
        ax.plot(day.index, day["lightgbm"], color="#00846a", lw=1.2, label="LightGBM")
        ax.plot(day.index, day["rnn"], color="#943db8", lw=1.2, label="RNN")
        ax.set_title(f"{date:%Y-%m-%d}  |  {label}  |  {energy:.2f} kWh")
        ax.set_ylabel("PV power (W)")
        ax.set_xlim(date, end)
        ax.xaxis.set_major_locator(mdates.HourLocator(byhour=range(0, 24, 4), tz=config.TIMEZONE))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M", tz=config.TIMEZONE))
        ax.grid(alpha=0.25)
        if position == 0:
            ax.legend(loc="upper right", ncols=4)

    fig.supxlabel(f"Local target time ({config.TIMEZONE})")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("测试集代表日：" + "，".join(f"{date:%Y-%m-%d}" for _, date, _ in days))


def plot_skill_vs_horizon(day_scores: pd.DataFrame, variation: pd.DataFrame, path: Path) -> None:
    """展示测试集白天三个学习模型在各提前量上的 MAE 技能分数。"""
    minutes = int(dataset.INTERVAL / pd.Timedelta(minutes=1))
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    ax.axhline(0, color="#626874", lw=1, linestyle="--")
    for model, label, color, marker in (
        ("ridge", "Ridge", "#d55e00", "s"),
        ("lightgbm", "LightGBM", "#00846a", "o"),
    ):
        scores = day_scores.loc[day_scores["model"].eq(model)].sort_values("horizon")
        ax.plot(scores["horizon"] * minutes, scores["mae_skill"],
                color=color, marker=marker, label=label)
    seed_day = variation.loc[variation["subset"].eq("day")]
    skill = seed_day.groupby("horizon")["mae_skill"]
    mean_skill = skill.mean()
    ax.errorbar(
        mean_skill.index * minutes, mean_skill, yerr=skill.std(ddof=1),
        color="#943db8", marker="^", capsize=4, label=f"GRU ({len(SEEDS)} seeds, mean ± 1 SD)",
    )
    ax.set_title("Test daytime MAE skill on matched samples")
    ax.set_xlabel("Forecast horizon (min)")
    ax.set_ylabel("MAE skill vs. persistence")
    ax.set_xticks([horizon * minutes for horizon in HORIZONS])
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_heldout_predictions(
    predictions: pd.DataFrame,
    seed_fits: dict[int, dict[int, RNNFit]],
    windows_by_horizon: dict[int, Windows],
    features_by_horizon: dict[int, pd.DataFrame],
) -> pd.DataFrame:
    """把验证集和测试集上所有模型的逐样本预测存成一张长表。

    以后要换一种基线（例如晴空持续性）重新计分时，直接读这个文件，
    不必再训练一遍模型，也避免在同一进程里同时加载 LightGBM 和 PyTorch。
    rnn_seed0 就是四方比较里的 rnn 列；其他种子在同一批行上重新预测。
    """
    parts = []
    for horizon, part in predictions.groupby("horizon", sort=True):
        part = part.copy()
        held_out = features_by_horizon[horizon].loc[part.index]
        part["rnn_seed0"] = part["rnn"]
        for seed, fit in seed_fits[horizon].items():
            if seed == 0:
                continue
            part[f"rnn_seed{seed}"] = make_rnn_predictions(fit, windows_by_horizon[horizon], held_out)
        parts.append(part.drop(columns="rnn"))
    table = pd.concat(parts)
    table.index.name = "target_time"
    table = table.reset_index()
    columns = (
        ["target_time", "horizon", "split", "actual", "is_day", "regime", "curtailment",
         "persistence", "ridge", "lightgbm"]
        + [f"rnn_seed{seed}" for seed in SEEDS]
    )
    table = table[columns]
    HELDOUT_PREDICTIONS_PATH.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(HELDOUT_PREDICTIONS_PATH, engine="pyarrow")
    return table


def main() -> None:
    """完成选参和训练后，统一生成测试预测、指标和图表。"""
    plt.switch_backend("Agg")
    data = pd.read_parquet(dataset.DATASET_PATH)
    search = search_validation(data)
    best = search.loc[search["selected"]].iloc[0]
    params = RNNConfig(best["cell"], int(best["length"]), best["train_scope"])
    print(f"验证集选出 {params.cell} L={params.length} {params.train_scope}。", flush=True)

    features_by_horizon = {h: make_features(data, h) for h in HORIZONS}
    windows_by_horizon = {h: build_windows(data, h, params.length) for h in HORIZONS}
    seed_fits = {}
    for horizon, windows in windows_by_horizon.items():
        seed_fits[horizon] = {}
        for seed in SEEDS:
            fit = fit_rnn(windows, params, seed=seed)
            seed_fits[horizon][seed] = fit
            print(
                f"最终 RNN h={horizon} 种子 {seed}：最佳第 {fit.best_epoch}/{len(fit.history)} 轮，"
                f"耗时 {fit.seconds:.1f} 秒",
                flush=True,
            )

    lightgbm_models = {}
    ridge_models = {}
    for horizon, features in features_by_horizon.items():
        iterations = LIGHTGBM_H3_ITERATION if horizon == MAIN_HORIZON else None
        lightgbm_models[horizon], _ = lightgbm_model.fit_final_model(
            features, LIGHTGBM_PARAMS, horizon, best_iteration=iterations,
        )
        training = linear_model.select_training_rows(features, RIDGE_SCOPE, horizon)
        ridge_models[horizon] = linear_model.fit_model(training, RIDGE_ALPHA)

    print("训练完成，开始最终评估。", flush=True)
    matched_predictions = []
    training_predictions = []
    for horizon, features in features_by_horizon.items():
        fit = seed_fits[horizon][0]
        windows = windows_by_horizon[horizon]
        held_out = features.loc[features["split"].isin(["validation", "test"])]
        predictions = lightgbm_model.make_comparison_predictions(
            lightgbm_models[horizon], ridge_models[horizon], held_out, horizon,
        )
        predictions["rnn"] = make_rnn_predictions(fit, windows, held_out)
        matched_predictions.append(predictions)

        training = features.loc[features["split"].eq("train")]
        training_scores = training[linear_model.EVALUATION_COLUMNS].copy()
        training_scores["horizon"] = horizon
        training_scores["prediction"] = make_rnn_predictions(fit, windows, training)
        training_predictions.append(training_scores)

    predictions = pd.concat(matched_predictions)
    comparison = score_common_samples(predictions)
    train_metrics = evaluate.evaluate(pd.concat(training_predictions))
    # 与 LightGBM 一致，验证/测试的 RNN 指标复用四方同样本分数。
    metrics = pd.concat([
        train_metrics,
        comparison.loc[comparison["model"].eq("rnn"), train_metrics.columns],
    ], ignore_index=True)
    test_predictions = predictions.loc[predictions["split"].eq("test")]
    test_scores = comparison.loc[comparison["split"].eq("test")]
    day_scores = test_scores.loc[test_scores["subset"].eq("day")]
    variation = pd.concat([
        score_seeds(
            test_predictions.loc[test_predictions["horizon"].eq(horizon)],
            features_by_horizon[horizon], windows_by_horizon[horizon], seed_fits[horizon],
            test_scores.loc[test_scores["horizon"].eq(horizon)],
        )
        for horizon in HORIZONS
    ], ignore_index=True)
    summary = summarize_seeds(variation, test_scores)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, table in (
        ("metrics", metrics), ("validation_search", search),
        ("seed_variation", variation), ("seed_summary", summary), ("comparison", comparison),
    ):
        table.to_csv(OUT_DIR / f"{name}.csv", index=False, float_format="%.6f")
    main_test = test_predictions.loc[test_predictions["horizon"].eq(MAIN_HORIZON)]
    plot_learning_curve(seed_fits[MAIN_HORIZON][0], OUT_DIR / "learning_curve_h3.png")
    plot_test_days(main_test, OUT_DIR / "test_days_h3.png")
    plot_skill_vs_horizon(day_scores, variation, OUT_DIR / "skill_vs_horizon.png")
    saved = save_heldout_predictions(
        predictions, seed_fits, windows_by_horizon, features_by_horizon,
    )
    print(f"已保存 {len(saved):,} 行逐样本预测到 {HELDOUT_PREDICTIONS_PATH}")

    print("测试集白天，同样本 MAE / RMSE（W）和技能分数：")
    columns = ["model", "horizon", "mae_w", "rmse_w", "n_samples", "mae_skill", "rmse_skill"]
    print(day_scores[columns].to_string(index=False, float_format="{:.3f}".format))
    print("五个种子的 MAE 汇总和与 LightGBM 的差值（W）：")
    print(summary.to_string(index=False, float_format="{:.3f}".format))
    print(f"已保存指标和图表到 {OUT_DIR}")


if __name__ == "__main__":
    main()
