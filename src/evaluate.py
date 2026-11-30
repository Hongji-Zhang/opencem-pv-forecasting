"""按时间划分、提前量和目标时刻的状态评估光伏功率预测。

使用方法：在模型脚本中导入 evaluate 函数，传入已对齐的预测结果。
"""

import pandas as pd


def evaluate(predictions: pd.DataFrame) -> pd.DataFrame:
    """评估一个模型，MAE 和 RMSE 的单位都是 W。

    输入以目标时刻为索引，每行对应一个提前量（horizon，单位为步）。
    actual 和 prediction 是同一目标时刻的实测值和预测值。
    split、is_day、regime、curtailment 也都对应目标时刻。
    每组返回有效样本数和因实测值或预测值缺失而剔除的样本数。
    """
    rows = []
    for (split, horizon), group in predictions.groupby(["split", "horizon"], sort=False):
        day = group["is_day"]
        subsets = {
            "all": pd.Series(True, index=group.index),
            "day": day,
            "day_grid": day & group["regime"].eq("grid"),
            "day_offgrid": day & group["regime"].eq("offgrid"),
            "day_curtailed": day & group["curtailment"].eq("curtailed"),
            "day_free": day & group["curtailment"].eq("free"),
            "day_curtail_unknown": day & group["curtailment"].isna(),
        }
        for subset, mask in subsets.items():
            selected = group.loc[mask, ["actual", "prediction"]]
            # 组内逐行剔除缺失记录。两列都缺失时，也只算剔除一条。
            paired = selected.dropna()
            errors = paired["prediction"].astype(float) - paired["actual"].astype(float)
            mae = errors.abs().mean()
            rmse = errors.pow(2).mean() ** 0.5
            rows.append((split, horizon, subset, mae, rmse, len(paired), len(selected) - len(paired)))

    return pd.DataFrame(
        rows,
        columns=["split", "horizon", "subset", "mae_w", "rmse_w", "n_samples", "n_dropped"],
    )
