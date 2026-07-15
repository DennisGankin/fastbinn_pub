import numpy as np
import pandas as pd


def zscore_col_zscore_row(df, attribution_col="Attribution Score", log=True, eps=1e-48):
    if log:
        df[attribution_col] = np.abs(df[attribution_col]) + 1e-48
        df[attribution_col] = np.log(df[attribution_col])

    model_cols = [col for col in df.columns if col.startswith("Model")]
    df = df.copy()

    def _zscore_or_zero(x):
        std = x.std(ddof=0)
        if pd.isna(std) or std < eps:
            return pd.Series(0.0, index=x.index)
        return (x - x.mean()) / std

    # zscore each model column per layer; constant/near-constant groups become 0
    for col in model_cols:
        df[col] = df.groupby("Layer")[col].transform(_zscore_or_zero)

    # same for attribution_col
    df[attribution_col] = df.groupby("Layer")[attribution_col].transform(
        _zscore_or_zero
    )

    # Then z-score across rows with mean and std of models
    row_mean = df[model_cols].mean(axis=1)
    row_std = df[model_cols].std(axis=1, ddof=0)
    row_zscore = (df[attribution_col] - row_mean) / row_std

    # For rows with zero/near-zero std across models, set z-score to 0
    row_zscore = row_zscore.where(row_std >= eps, 0.0).fillna(0.0)

    return row_zscore


def zscore_and_quantile_norm(
    df, attribution_col="Attribution Score", layer_col="Layer", log=True
):
    """
    Run zscore_col_zscore_row first, then apply quantile normalization per layer.
    """
    zscores = zscore_col_zscore_row(df.copy(), attribution_col=attribution_col, log=log)
    zscore_quantiles = zscores.groupby(df[layer_col]).rank(method="average", pct=True)
    zscore_quantiles = zscore_quantiles.clip(1e-16, 1 - 1e-16)
    return zscore_quantiles


def normalize_random_df(df, model_cols=None, log=True):

    if model_cols is None:
        model_cols = [col for col in df.columns if col.startswith("Model")]
    df = df.copy()

    # log
    if log:
        df[model_cols] = np.log(np.abs(df[model_cols]) + 1e-48)
    else:
        df[model_cols] = np.abs(df[model_cols])
    assert (
        not df[model_cols].isnull().values.any()
    ), "NaN values found after log transformation"

    df["simple_median"] = df[model_cols].median(axis=1)
    df["simple_mean"] = df[model_cols].mean(axis=1)
    df["simple_std"] = df[model_cols].std(axis=1)

    # Group by Layer and apply z-score normalization to model columns
    df[model_cols] = df.groupby("Layer")[model_cols].transform(
        lambda x: (x - x.mean()) / x.std()
    )

    # compute reference_median using the z-scored model columns
    df["reference_median"] = df[model_cols].median(axis=1)
    df["reference_mean"] = df[model_cols].mean(axis=1)
    df["reference_std"] = df[model_cols].std(axis=1)

    return df
