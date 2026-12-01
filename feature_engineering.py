"""Feature engineering for foundry order duration prediction.

FoundryPattern is a RECURRING mold/pattern. At prediction time (when an order is planned) only
the Basic (planned) dates and static order attributes are known - ActualStartDate,
ActualFinishDate, and ActualHours for THIS order don't exist yet. The signal comes from how long
and how efficiently PREVIOUS orders of the SAME FoundryPattern actually ran, so history features
are built per FoundryPattern using only prior orders (sorted by BasicStartDate, shifted by one
order so the current/future order's own actuals never leak in).
"""
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import f_regression
from sklearn.preprocessing import StandardScaler

RAW_PATH = "data/raw/synthetic_foundry_orders.csv"
OUT_DIR = "data/processed"
TARGET = "actual_duration_days"
ROLLING_WINDOW = 3
DATE_COLS = ["BasicStartDate", "BasicFinishDate", "ActualStartDate", "ActualFinishDate"]
CATEGORICAL_COLS = ["CastSize", "Material", "MaterialDescription", "MetalType", "MaterialSpec", "Project"]

# These only exist once an order has actually run - never available for the CURRENT/future
# order at prediction time. Read only to build the target and shifted history features below,
# then dropped before modeling so they can't leak into the current row's own feature vector.
POST_EXECUTION_COLS = ["ActualStartDate", "ActualFinishDate", "ActualHours"]

# Near-duplicate / highly collinear features (corr > 0.9, per select_features's redundant_pairs
# diagnostic). Dropped to avoid multicollinearity:
# - planned_duration_days duplicates EstHours (BasicFinishDate is derived straight from EstHours)
# - prev_duration / expanding_mean_duration are subsumed by rolling_mean_duration, kept here since
#   a short rolling window adapts to a pattern's drift faster than an ever-growing expanding mean
# - prev_actual_hours is subsumed by rolling_mean_actual_hours
# - quarter is subsumed by month
REDUNDANT_FEATURES = [
    "planned_duration_days", "prev_duration", "expanding_mean_duration",
    "prev_actual_hours", "quarter",
]


def create_target_column(df: pd.DataFrame) -> pd.DataFrame:
    """Create the prediction target: order duration in days (ActualFinishDate - ActualStartDate)."""
    df = df.copy()
    df[TARGET] = (df["ActualFinishDate"] - df["ActualStartDate"]) / pd.Timedelta(days=1)
    return df


def load_and_clean(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=DATE_COLS)
    df = df.drop_duplicates(subset="OrderNumber").reset_index(drop=True)
    # Orders with no ActualStartDate/ActualFinishDate haven't actually run yet (still open or
    # not started) - there's no target to compute, and they can't be used as history either.
    df = df.dropna(subset=["ActualStartDate", "ActualFinishDate"]).reset_index(drop=True)
    df["ActualHours"] = df.groupby("MetalType")["ActualHours"].transform(lambda s: s.fillna(s.median()))
    df = create_target_column(df)
    return df.sort_values(["FoundryPattern", "BasicStartDate"]).reset_index(drop=True)


def add_history_features(df: pd.DataFrame) -> pd.DataFrame:
    """Per-FoundryPattern history, using only PRIOR orders (shift(1) in BasicStartDate order)."""
    df = df.copy()
    grp_duration = df.groupby("FoundryPattern")[TARGET]

    df["run_sequence_number"] = grp_duration.cumcount()
    df["prev_duration"] = grp_duration.shift(1)
    df["rolling_mean_duration"] = grp_duration.transform(
        lambda s: s.shift(1).rolling(ROLLING_WINDOW, min_periods=1).mean()
    )
    df["rolling_std_duration"] = grp_duration.transform(
        lambda s: s.shift(1).rolling(ROLLING_WINDOW, min_periods=2).std()
    )
    df["expanding_mean_duration"] = grp_duration.transform(lambda s: s.shift(1).expanding().mean())
    df["duration_trend"] = df["prev_duration"] - df["rolling_mean_duration"]

    grp_hours = df.groupby("FoundryPattern")["ActualHours"]
    df["prev_actual_hours"] = grp_hours.shift(1)
    df["rolling_mean_actual_hours"] = grp_hours.transform(
        lambda s: s.shift(1).rolling(ROLLING_WINDOW, min_periods=1).mean()
    )

    prev_finish = df.groupby("FoundryPattern")["ActualFinishDate"].shift(1)
    df["time_since_prev_order_days"] = (df["BasicStartDate"] - prev_finish) / pd.Timedelta(days=1)

    start_slip_days = (df["ActualStartDate"] - df["BasicStartDate"]) / pd.Timedelta(days=1)
    df["prev_start_slip_days"] = start_slip_days.groupby(df["FoundryPattern"]).shift(1)

    # Cold start: a pattern's first order has no history. Fall back to the metal type's median
    # (computed only from rows that already have history, so the fallback itself can't leak a
    # pattern's own first-order value).
    has_history = df["run_sequence_number"] > 0
    duration_fallback = df.loc[has_history].groupby("MetalType")[TARGET].median()
    hours_fallback = df.loc[has_history].groupby("MetalType")["ActualHours"].median()

    for col in ["prev_duration", "rolling_mean_duration", "expanding_mean_duration"]:
        df[col] = df[col].fillna(df["MetalType"].map(duration_fallback))
    for col in ["prev_actual_hours", "rolling_mean_actual_hours"]:
        df[col] = df[col].fillna(df["MetalType"].map(hours_fallback))

    df["rolling_std_duration"] = df["rolling_std_duration"].fillna(0)
    df["duration_trend"] = df["duration_trend"].fillna(0)
    df["time_since_prev_order_days"] = df["time_since_prev_order_days"].fillna(-1)
    df["prev_start_slip_days"] = df["prev_start_slip_days"].fillna(0)
    df["is_first_run"] = (~has_history).astype(int)

    return df


def create_features(df: pd.DataFrame) -> pd.DataFrame:
    """Row-level features built only from what's known at planning time (Basic dates, order
    attributes, EstHours) - never from ActualStartDate/ActualFinishDate/ActualHours."""
    df = df.copy()
    df["planned_duration_days"] = (df["BasicFinishDate"] - df["BasicStartDate"]) / pd.Timedelta(days=1)
    df["log_qty_target"] = np.log1p(df["QtyTarget"])
    df["log_pour_weight"] = np.log1p(df["PourWeigh"])
    df["weight_per_unit"] = df["PourWeigh"] / df["QtyTarget"]

    df["day_of_week"] = df["BasicStartDate"].dt.day_of_week
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["month"] = df["BasicStartDate"].dt.month
    df["quarter"] = df["BasicStartDate"].dt.quarter

    df = pd.get_dummies(df, columns=CATEGORICAL_COLS, drop_first=True, dtype=int)
    return df


def select_features(df: pd.DataFrame, target: str) -> dict:
    numeric_cols = df.select_dtypes(include=[np.number]).columns.drop(target)

    variances = df[numeric_cols].var()
    near_zero_variance = variances[variances < 1e-6].index.tolist()

    corr_with_target = df[numeric_cols].corrwith(df[target]).sort_values(key=abs, ascending=False)

    f_stats, p_values = f_regression(df[numeric_cols].fillna(0), df[target])
    anova_scores = pd.Series(p_values, index=numeric_cols).sort_values()

    rf = RandomForestRegressor(n_estimators=200, max_depth=8, random_state=42, n_jobs=-1)
    rf.fit(df[numeric_cols].fillna(0), df[target])
    importance = pd.Series(rf.feature_importances_, index=numeric_cols).sort_values(ascending=False)

    corr_matrix = df[numeric_cols].corr().abs()
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    redundant_pairs = [
        (col, row, upper.loc[row, col])
        for col in upper.columns
        for row in upper.index
        if pd.notna(upper.loc[row, col]) and upper.loc[row, col] > 0.9
    ]

    return {
        "near_zero_variance": near_zero_variance,
        "corr_with_target": corr_with_target,
        "anova_p_values": anova_scores,
        "rf_importance": importance,
        "redundant_pairs": redundant_pairs,
    }


def time_based_split(df: pd.DataFrame, target: str, drop_cols: list[str]):
    """Split by BasicStartDate (not randomly): earliest 70% train, next 15% val, last 15% test,
    so validation mirrors production - predicting an order planned for a LATER date using only
    history accumulated up to that point."""
    df = df.sort_values("BasicStartDate").reset_index(drop=True)
    n = len(df)
    train_end = int(n * 0.70)
    val_end = int(n * 0.85)

    feature_cols = [c for c in df.columns if c not in drop_cols + [target]]

    non_numeric = df[feature_cols].select_dtypes(exclude=[np.number]).columns.tolist()
    if non_numeric:
        raise ValueError(
            f"Non-numeric columns reached the scaler: {non_numeric}. "
            "Add them to CATEGORICAL_COLS (to encode) or to drop_cols (to exclude)."
        )

    train_df, val_df, test_df = df.iloc[:train_end], df.iloc[train_end:val_end], df.iloc[val_end:]

    scaler = StandardScaler()
    X_train = pd.DataFrame(scaler.fit_transform(train_df[feature_cols]), columns=feature_cols)
    X_val = pd.DataFrame(scaler.transform(val_df[feature_cols]), columns=feature_cols)
    X_test = pd.DataFrame(scaler.transform(test_df[feature_cols]), columns=feature_cols)

    scaler_params = {
        "feature_names": feature_cols,
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
    }
    splits = (
        (X_train, train_df[target].reset_index(drop=True)),
        (X_val, val_df[target].reset_index(drop=True)),
        (X_test, test_df[target].reset_index(drop=True)),
    )
    return splits, scaler_params


def main():
    df = load_and_clean(RAW_PATH)
    df = add_history_features(df)
    df = create_features(df)

    drop_cols = [
        "FoundryPattern", "OrderNumber", "BasicStartDate", "BasicFinishDate",
    ] + POST_EXECUTION_COLS + REDUNDANT_FEATURES

    model_df = df.drop(columns=drop_cols)
    selection = select_features(model_df, TARGET)

    print("Near-zero-variance features:", selection["near_zero_variance"] or "none")
    print("\nTop correlations with target:\n", selection["corr_with_target"].head(12))
    print("\nTop RF feature importances:\n", selection["rf_importance"].head(12))
    print("\nLowest ANOVA p-values:\n", selection["anova_p_values"].head(12))
    print("\nRedundant feature pairs (|corr| > 0.9):", selection["redundant_pairs"] or "none")

    (train, val, test), scaler_params = time_based_split(
        df, TARGET, drop_cols + selection["near_zero_variance"]
    )

    train[0].assign(**{TARGET: train[1]}).to_csv(f"{OUT_DIR}/train.csv", index=False)
    val[0].assign(**{TARGET: val[1]}).to_csv(f"{OUT_DIR}/val.csv", index=False)
    test[0].assign(**{TARGET: test[1]}).to_csv(f"{OUT_DIR}/test.csv", index=False)

    with open(f"{OUT_DIR}/scaler_params.json", "w") as f:
        json.dump(scaler_params, f, indent=2)

    print(f"\nSaved time-ordered train/val/test splits and scaler_params.json to {OUT_DIR}/")
    print(f"Train: {train[0].shape}, Val: {val[0].shape}, Test: {test[0].shape}")


if __name__ == "__main__":
    main()
