"""Feature engineering for job-duration prediction using each job_id's own run history.

job_id is a RECURRING scheduled job. The key signal is how long previous runs of the
SAME job_id took (actual_finish - actual_start), so history features are built per
job_id and shifted by one run to avoid leaking the current/future run's own duration.
"""
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import f_regression
from sklearn.preprocessing import StandardScaler

RAW_PATH = "data/raw/synthetic_job_runs.csv"
OUT_DIR = "data/processed"
TARGET = "actual_duration_days"
PRIORITY_ORDER = {"low": 0, "medium": 1, "high": 2, "critical": 3}
ROLLING_WINDOW = 3


def create_target_column(df: pd.DataFrame) -> pd.DataFrame:
    """Create the prediction target: job duration in days (actual_finish - actual_start)."""
    df = df.copy()
    df[TARGET] = (df["actual_finish"] - df["actual_start"]) / pd.Timedelta(days=1)
    return df.drop(columns=["actual_duration_sec"], errors="ignore")


def load_and_clean(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["actual_start", "actual_finish"])
    df = df.drop_duplicates(subset="run_id").reset_index(drop=True)
    df["memory_gb"] = df.groupby("cpu_cores")["memory_gb"].transform(lambda s: s.fillna(s.median()))
    df = create_target_column(df)
    return df.sort_values(["job_id", "actual_start"]).reset_index(drop=True)


def add_history_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    grp = df.groupby("job_id")[TARGET]

    df["run_sequence_number"] = grp.cumcount()
    df["prev_duration"] = grp.shift(1)
    df["rolling_mean_duration"] = grp.transform(
        lambda s: s.shift(1).rolling(ROLLING_WINDOW, min_periods=1).mean()
    )
    df["rolling_std_duration"] = grp.transform(
        lambda s: s.shift(1).rolling(ROLLING_WINDOW, min_periods=2).std()
    )
    df["expanding_mean_duration"] = grp.transform(lambda s: s.shift(1).expanding().mean())
    df["duration_trend"] = df["prev_duration"] - df["rolling_mean_duration"]

    prev_finish = df.groupby("job_id")["actual_finish"].shift(1)
    df["time_since_prev_run_days"] = (df["actual_start"] - prev_finish) / pd.Timedelta(days=1)

    # Cold start: a job_id's first run has no history. Fall back to the job_type's
    # median duration (computed only from rows that already have history, i.e. not
    # first runs, so the fallback itself doesn't leak a job's own first-run duration).
    has_history = df["run_sequence_number"] > 0
    job_type_fallback = df.loc[has_history].groupby("job_type")[TARGET].median()

    history_cols = ["prev_duration", "rolling_mean_duration", "expanding_mean_duration"]
    for col in history_cols:
        fallback = df["job_type"].map(job_type_fallback)
        df[col] = df[col].fillna(fallback)
    df["rolling_std_duration"] = df["rolling_std_duration"].fillna(0)
    df["duration_trend"] = df["duration_trend"].fillna(0)
    df["time_since_prev_run_days"] = df["time_since_prev_run_days"].fillna(-1)
    df["is_first_run"] = (~has_history).astype(int)

    return df


def create_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["priority_rank"] = df["priority"].map(PRIORITY_ORDER)
    df["log_size_mb"] = np.log1p(df["size_mb"])
    df["complexity_score"] = df["log_size_mb"] * (1 + df["dependencies"]) / df["cpu_cores"]
    df["resource_ratio"] = df["memory_gb"] / df["cpu_cores"]
    df["dependency_density"] = (df["dependencies"] / df["log_size_mb"].replace(0, np.nan)).fillna(0)

    df["day_of_week"] = df["actual_start"].dt.day_of_week
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["month"] = df["actual_start"].dt.month
    df["hour_of_day"] = df["actual_start"].dt.hour

    job_type_dummies = pd.get_dummies(df["job_type"], prefix="job_type", drop_first=True)
    df = pd.concat([df, job_type_dummies], axis=1)
    for col in job_type_dummies.columns:
        df[f"{col}_x_priority"] = job_type_dummies[col] * df["priority_rank"]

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
    """Split by actual_start (not randomly): earliest 70% train, next 15% val, last 15%
    test, so validation mirrors production - predicting a job's NEXT run using only
    history accumulated up to that point."""
    df = df.sort_values("actual_start").reset_index(drop=True)
    n = len(df)
    train_end = int(n * 0.70)
    val_end = int(n * 0.85)

    feature_cols = [c for c in df.columns if c not in drop_cols + [target]]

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

    selection = select_features(df, TARGET)

    print("Near-zero-variance features:", selection["near_zero_variance"] or "none")
    print("\nTop correlations with target:\n", selection["corr_with_target"].head(12))
    print("\nTop RF feature importances:\n", selection["rf_importance"].head(12))
    print("\nLowest ANOVA p-values:\n", selection["anova_p_values"].head(12))
    print("\nRedundant feature pairs (|corr| > 0.9):", selection["redundant_pairs"] or "none")

    drop_cols = [
        "job_id", "run_id", "job_type", "priority", "actual_start", "actual_finish",
    ] + selection["near_zero_variance"]

    (train, val, test), scaler_params = time_based_split(df, TARGET, drop_cols)

    train[0].assign(**{TARGET: train[1]}).to_csv(f"{OUT_DIR}/train.csv", index=False)
    val[0].assign(**{TARGET: val[1]}).to_csv(f"{OUT_DIR}/val.csv", index=False)
    test[0].assign(**{TARGET: test[1]}).to_csv(f"{OUT_DIR}/test.csv", index=False)

    with open(f"{OUT_DIR}/scaler_params.json", "w") as f:
        json.dump(scaler_params, f, indent=2)

    print(f"\nSaved time-ordered train/val/test splits and scaler_params.json to {OUT_DIR}/")
    print(f"Train: {train[0].shape}, Val: {val[0].shape}, Test: {test[0].shape}")


if __name__ == "__main__":
    main()
