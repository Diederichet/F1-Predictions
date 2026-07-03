from __future__ import annotations

import numpy as np
import pandas as pd

RACE_KEYS = ["season", "round_number"]

NUMERIC_FEATURES = [
    "season",
    "round_number",
    "grid_position",
    "qual_position",
    "grid_minus_qual",
    "grid_percentile",
    "qual_percentile",
    "q1_seconds",
    "q2_seconds",
    "q3_seconds",
    "best_qual_seconds",
    "driver_race_count",
    "driver_recent_finish_mean_3",
    "driver_recent_finish_mean_5",
    "driver_recent_grid_mean_3",
    "driver_recent_grid_mean_5",
    "driver_recent_points_mean_3",
    "driver_recent_p10_rate_10",
    "driver_recent_top10_rate_5",
    "driver_recent_gap10_mean_5",
    "driver_circuit_count",
    "driver_circuit_finish_mean",
    "driver_circuit_grid_mean",
    "driver_circuit_p10_rate",
    "team_race_count",
    "team_recent_finish_mean_3",
    "team_recent_grid_mean_3",
    "team_recent_points_sum_3",
    "team_recent_p10_rate_10",
    "team_circuit_count",
    "team_circuit_finish_mean",
    "team_circuit_grid_mean",
    "team_circuit_p10_rate",
]

CATEGORICAL_FEATURES = ["driver_id", "team_name", "circuit_key", "event_name"]


def build_features(rows: pd.DataFrame) -> pd.DataFrame:
    frame = rows.copy()
    frame["race_date"] = pd.to_datetime(frame["race_date"], errors="coerce")
    frame = frame.sort_values(["season", "round_number", "finish_position"], na_position="last")
    frame = frame.reset_index(drop=True)

    numeric_inputs = [
        "finish_position",
        "grid_position",
        "qual_position",
        "points",
        "q1_seconds",
        "q2_seconds",
        "q3_seconds",
        "best_qual_seconds",
    ]
    for column in numeric_inputs:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    frame["target_p10"] = np.where(frame["finish_position"].notna(), frame["finish_position"].eq(10), np.nan)
    frame["top10_finish"] = np.where(frame["finish_position"].notna(), frame["finish_position"].le(10), np.nan)
    frame["finish_gap_to_10"] = np.where(
        frame["finish_position"].notna(), (frame["finish_position"] - 10).abs(), np.nan
    )
    frame["grid_minus_qual"] = frame["grid_position"] - frame["qual_position"]
    frame["grid_percentile"] = frame.groupby(RACE_KEYS)["grid_position"].rank(pct=True)
    frame["qual_percentile"] = frame.groupby(RACE_KEYS)["qual_position"].rank(pct=True)

    frame["driver_race_count"] = frame.groupby("driver_id", dropna=False).cumcount()
    frame["driver_recent_finish_mean_3"] = _rolling(frame, "driver_id", "finish_position", 3)
    frame["driver_recent_finish_mean_5"] = _rolling(frame, "driver_id", "finish_position", 5)
    frame["driver_recent_grid_mean_3"] = _rolling(frame, "driver_id", "grid_position", 3)
    frame["driver_recent_grid_mean_5"] = _rolling(frame, "driver_id", "grid_position", 5)
    frame["driver_recent_points_mean_3"] = _rolling(frame, "driver_id", "points", 3)
    frame["driver_recent_p10_rate_10"] = _rolling(frame, "driver_id", "target_p10", 10)
    frame["driver_recent_top10_rate_5"] = _rolling(frame, "driver_id", "top10_finish", 5)
    frame["driver_recent_gap10_mean_5"] = _rolling(frame, "driver_id", "finish_gap_to_10", 5)

    frame["driver_circuit_count"] = frame.groupby(["driver_id", "circuit_key"], dropna=False).cumcount()
    frame["driver_circuit_finish_mean"] = _expanding(frame, ["driver_id", "circuit_key"], "finish_position")
    frame["driver_circuit_grid_mean"] = _expanding(frame, ["driver_id", "circuit_key"], "grid_position")
    frame["driver_circuit_p10_rate"] = _expanding(frame, ["driver_id", "circuit_key"], "target_p10")

    team_features = _build_team_features(frame)
    frame = frame.merge(team_features, on=["season", "round_number", "team_name"], how="left")

    return frame


def model_frame(features: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    complete = features[features["finish_position"].notna()].copy()
    return complete[NUMERIC_FEATURES + CATEGORICAL_FEATURES], complete["target_p10"].astype(bool)


def prediction_frame(features: pd.DataFrame) -> pd.DataFrame:
    pending = features[features["finish_position"].isna()].copy()
    return pending[NUMERIC_FEATURES + CATEGORICAL_FEATURES]


def _rolling(frame: pd.DataFrame, group_cols: str | list[str], column: str, window: int) -> pd.Series:
    return frame.groupby(group_cols, dropna=False)[column].transform(
        lambda values: values.shift(1).rolling(window=window, min_periods=1).mean()
    )


def _expanding(frame: pd.DataFrame, group_cols: list[str], column: str) -> pd.Series:
    return frame.groupby(group_cols, dropna=False)[column].transform(
        lambda values: values.shift(1).expanding(min_periods=1).mean()
    )


def _build_team_features(frame: pd.DataFrame) -> pd.DataFrame:
    team_race = (
        frame.groupby(["season", "round_number", "race_date", "circuit_key", "team_name"], dropna=False)
        .agg(
            team_finish_mean=("finish_position", "mean"),
            team_grid_mean=("grid_position", "mean"),
            team_points_sum=("points", "sum"),
            team_p10=("target_p10", "max"),
        )
        .reset_index()
        .sort_values(["season", "round_number", "team_name"])
    )

    team_race["team_race_count"] = team_race.groupby("team_name", dropna=False).cumcount()
    team_race["team_recent_finish_mean_3"] = _rolling(team_race, "team_name", "team_finish_mean", 3)
    team_race["team_recent_grid_mean_3"] = _rolling(team_race, "team_name", "team_grid_mean", 3)
    team_race["team_recent_points_sum_3"] = _rolling(team_race, "team_name", "team_points_sum", 3)
    team_race["team_recent_p10_rate_10"] = _rolling(team_race, "team_name", "team_p10", 10)

    team_race["team_circuit_count"] = team_race.groupby(["team_name", "circuit_key"], dropna=False).cumcount()
    team_race["team_circuit_finish_mean"] = _expanding(team_race, ["team_name", "circuit_key"], "team_finish_mean")
    team_race["team_circuit_grid_mean"] = _expanding(team_race, ["team_name", "circuit_key"], "team_grid_mean")
    team_race["team_circuit_p10_rate"] = _expanding(team_race, ["team_name", "circuit_key"], "team_p10")

    return team_race[
        [
            "season",
            "round_number",
            "team_name",
            "team_race_count",
            "team_recent_finish_mean_3",
            "team_recent_grid_mean_3",
            "team_recent_points_sum_3",
            "team_recent_p10_rate_10",
            "team_circuit_count",
            "team_circuit_finish_mean",
            "team_circuit_grid_mean",
            "team_circuit_p10_rate",
        ]
    ]
