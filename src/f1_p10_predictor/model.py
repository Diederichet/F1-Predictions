from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, model_frame


def make_model(regularization_c: float = 1.0, balance_classes: bool = True) -> Pipeline:
    if regularization_c <= 0:
        raise ValueError("regularization_c must be greater than 0.")

    numeric = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=2)),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric, NUMERIC_FEATURES),
            ("categorical", categorical, CATEGORICAL_FEATURES),
        ]
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                LogisticRegression(
                    C=regularization_c,
                    class_weight="balanced" if balance_classes else None,
                    max_iter=5000,
                    n_jobs=None,
                ),
            ),
        ]
    )


def train(
    features: pd.DataFrame,
    regularization_c: float = 1.0,
    balance_classes: bool = True,
) -> Pipeline:
    x_train, y_train = model_frame(features)
    model = make_model(regularization_c=regularization_c, balance_classes=balance_classes)
    model.fit(x_train, y_train)
    return model


def temporal_backtest(
    features: pd.DataFrame,
    holdout_fraction: float = 0.2,
    regularization_c: float = 1.0,
    balance_classes: bool = True,
) -> dict[str, float]:
    if not 0 < holdout_fraction < 1:
        raise ValueError("holdout_fraction must be between 0 and 1.")

    complete = features[features["finish_position"].notna()].copy()
    races = (
        complete[["season", "round_number"]]
        .drop_duplicates()
        .sort_values(["season", "round_number"])
        .reset_index(drop=True)
    )
    split_at = max(1, int(len(races) * (1 - holdout_fraction)))
    split_at = min(split_at, max(1, len(races) - 3))
    holdout_races = races.iloc[split_at:]

    holdout_index = complete.set_index(["season", "round_number"]).index.isin(
        holdout_races.set_index(["season", "round_number"]).index
    )
    train_features = complete.loc[~holdout_index].copy()
    test_features = complete.loc[holdout_index].copy()
    if train_features.empty or test_features.empty:
        raise ValueError("Not enough completed races for a temporal backtest.")

    x_train, y_train = model_frame(train_features)
    x_test, y_test = model_frame(test_features)
    model = make_model(regularization_c=regularization_c, balance_classes=balance_classes)
    model.fit(x_train, y_train)
    probabilities = model.predict_proba(x_test)[:, 1]

    metrics = _classification_metrics(y_test, probabilities)
    metrics.update(_ranking_metrics(test_features, probabilities))
    metrics["train_rows"] = float(len(train_features))
    metrics["test_rows"] = float(len(test_features))
    metrics["test_races"] = float(len(holdout_races))
    return metrics


def _classification_metrics(y_true: pd.Series, probabilities: np.ndarray) -> dict[str, float]:
    metrics = {"brier_score": float(brier_score_loss(y_true, probabilities))}
    if y_true.nunique() > 1:
        metrics["roc_auc"] = float(roc_auc_score(y_true, probabilities))
        metrics["average_precision"] = float(average_precision_score(y_true, probabilities))
    return metrics


def _ranking_metrics(test_features: pd.DataFrame, probabilities: np.ndarray) -> dict[str, float]:
    ranked = test_features[["season", "round_number", "full_name", "target_p10"]].copy()
    ranked["probability"] = probabilities
    top_1_hits: list[float] = []
    top_3_hits: list[float] = []
    reciprocal_ranks: list[float] = []

    for _, race in ranked.groupby(["season", "round_number"], sort=True):
        race = race.sort_values("probability", ascending=False).reset_index(drop=True)
        target_positions = race.index[race["target_p10"].astype(bool)].tolist()
        if not target_positions:
            continue
        p10_rank = target_positions[0] + 1
        top_1_hits.append(float(p10_rank == 1))
        top_3_hits.append(float(p10_rank <= 3))
        reciprocal_ranks.append(1.0 / p10_rank)

    return {
        "top_1_hit_rate": float(np.mean(top_1_hits)) if top_1_hits else np.nan,
        "top_3_hit_rate": float(np.mean(top_3_hits)) if top_3_hits else np.nan,
        "mean_reciprocal_rank": float(np.mean(reciprocal_ranks)) if reciprocal_ranks else np.nan,
    }
