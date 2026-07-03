from __future__ import annotations

import argparse
import logging
from pathlib import Path

PROJECT_ROOT = Path.cwd()
DEFAULT_CACHE_DIR = PROJECT_ROOT / "data" / "cache" / "fastf1"
DEFAULT_RAW_PATH = PROJECT_ROOT / "data" / "raw" / "race_results.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs"


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s: %(message)s",
    )
    return args.func(args)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Predict F1 drivers most likely to finish P10.")
    parser.add_argument("--verbose", action="store_true", help="Show FastF1 fetch progress.")

    subparsers = parser.add_subparsers(required=True)

    predict = subparsers.add_parser("predict", help="Rank drivers by P10 probability for a target race.")
    predict.add_argument("--season", type=int, required=True)
    predict.add_argument("--round", type=int, required=True, dest="round_number")
    predict.add_argument("--start-season", type=int, default=2018)
    predict.add_argument("--top", type=int, default=10)
    predict.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    predict.add_argument("--raw-path", type=Path, default=DEFAULT_RAW_PATH)
    predict.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    predict.add_argument("--refresh", action="store_true", help="Refetch historical race results.")
    predict.add_argument("--regularization-c", type=float, default=1.0)
    predict.add_argument("--no-class-balance", action="store_false", dest="balance_classes")
    predict.add_argument(
        "--before-qualifying",
        action="store_true",
        help="Do not require target qualifying results; infer entrants from the latest completed race.",
    )
    predict.set_defaults(balance_classes=True)
    predict.set_defaults(func=run_predict)

    backtest = subparsers.add_parser("backtest", help="Evaluate a temporal holdout backtest.")
    backtest.add_argument("--start-season", type=int, default=2018)
    backtest.add_argument("--end-season", type=int, required=True)
    backtest.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    backtest.add_argument("--raw-path", type=Path, default=DEFAULT_RAW_PATH)
    backtest.add_argument("--refresh", action="store_true", help="Refetch historical race results.")
    backtest.add_argument("--holdout-fraction", type=float, default=0.2)
    backtest.add_argument("--regularization-c", type=float, default=1.0)
    backtest.add_argument("--no-class-balance", action="store_false", dest="balance_classes")
    backtest.set_defaults(balance_classes=True)
    backtest.set_defaults(func=run_backtest)

    gui = subparsers.add_parser("gui", help="Open the desktop GUI.")
    gui.set_defaults(func=run_gui)

    return parser


def run_predict(args: argparse.Namespace) -> int:
    import pandas as pd

    from .data import build_prediction_rows, load_or_fetch_results
    from .features import build_features, prediction_frame
    from .model import train

    results = load_or_fetch_results(
        start_season=args.start_season,
        end_season=args.season,
        cache_dir=args.cache_dir,
        raw_path=args.raw_path,
        refresh=args.refresh,
    )
    history = results[
        (results["season"] < args.season)
        | ((results["season"] == args.season) & (results["round_number"] < args.round_number))
    ].copy()
    if history.empty:
        raise ValueError("No completed historical races are available before the target race.")

    target_rows = build_prediction_rows(
        history=history,
        season=args.season,
        round_number=args.round_number,
        cache_dir=args.cache_dir,
        use_qualifying=not args.before_qualifying,
    )
    feature_rows = build_features(pd.concat([history, target_rows], ignore_index=True))
    model = train(
        feature_rows[feature_rows["finish_position"].notna()].copy(),
        regularization_c=args.regularization_c,
        balance_classes=args.balance_classes,
    )
    pending_features = feature_rows[feature_rows["finish_position"].isna()].copy()
    probabilities = model.predict_proba(prediction_frame(feature_rows))[:, 1]

    output = pending_features[
        [
            "season",
            "round_number",
            "event_name",
            "full_name",
            "abbreviation",
            "team_name",
            "grid_position",
            "qual_position",
        ]
    ].copy()
    output["p10_probability"] = probabilities
    output = output.sort_values("p10_probability", ascending=False).reset_index(drop=True)
    output["rank"] = output.index + 1

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_dir / f"p10_predictions_{args.season}_round_{args.round_number}.csv"
    output.to_csv(output_path, index=False)

    printable = output.head(args.top)[
        ["rank", "full_name", "abbreviation", "team_name", "qual_position", "p10_probability"]
    ].copy()
    printable["p10_probability"] = printable["p10_probability"].map(lambda value: f"{value:.1%}")

    print(f"\nTop P10 candidates for {args.season} round {args.round_number}")
    print(printable.to_string(index=False))
    print(f"\nSaved predictions to {output_path}")
    return 0


def run_backtest(args: argparse.Namespace) -> int:
    from .data import load_or_fetch_results
    from .features import build_features
    from .model import temporal_backtest

    results = load_or_fetch_results(
        start_season=args.start_season,
        end_season=args.end_season,
        cache_dir=args.cache_dir,
        raw_path=args.raw_path,
        refresh=args.refresh,
    )
    features = build_features(results)
    metrics = temporal_backtest(
        features,
        holdout_fraction=args.holdout_fraction,
        regularization_c=args.regularization_c,
        balance_classes=args.balance_classes,
    )
    print("\nTemporal holdout backtest")
    for key, value in metrics.items():
        if key.endswith("_rows") or key.endswith("_races"):
            print(f"{key}: {value:.0f}")
        else:
            print(f"{key}: {value:.3f}")
    return 0


def run_gui(args: argparse.Namespace) -> int:
    from .gui import launch_gui

    return launch_gui()
