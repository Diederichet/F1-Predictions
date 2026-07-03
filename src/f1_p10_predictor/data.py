from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable

import fastf1
import numpy as np
import pandas as pd

LOGGER = logging.getLogger(__name__)


def enable_cache(cache_dir: Path) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    fastf1.Cache.enable_cache(str(cache_dir))


def load_or_fetch_results(
    start_season: int,
    end_season: int,
    cache_dir: Path,
    raw_path: Path,
    refresh: bool = False,
) -> pd.DataFrame:
    enable_cache(cache_dir)
    if raw_path.exists() and not refresh:
        return pd.read_csv(raw_path, parse_dates=["race_date"])

    frames: list[pd.DataFrame] = []
    for season in range(start_season, end_season + 1):
        for round_number in iter_rounds(season):
            try:
                frames.append(fetch_race_result(season, round_number))
                LOGGER.info("Fetched %s round %s", season, round_number)
            except Exception as exc:  # FastF1 raises several source-specific errors.
                LOGGER.warning("Skipping %s round %s: %s", season, round_number, exc)

    if not frames:
        raise RuntimeError("No race results were fetched. Check your network and season range.")

    results = pd.concat(frames, ignore_index=True).sort_values(["season", "round_number"])
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(raw_path, index=False)
    return results


def iter_rounds(season: int) -> Iterable[int]:
    schedule = fastf1.get_event_schedule(season, include_testing=False)
    schedule = schedule[schedule["RoundNumber"].fillna(0).astype(int) > 0]
    return schedule["RoundNumber"].astype(int).tolist()


def fetch_race_result(season: int, round_number: int) -> pd.DataFrame:
    race = _load_session(season, round_number, "R")
    race_results = _normalise_results(race.results)
    event = _event_metadata(race.event, season, round_number)

    race_frame = race_results.rename(
        columns={
            "position": "finish_position",
            "classified_position": "classified_position",
            "grid_position": "grid_position",
            "points": "points",
            "status": "status",
        }
    )
    race_frame = race_frame.drop(
        columns=["qual_position", "q1_seconds", "q2_seconds", "q3_seconds", "best_qual_seconds"],
        errors="ignore",
    )

    for key, value in event.items():
        race_frame[key] = value

    try:
        qualifying = _load_session(season, round_number, "Q")
        qualifying_results = _normalise_results(qualifying.results)
        qualifying_frame = qualifying_results[
            [
                "driver_number",
                "qual_position",
                "q1_seconds",
                "q2_seconds",
                "q3_seconds",
                "best_qual_seconds",
            ]
        ]
        race_frame = race_frame.merge(qualifying_frame, on="driver_number", how="left")
    except Exception as exc:
        LOGGER.info("No qualifying data for %s round %s: %s", season, round_number, exc)
        race_frame["qual_position"] = np.nan
        race_frame["q1_seconds"] = np.nan
        race_frame["q2_seconds"] = np.nan
        race_frame["q3_seconds"] = np.nan
        race_frame["best_qual_seconds"] = np.nan

    race_frame["qual_position"] = race_frame["qual_position"].fillna(race_frame["grid_position"])
    return _standard_columns(race_frame)


def build_prediction_rows(
    history: pd.DataFrame,
    season: int,
    round_number: int,
    cache_dir: Path,
    use_qualifying: bool = True,
) -> pd.DataFrame:
    enable_cache(cache_dir)
    event = get_event_metadata(season, round_number)

    if use_qualifying:
        try:
            qualifying = _load_session(season, round_number, "Q")
            rows = _normalise_results(qualifying.results).rename(
                columns={"qual_position": "qual_position"}
            )
            rows["grid_position"] = rows["qual_position"]
            rows["finish_position"] = np.nan
            rows["classified_position"] = np.nan
            rows["points"] = np.nan
            rows["status"] = "PENDING"
            for key, value in event.items():
                rows[key] = value
            return _standard_columns(rows)
        except Exception as exc:
            LOGGER.warning(
                "Could not load qualifying for %s round %s, falling back to latest entrants: %s",
                season,
                round_number,
                exc,
            )

    if history.empty:
        raise ValueError("Cannot infer entrants before qualifying without historical rows.")

    latest = (
        history.sort_values(["season", "round_number"])
        .groupby("driver_id", as_index=False, dropna=False)
        .tail(1)
        .copy()
    )
    latest["season"] = season
    latest["round_number"] = round_number
    latest["race_date"] = event["race_date"]
    latest["event_name"] = event["event_name"]
    latest["country"] = event["country"]
    latest["location"] = event["location"]
    latest["circuit_key"] = event["circuit_key"]
    latest["finish_position"] = np.nan
    latest["classified_position"] = np.nan
    latest["grid_position"] = np.nan
    latest["qual_position"] = np.nan
    latest["q1_seconds"] = np.nan
    latest["q2_seconds"] = np.nan
    latest["q3_seconds"] = np.nan
    latest["best_qual_seconds"] = np.nan
    latest["points"] = np.nan
    latest["status"] = "PENDING"
    return _standard_columns(latest)


def get_event_metadata(season: int, round_number: int) -> dict[str, object]:
    schedule = fastf1.get_event_schedule(season, include_testing=False)
    row = schedule[schedule["RoundNumber"].astype(int) == int(round_number)]
    if row.empty:
        raise ValueError(f"No event found for season={season}, round={round_number}")
    return _event_metadata(row.iloc[0], season, round_number)


def _load_session(season: int, round_number: int, session_code: str):
    session = fastf1.get_session(season, round_number, session_code)
    try:
        session.load(laps=False, telemetry=False, weather=False, messages=False)
    except TypeError:
        session.load(telemetry=False, weather=False, messages=False)
    if session.results is None or session.results.empty:
        raise RuntimeError(f"No {session_code} results for {season} round {round_number}")
    return session


def _normalise_results(results: pd.DataFrame) -> pd.DataFrame:
    frame = results.copy().reset_index(drop=True)
    normalised = pd.DataFrame(
        {
            "driver_number": frame.get("DriverNumber"),
            "driver_id": frame.get("DriverId"),
            "abbreviation": frame.get("Abbreviation"),
            "full_name": frame.get("FullName"),
            "team_name": frame.get("TeamName"),
            "position": _to_number(frame.get("Position")),
            "classified_position": _to_number(frame.get("ClassifiedPosition")),
            "grid_position": _to_number(frame.get("GridPosition")),
            "points": _to_number(frame.get("Points")),
            "status": frame.get("Status"),
            "qual_position": _to_number(frame.get("Position")),
            "q1_seconds": _duration_seconds(frame.get("Q1")),
            "q2_seconds": _duration_seconds(frame.get("Q2")),
            "q3_seconds": _duration_seconds(frame.get("Q3")),
        }
    )
    q_columns = ["q1_seconds", "q2_seconds", "q3_seconds"]
    normalised["best_qual_seconds"] = normalised[q_columns].min(axis=1, skipna=True)
    normalised["driver_id"] = normalised["driver_id"].fillna(normalised["abbreviation"])
    normalised["full_name"] = normalised["full_name"].fillna(normalised["abbreviation"])
    return normalised


def _event_metadata(event: pd.Series, season: int, round_number: int) -> dict[str, object]:
    event_name = _series_get(event, "EventName", f"Round {round_number}")
    location = _series_get(event, "Location", event_name)
    country = _series_get(event, "Country", "")
    race_date = _series_get(event, "EventDate", pd.NaT)
    if pd.isna(race_date):
        race_date = _series_get(event, "Session5Date", pd.NaT)

    return {
        "season": int(season),
        "round_number": int(round_number),
        "race_date": pd.to_datetime(race_date, errors="coerce"),
        "event_name": str(event_name),
        "country": str(country),
        "location": str(location),
        "circuit_key": str(location or event_name).lower().replace(" ", "_"),
    }


def _series_get(series: pd.Series, key: str, default: object) -> object:
    try:
        value = series.get(key, default)
    except AttributeError:
        return default
    return default if pd.isna(value) else value


def _duration_seconds(values: object) -> pd.Series:
    if values is None:
        return pd.Series(dtype="float64")
    durations = pd.to_timedelta(values, errors="coerce")
    return durations.dt.total_seconds()


def _to_number(values: object) -> pd.Series:
    if values is None:
        return pd.Series(dtype="float64")
    return pd.to_numeric(values, errors="coerce")


def _standard_columns(frame: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "season",
        "round_number",
        "race_date",
        "event_name",
        "country",
        "location",
        "circuit_key",
        "driver_number",
        "driver_id",
        "abbreviation",
        "full_name",
        "team_name",
        "finish_position",
        "classified_position",
        "grid_position",
        "qual_position",
        "q1_seconds",
        "q2_seconds",
        "q3_seconds",
        "best_qual_seconds",
        "points",
        "status",
    ]
    for column in columns:
        if column not in frame:
            frame[column] = np.nan
    output = frame[columns].copy()
    output["race_date"] = pd.to_datetime(output["race_date"], errors="coerce")
    return output
