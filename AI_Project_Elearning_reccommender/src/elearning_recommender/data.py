from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import pickle

import numpy as np
import pandas as pd


REQUIRED_USERS = {
    "user_id",
    "age_bracket",
    "gender",
    "proficiency",
    "device_preference",
    "session_frequency_week",
    "device_usage_freq_day",
}
REQUIRED_COURSES = {
    "course_id",
    "title",
    "category",
    "difficulty",
    "description",
    "tags",
}
REQUIRED_INTERACTIONS = {
    "user_id",
    "course_id",
    "action",
    "timestamp",
    "device_type",
    "duration_hours",
    "click_through_rate",
    "quiz_score",
    "completion_rate",
    "reward",
}


@dataclass(slots=True)
class LoadedDataset:
    data_dir: Path
    users: pd.DataFrame
    courses: pd.DataFrame
    interactions: pd.DataFrame


@dataclass(slots=True)
class PreprocessArtifacts:
    user_ids: list[str]
    course_ids: list[str]
    user_features: np.ndarray
    feature_names: list[str]
    user_histories: dict[str, list[int]]
    course_metadata: list[dict[str, object]]
    course_embeddings_path: str
    interaction_count: int
    user_count: int
    course_count: int


@dataclass(slots=True)
class TransitionArrays:
    user_idx: np.ndarray
    course_idx: np.ndarray
    next_course_idx: np.ndarray
    action_idx: np.ndarray
    rewards: np.ndarray
    done: np.ndarray

    def take(self, indices: np.ndarray) -> "TransitionArrays":
        return TransitionArrays(
            user_idx=self.user_idx[indices],
            course_idx=self.course_idx[indices],
            next_course_idx=self.next_course_idx[indices],
            action_idx=self.action_idx[indices],
            rewards=self.rewards[indices],
            done=self.done[indices],
        )

    def __len__(self) -> int:
        return int(self.action_idx.shape[0])


def _assert_columns(frame: pd.DataFrame, required: set[str], name: str) -> None:
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")


def load_nthu_dataset(data_dir: str | Path) -> LoadedDataset:
    data_path = Path(data_dir)
    users = pd.read_csv(data_path / "users.csv")
    courses = pd.read_csv(data_path / "courses.csv")
    interactions = pd.read_csv(data_path / "interactions.csv")

    _assert_columns(users, REQUIRED_USERS, "users.csv")
    _assert_columns(courses, REQUIRED_COURSES, "courses.csv")
    _assert_columns(interactions, REQUIRED_INTERACTIONS, "interactions.csv")

    interactions = interactions.copy()
    interactions["timestamp"] = pd.to_datetime(
        interactions["timestamp"], errors="coerce", utc=True
    )
    interactions = recompute_reward(interactions)
    return LoadedDataset(data_path, users, courses, interactions)


def recompute_reward(interactions: pd.DataFrame) -> pd.DataFrame:
    frame = interactions.copy()
    frame["duration_hours"] = pd.to_numeric(frame["duration_hours"], errors="coerce")
    frame["click_through_rate"] = pd.to_numeric(
        frame["click_through_rate"], errors="coerce"
    )
    frame["quiz_score"] = pd.to_numeric(frame["quiz_score"], errors="coerce")
    frame["completion_rate"] = pd.to_numeric(frame["completion_rate"], errors="coerce")

    for col in ["duration_hours", "click_through_rate", "quiz_score", "completion_rate"]:
        frame[col] = frame[col].fillna(frame[col].mean())

    engagement = frame["duration_hours"].clip(0, 20) / 20.0
    quiz = frame["quiz_score"].clip(0, 100) / 100.0
    completion = frame["completion_rate"].clip(0, 1)
    frame["reward"] = 0.4 * completion + 0.4 * quiz + 0.2 * engagement
    return frame


def build_course_texts(courses: pd.DataFrame) -> list[str]:
    fields = ["title", "category", "difficulty", "description", "tags"]
    frame = courses[fields].fillna("").astype(str)
    return (
        frame["title"]
        + " [SEP] "
        + frame["category"]
        + " [SEP] "
        + frame["difficulty"]
        + " [SEP] "
        + frame["description"]
        + " [SEP] "
        + frame["tags"]
    ).tolist()


def _minmax(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    numeric = numeric.fillna(numeric.mean())
    lo = float(numeric.min())
    hi = float(numeric.max())
    if np.isclose(hi, lo):
        return pd.Series(np.zeros(len(numeric)), index=series.index)
    return (numeric - lo) / (hi - lo)


def _ordinal_map(series: pd.Series, order: list[str]) -> pd.Series:
    mapping = {value.lower(): idx for idx, value in enumerate(order)}
    denominator = max(1, len(order) - 1)
    return (
        series.fillna("")
        .astype(str)
        .str.lower()
        .map(mapping)
        .fillna(0)
        .astype(float)
        / denominator
    )


def build_user_features(
    users: pd.DataFrame, interactions: pd.DataFrame
) -> tuple[list[str], np.ndarray, list[str]]:
    agg = (
        interactions.groupby("user_id", as_index=False)
        .agg(
            avg_duration_hours=("duration_hours", "mean"),
            avg_click_through_rate=("click_through_rate", "mean"),
            avg_quiz_score=("quiz_score", "mean"),
            avg_completion_rate=("completion_rate", "mean"),
        )
        .copy()
    )
    merged = users.merge(agg, on="user_id", how="left")

    feature_columns = {
        "age": _ordinal_map(
            merged["age_bracket"], ["18-24", "25-34", "35-44", "45-54", "55-64", "65+"]
        ),
        "gender": _ordinal_map(merged["gender"], ["unspecified", "female", "male"]),
        "proficiency": _ordinal_map(
            merged["proficiency"], ["Beginner", "Intermediate", "Advanced"]
        ),
        "device_preference": _ordinal_map(
            merged["device_preference"], ["desktop", "mobile", "tablet"]
        ),
        "session_frequency_week": _minmax(merged["session_frequency_week"]),
        "device_usage_freq_day": _minmax(merged["device_usage_freq_day"]),
        "avg_duration_norm": _minmax(merged["avg_duration_hours"].fillna(0)),
        "avg_click_through_rate": _minmax(merged["avg_click_through_rate"].fillna(0)),
        "avg_quiz_norm": _minmax(merged["avg_quiz_score"].fillna(0)),
        "avg_completion_rate": _minmax(merged["avg_completion_rate"].fillna(0)),
    }
    feature_names = list(feature_columns.keys())
    feature_frame = pd.DataFrame(feature_columns).fillna(0.0)
    return (
        merged["user_id"].astype(str).tolist(),
        feature_frame.to_numpy(dtype=np.float32),
        feature_names,
    )


def build_preprocess_artifacts(
    dataset: LoadedDataset, course_embeddings_path: Path
) -> PreprocessArtifacts:
    user_ids, user_features, feature_names = build_user_features(
        dataset.users, dataset.interactions
    )
    course_ids = dataset.courses["course_id"].astype(str).tolist()
    course_to_idx = {course_id: idx for idx, course_id in enumerate(course_ids)}

    histories: dict[str, list[int]] = {}
    compact = dataset.interactions[["user_id", "course_id", "timestamp"]].copy()
    compact = compact.sort_values(["user_id", "timestamp"])
    for user_id, group in compact.groupby("user_id"):
        seen = [
            course_to_idx[course_id]
            for course_id in group["course_id"].astype(str)
            if course_id in course_to_idx
        ]
        histories[str(user_id)] = seen

    metadata = (
        dataset.courses.fillna("")
        .astype(
            {
                "course_id": "string",
                "title": "string",
                "category": "string",
                "difficulty": "string",
                "description": "string",
                "tags": "string",
            }
        )
        .to_dict(orient="records")
    )
    return PreprocessArtifacts(
        user_ids=user_ids,
        course_ids=course_ids,
        user_features=user_features,
        feature_names=feature_names,
        user_histories=histories,
        course_metadata=metadata,
        course_embeddings_path=str(course_embeddings_path),
        interaction_count=int(len(dataset.interactions)),
        user_count=int(len(dataset.users)),
        course_count=int(len(dataset.courses)),
    )


def build_transition_arrays(
    interactions: pd.DataFrame,
    user_ids: list[str],
    course_ids: list[str],
    max_interactions: int | None = None,
    seed: int = 42,
) -> TransitionArrays:
    user_to_idx = {user_id: idx for idx, user_id in enumerate(user_ids)}
    course_to_idx = {course_id: idx for idx, course_id in enumerate(course_ids)}
    frame = interactions.copy()
    frame["user_idx"] = frame["user_id"].astype(str).map(user_to_idx)
    frame["course_idx"] = frame["course_id"].astype(str).map(course_to_idx)
    frame = frame.dropna(subset=["user_idx", "course_idx", "reward"])
    frame["user_idx"] = frame["user_idx"].astype(np.int64)
    frame["course_idx"] = frame["course_idx"].astype(np.int64)
    frame = frame.sort_values(["user_idx", "timestamp"]).reset_index(drop=True)

    frame["next_user_idx"] = frame["user_idx"].shift(-1)
    frame["next_course_idx"] = frame["course_idx"].shift(-1)
    same_user_next = frame["next_user_idx"].eq(frame["user_idx"])
    frame["done"] = ~same_user_next
    frame.loc[frame["done"], "next_course_idx"] = frame.loc[frame["done"], "course_idx"]
    frame["next_course_idx"] = frame["next_course_idx"].astype(np.int64)

    if max_interactions is not None and max_interactions > 0 and len(frame) > max_interactions:
        rng = np.random.default_rng(seed)
        chosen = np.sort(rng.choice(len(frame), size=max_interactions, replace=False))
        frame = frame.iloc[chosen].reset_index(drop=True)

    return TransitionArrays(
        user_idx=frame["user_idx"].to_numpy(dtype=np.int64),
        course_idx=frame["course_idx"].to_numpy(dtype=np.int64),
        next_course_idx=frame["next_course_idx"].to_numpy(dtype=np.int64),
        action_idx=frame["course_idx"].to_numpy(dtype=np.int64),
        rewards=frame["reward"].to_numpy(dtype=np.float32),
        done=frame["done"].to_numpy(dtype=np.float32),
    )


def split_transitions(
    transitions: TransitionArrays,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[TransitionArrays, TransitionArrays, TransitionArrays]:
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(transitions))
    train_end = int(len(indices) * train_ratio)
    val_end = train_end + int(len(indices) * val_ratio)
    return (
        transitions.take(indices[:train_end]),
        transitions.take(indices[train_end:val_end]),
        transitions.take(indices[val_end:]),
    )


def save_preprocess_artifacts(path: str | Path, artifacts: PreprocessArtifacts) -> None:
    with Path(path).open("wb") as handle:
        pickle.dump(artifacts, handle)


def load_preprocess_artifacts(path: str | Path) -> PreprocessArtifacts:
    with Path(path).open("rb") as handle:
        return pickle.load(handle)


def inspect_dataset(data_dir: str | Path) -> dict[str, object]:
    dataset = load_nthu_dataset(data_dir)
    interactions = dataset.interactions
    return {
        "users": len(dataset.users),
        "courses": len(dataset.courses),
        "interactions": len(interactions),
        "duration_mean": float(interactions["duration_hours"].mean()),
        "duration_std": float(interactions["duration_hours"].std()),
        "reward_mean": float(interactions["reward"].mean()),
        "reward_min": float(interactions["reward"].min()),
        "reward_max": float(interactions["reward"].max()),
        "actions": interactions["action"].value_counts().to_dict(),
        "device_types": interactions["device_type"].value_counts().to_dict(),
    }
