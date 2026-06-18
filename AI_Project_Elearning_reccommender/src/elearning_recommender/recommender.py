from __future__ import annotations

from dataclasses import dataclass
from dataclasses import asdict
from pathlib import Path
import csv
import json

import numpy as np

from .config import TrainingConfig
from .data import load_preprocess_artifacts
from .mahalanobis import MahalanobisSimilarity


@dataclass(slots=True)
class Recommendation:
    course_id: str
    title: str
    category: str
    difficulty: str
    probability: float
    mahalanobis_similarity: float
    seen_before: bool


class RecommendationEngine:
    def __init__(self, artifacts_dir: str | Path = "artifacts", device: str = "auto") -> None:
        import torch
        from .model import ActorCritic

        self.torch = torch
        self.artifacts_dir = Path(artifacts_dir)
        checkpoint = torch.load(
            self.artifacts_dir / "model.pt", map_location="cpu", weights_only=False
        )
        self.config = TrainingConfig.from_dict(checkpoint["config"])
        self.device = self._select_device(device)
        self.preprocess = load_preprocess_artifacts(self.artifacts_dir / "preprocess.pkl")
        self.course_embeddings = np.load(self.preprocess.course_embeddings_path).astype(
            np.float32
        )
        self.mahalanobis = MahalanobisSimilarity.load(
            self.artifacts_dir / "mahalanobis.pkl"
        )
        self.model = ActorCritic(
            state_dim=self.config.state_dim,
            num_courses=checkpoint["num_courses"],
            hidden_dim_1=self.config.hidden_dim_1,
            hidden_dim_2=self.config.hidden_dim_2,
            dropout=self.config.dropout,
        )
        self.model.load_state_dict(checkpoint["model_state"])
        self.model.to(self.device)
        self.model.eval()
        self.user_to_idx = {
            user_id: idx for idx, user_id in enumerate(self.preprocess.user_ids)
        }

    def _select_device(self, requested: str):
        if requested == "auto":
            return self.torch.device(
                "cuda" if self.torch.cuda.is_available() else "cpu"
            )
        return self.torch.device(requested)

    def recommend(
        self,
        user_id: str,
        *,
        top_k: int = 10,
        exclude_seen: bool = True,
    ) -> list[Recommendation]:
        user_vector = self._user_vector(user_id)
        profile_embedding = self._profile_embedding(user_id)
        state = np.concatenate([user_vector, profile_embedding]).astype(np.float32)
        bias = self.mahalanobis.normalized_bias(profile_embedding) * self.config.mahalanobis_bias
        similarities = self.mahalanobis.similarities_to_courses(profile_embedding).reshape(-1)

        with self.torch.no_grad():
            states = self.torch.as_tensor(state, dtype=self.torch.float32, device=self.device).unsqueeze(0)
            bias_tensor = self.torch.as_tensor(bias, dtype=self.torch.float32, device=self.device)
            logits, _ = self.model(states, bias_tensor)
            logits = logits.squeeze(0).detach().cpu().numpy()

        seen = set(self.preprocess.user_histories.get(user_id, []))
        if exclude_seen:
            for course_idx in seen:
                logits[course_idx] = -np.inf

        probabilities = _softmax(logits)
        top_indices = np.argsort(probabilities)[::-1][:top_k]
        recommendations: list[Recommendation] = []
        for idx in top_indices:
            meta = self.preprocess.course_metadata[int(idx)]
            recommendations.append(
                Recommendation(
                    course_id=str(meta["course_id"]),
                    title=str(meta["title"]),
                    category=str(meta["category"]),
                    difficulty=str(meta["difficulty"]),
                    probability=float(probabilities[int(idx)]),
                    mahalanobis_similarity=float(similarities[int(idx)]),
                    seen_before=int(idx) in seen,
                )
            )
        return recommendations

    def _user_vector(self, user_id: str) -> np.ndarray:
        if user_id in self.user_to_idx:
            return self.preprocess.user_features[self.user_to_idx[user_id]]
        return self.preprocess.user_features.mean(axis=0)

    def _profile_embedding(self, user_id: str) -> np.ndarray:
        history = self.preprocess.user_histories.get(user_id, [])
        if not history:
            return self.course_embeddings.mean(axis=0)
        compact_history = history[-50:]
        return self.course_embeddings[compact_history].mean(axis=0)


def _softmax(logits: np.ndarray) -> np.ndarray:
    finite = np.isfinite(logits)
    if not finite.any():
        return np.ones_like(logits, dtype=np.float32) / len(logits)
    adjusted = logits.copy()
    min_finite = adjusted[finite].min()
    adjusted[~finite] = min_finite - 100.0
    adjusted = adjusted - adjusted.max()
    exp = np.exp(adjusted)
    return (exp / exp.sum()).astype(np.float32)


def save_recommendations(
    recommendations: list[Recommendation], output_path: str | Path
) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [asdict(rec) for rec in recommendations]
    if path.suffix.lower() == ".json":
        path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()) if rows else [])
        writer.writeheader()
        writer.writerows(rows)
