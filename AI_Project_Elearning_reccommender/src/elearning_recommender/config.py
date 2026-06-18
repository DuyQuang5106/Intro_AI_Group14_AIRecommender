from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class TrainingConfig:
    data_dir: Path = Path("nthu_moocs_synthetic_full")
    artifacts_dir: Path = Path("artifacts")
    embedding_mode: str = "bert"
    bert_model: str = "bert-base-uncased"
    max_length: int = 128
    bert_batch_size: int = 32
    device: str = "auto"
    seed: int = 42

    state_dim: int = 778
    user_feature_dim: int = 10
    hidden_dim_1: int = 256
    hidden_dim_2: int = 128
    dropout: float = 0.1

    epochs: int = 100
    batch_size: int = 128
    learning_rate: float = 1e-4
    bert_learning_rate: float = 2e-5
    weight_decay: float = 0.01
    gamma: float = 0.99
    clip_epsilon: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    early_stopping_patience: int = 10
    max_interactions: int | None = None

    train_ratio: float = 0.70
    val_ratio: float = 0.15

    mahalanobis_components: int = 64
    mahalanobis_regularization: float = 1e-3
    mahalanobis_bias: float = 0.15
    num_clusters: int = 12

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["data_dir"] = str(self.data_dir)
        data["artifacts_dir"] = str(self.artifacts_dir)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TrainingConfig":
        fixed = dict(data)
        if "data_dir" in fixed:
            fixed["data_dir"] = Path(fixed["data_dir"])
        if "artifacts_dir" in fixed:
            fixed["artifacts_dir"] = Path(fixed["artifacts_dir"])
        return cls(**fixed)
