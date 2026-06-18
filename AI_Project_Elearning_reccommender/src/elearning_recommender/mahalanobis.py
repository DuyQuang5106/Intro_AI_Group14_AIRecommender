from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import pickle

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


@dataclass(slots=True)
class MahalanobisSimilarity:
    scaler: StandardScaler
    pca: PCA
    inverse_covariance: np.ndarray
    course_reduced: np.ndarray
    cluster_labels: np.ndarray
    regularization: float

    @classmethod
    def fit(
        cls,
        course_embeddings: np.ndarray,
        *,
        n_components: int = 64,
        regularization: float = 1e-3,
        num_clusters: int = 12,
        seed: int = 42,
    ) -> "MahalanobisSimilarity":
        embeddings = np.asarray(course_embeddings, dtype=np.float32)
        components = max(2, min(n_components, embeddings.shape[0] - 1, embeddings.shape[1]))
        scaler = StandardScaler()
        scaled = scaler.fit_transform(embeddings)
        pca = PCA(n_components=components, random_state=seed)
        reduced = pca.fit_transform(scaled).astype(np.float32)

        covariance = np.cov(reduced, rowvar=False)
        covariance = np.atleast_2d(covariance).astype(np.float64)
        covariance += np.eye(covariance.shape[0]) * regularization
        inverse_covariance = np.linalg.pinv(covariance).astype(np.float32)

        clusters = min(num_clusters, len(reduced))
        labels = KMeans(n_clusters=clusters, n_init=10, random_state=seed).fit_predict(reduced)
        return cls(
            scaler=scaler,
            pca=pca,
            inverse_covariance=inverse_covariance,
            course_reduced=reduced,
            cluster_labels=labels.astype(np.int64),
            regularization=regularization,
        )

    def project(self, embeddings: np.ndarray) -> np.ndarray:
        values = np.asarray(embeddings, dtype=np.float32)
        if values.ndim == 1:
            values = values.reshape(1, -1)
        return self.pca.transform(self.scaler.transform(values)).astype(np.float32)

    def distances_to_courses(self, context_embeddings: np.ndarray) -> np.ndarray:
        context = self.project(context_embeddings)
        diff = context[:, None, :] - self.course_reduced[None, :, :]
        weighted = np.matmul(diff, self.inverse_covariance)
        distances = np.sqrt(np.maximum(np.sum(weighted * diff, axis=-1), 0.0))
        return distances.astype(np.float32)

    def similarities_to_courses(self, context_embeddings: np.ndarray) -> np.ndarray:
        distances = self.distances_to_courses(context_embeddings)
        similarities = 1.0 / (1.0 + distances)
        return similarities.astype(np.float32)

    def normalized_bias(self, context_embeddings: np.ndarray) -> np.ndarray:
        similarities = self.similarities_to_courses(context_embeddings)
        center = similarities.mean(axis=1, keepdims=True)
        scale = similarities.std(axis=1, keepdims=True) + 1e-6
        return ((similarities - center) / scale).astype(np.float32)

    def save(self, path: str | Path) -> None:
        with Path(path).open("wb") as handle:
            pickle.dump(self, handle)

    @classmethod
    def load(cls, path: str | Path) -> "MahalanobisSimilarity":
        with Path(path).open("rb") as handle:
            return pickle.load(handle)
