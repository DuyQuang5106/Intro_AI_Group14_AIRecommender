from __future__ import annotations

from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer

from .data import build_course_texts


def _device_name(requested: str):
    import torch

    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return requested


def _metadata_path(embedding_path: Path) -> Path:
    return embedding_path.with_suffix(".meta.json")


def _course_fingerprint(courses: pd.DataFrame) -> str:
    relevant = courses[["course_id", "title", "category", "difficulty", "description", "tags"]]
    payload = relevant.fillna("").astype(str).to_csv(index=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _cache_is_valid(path: Path, courses: pd.DataFrame, mode: str, model_name: str) -> bool:
    meta_path = _metadata_path(path)
    if not path.exists() or not meta_path.exists():
        return False
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return False
    return (
        meta.get("fingerprint") == _course_fingerprint(courses)
        and meta.get("mode") == mode
        and meta.get("model_name") == model_name
    )


def encode_courses(
    courses: pd.DataFrame,
    output_path: str | Path,
    *,
    mode: str = "bert",
    model_name: str = "bert-base-uncased",
    max_length: int = 128,
    batch_size: int = 32,
    device: str = "auto",
    force: bool = False,
) -> np.ndarray:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not force and _cache_is_valid(path, courses, mode, model_name):
        return np.load(path).astype(np.float32)

    texts = build_course_texts(courses)
    if mode == "bert":
        embeddings = _encode_with_bert(
            texts,
            model_name=model_name,
            max_length=max_length,
            batch_size=batch_size,
            device=device,
        )
    elif mode == "hash":
        embeddings = _encode_with_hashing(texts)
    else:
        raise ValueError("embedding mode must be 'bert' or 'hash'")

    if embeddings.shape[1] != 768:
        raise ValueError(f"Expected 768-dimensional embeddings, got {embeddings.shape}")

    np.save(path, embeddings.astype(np.float32))
    _metadata_path(path).write_text(
        json.dumps(
            {
                "mode": mode,
                "model_name": model_name,
                "max_length": max_length,
                "batch_size": batch_size,
                "shape": list(embeddings.shape),
                "fingerprint": _course_fingerprint(courses),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return embeddings.astype(np.float32)


def _encode_with_bert(
    texts: list[str],
    *,
    model_name: str,
    max_length: int,
    batch_size: int,
    device: str,
) -> np.ndarray:
    try:
        import torch
        from transformers import AutoModel, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "BERT mode requires torch and transformers. Install with: "
            "python -m pip install torch transformers"
        ) from exc

    selected_device = _device_name(device)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    configure_final_layers_for_finetuning(model, train_last_n=4)
    model.to(selected_device)
    model.eval()

    chunks: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            encoded = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            encoded = {key: value.to(selected_device) for key, value in encoded.items()}
            output = model(**encoded)
            cls = output.last_hidden_state[:, 0, :].detach().cpu().numpy()
            chunks.append(cls)
    return np.vstack(chunks).astype(np.float32)


def configure_final_layers_for_finetuning(model, train_last_n: int = 4) -> None:
    """Freeze early BERT layers and leave the final transformer blocks trainable."""
    for parameter in model.parameters():
        parameter.requires_grad = False

    encoder = getattr(model, "encoder", None)
    layers = getattr(encoder, "layer", None)
    if layers is None:
        return
    for layer in layers[-train_last_n:]:
        for parameter in layer.parameters():
            parameter.requires_grad = True


def _encode_with_hashing(texts: list[str]) -> np.ndarray:
    vectorizer = HashingVectorizer(
        n_features=768,
        alternate_sign=False,
        norm="l2",
        lowercase=True,
        token_pattern=r"(?u)\b\w+\b",
    )
    matrix = vectorizer.transform(texts)
    return matrix.toarray().astype(np.float32)
