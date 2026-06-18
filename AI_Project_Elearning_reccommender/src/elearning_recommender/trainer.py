from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json
import random

import numpy as np

from .config import TrainingConfig
from .data import (
    TransitionArrays,
    build_preprocess_artifacts,
    build_transition_arrays,
    load_nthu_dataset,
    save_preprocess_artifacts,
    split_transitions,
)
from .mahalanobis import MahalanobisSimilarity
from .text_encoder import encode_courses


@dataclass(slots=True)
class TrainingResult:
    artifacts_dir: Path
    model_path: Path
    history_path: Path
    preprocess_path: Path
    embeddings_path: Path
    train_size: int
    val_size: int
    test_size: int


def _import_torch():
    try:
        import torch
        import torch.nn.functional as F
        from torch.utils.data import DataLoader, Dataset
    except ImportError as exc:
        raise RuntimeError(
            "Training requires PyTorch. Install it with: python -m pip install torch"
        ) from exc
    return torch, F, DataLoader, Dataset


def _select_device(torch, requested: str):
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def train(config: TrainingConfig, *, force_embeddings: bool = False) -> TrainingResult:
    torch, F, DataLoader, Dataset = _import_torch()
    from .model import ActorCritic

    set_seed(config.seed)
    device = _select_device(torch, config.device)

    artifacts_dir = Path(config.artifacts_dir)
    embeddings_path = artifacts_dir / "course_embeddings.npy"
    preprocess_path = artifacts_dir / "preprocess.pkl"
    mahalanobis_path = artifacts_dir / "mahalanobis.pkl"
    model_path = artifacts_dir / "model.pt"
    history_path = artifacts_dir / "training_history.json"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    dataset = load_nthu_dataset(config.data_dir)
    course_embeddings = encode_courses(
        dataset.courses,
        embeddings_path,
        mode=config.embedding_mode,
        model_name=config.bert_model,
        max_length=config.max_length,
        batch_size=config.bert_batch_size,
        device=str(device),
        force=force_embeddings,
    )

    preprocess = build_preprocess_artifacts(dataset, embeddings_path)
    save_preprocess_artifacts(preprocess_path, preprocess)

    mahalanobis = MahalanobisSimilarity.fit(
        course_embeddings,
        n_components=config.mahalanobis_components,
        regularization=config.mahalanobis_regularization,
        num_clusters=config.num_clusters,
        seed=config.seed,
    )
    mahalanobis.save(mahalanobis_path)

    transitions = build_transition_arrays(
        dataset.interactions,
        preprocess.user_ids,
        preprocess.course_ids,
        max_interactions=config.max_interactions,
        seed=config.seed,
    )
    train_transitions, val_transitions, test_transitions = split_transitions(
        transitions,
        train_ratio=config.train_ratio,
        val_ratio=config.val_ratio,
        seed=config.seed,
    )

    class InteractionDataset(Dataset):
        def __init__(self, arrays: TransitionArrays) -> None:
            self.arrays = arrays

        def __len__(self) -> int:
            return len(self.arrays)

        def __getitem__(self, idx: int):
            user_idx = self.arrays.user_idx[idx]
            course_idx = self.arrays.course_idx[idx]
            next_course_idx = self.arrays.next_course_idx[idx]
            user_vector = preprocess.user_features[user_idx]
            state = np.concatenate([user_vector, course_embeddings[course_idx]]).astype(
                np.float32
            )
            next_state = np.concatenate(
                [user_vector, course_embeddings[next_course_idx]]
            ).astype(np.float32)
            return (
                state,
                next_state,
                self.arrays.action_idx[idx],
                self.arrays.rewards[idx],
                self.arrays.done[idx],
            )

    train_loader = DataLoader(
        InteractionDataset(train_transitions),
        batch_size=config.batch_size,
        shuffle=True,
        drop_last=False,
    )
    val_loader = DataLoader(
        InteractionDataset(val_transitions),
        batch_size=config.batch_size,
        shuffle=False,
        drop_last=False,
    )

    model = ActorCritic(
        state_dim=config.state_dim,
        num_courses=len(preprocess.course_ids),
        hidden_dim_1=config.hidden_dim_1,
        hidden_dim_2=config.hidden_dim_2,
        dropout=config.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, config.epochs)
    )

    def make_bias(states):
        context = states[:, config.user_feature_dim :].detach().cpu().numpy()
        bias = mahalanobis.normalized_bias(context) * config.mahalanobis_bias
        return torch.as_tensor(bias, dtype=torch.float32, device=device)

    def move_batch(batch):
        states, next_states, actions, rewards, done = batch
        return (
            states.to(device=device, dtype=torch.float32),
            next_states.to(device=device, dtype=torch.float32),
            actions.to(device=device, dtype=torch.long),
            rewards.to(device=device, dtype=torch.float32),
            done.to(device=device, dtype=torch.float32),
        )

    history: list[dict[str, float]] = []
    best_val_loss = float("inf")
    patience_left = config.early_stopping_patience
    best_state = None

    for epoch in range(1, config.epochs + 1):
        model.train()
        train_loss_total = 0.0
        reward_total = 0.0
        batches = 0
        for batch in train_loader:
            states, next_states, actions, rewards, done = move_batch(batch)
            bias = make_bias(states)
            next_bias = make_bias(next_states)

            with torch.no_grad():
                old_logits, old_values = model(states, bias)
                _, next_values = model(next_states, next_bias)
                old_log_probs = F.log_softmax(old_logits, dim=-1).gather(
                    1, actions.unsqueeze(1)
                ).squeeze(1)
                returns = rewards + config.gamma * next_values * (1.0 - done)
                advantages = returns - old_values
                if advantages.numel() > 1:
                    advantages = (advantages - advantages.mean()) / (
                        advantages.std(unbiased=False) + 1e-8
                    )

            logits, values = model(states, bias)
            log_probs = F.log_softmax(logits, dim=-1).gather(
                1, actions.unsqueeze(1)
            ).squeeze(1)
            ratio = torch.exp(log_probs - old_log_probs)
            clipped = torch.clamp(
                ratio, 1.0 - config.clip_epsilon, 1.0 + config.clip_epsilon
            )
            actor_loss = -torch.min(ratio * advantages, clipped * advantages).mean()
            critic_loss = F.mse_loss(values, returns)
            entropy = torch.distributions.Categorical(logits=logits).entropy().mean()
            loss = actor_loss + config.value_coef * critic_loss - config.entropy_coef * entropy

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            train_loss_total += float(loss.detach().cpu())
            reward_total += float(rewards.mean().detach().cpu())
            batches += 1

        scheduler.step()
        val_loss = _validation_loss(
            model=model,
            loader=val_loader,
            device=device,
            make_bias=make_bias,
            move_batch=move_batch,
            gamma=config.gamma,
            value_coef=config.value_coef,
        )
        epoch_record = {
            "epoch": float(epoch),
            "train_loss": train_loss_total / max(1, batches),
            "validation_loss": val_loss,
            "mean_batch_reward": reward_total / max(1, batches),
            "learning_rate": scheduler.get_last_lr()[0],
        }
        history.append(epoch_record)
        print(
            "epoch={epoch:.0f} train_loss={train_loss:.4f} "
            "val_loss={validation_loss:.4f} reward={mean_batch_reward:.4f}".format(
                **epoch_record
            )
        )

        if val_loss < best_val_loss - 1e-5:
            best_val_loss = val_loss
            patience_left = config.early_stopping_patience
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
        else:
            patience_left -= 1
            if patience_left <= 0:
                print("early stopping: validation loss stabilized")
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    torch.save(
        {
            "model_state": model.state_dict(),
            "config": config.to_dict(),
            "num_courses": len(preprocess.course_ids),
        },
        model_path,
    )
    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    return TrainingResult(
        artifacts_dir=artifacts_dir,
        model_path=model_path,
        history_path=history_path,
        preprocess_path=preprocess_path,
        embeddings_path=embeddings_path,
        train_size=len(train_transitions),
        val_size=len(val_transitions),
        test_size=len(test_transitions),
    )


def _validation_loss(
    *,
    model,
    loader,
    device,
    make_bias,
    move_batch,
    gamma: float,
    value_coef: float,
) -> float:
    import torch
    import torch.nn.functional as F

    model.eval()
    total = 0.0
    batches = 0
    with torch.no_grad():
        for batch in loader:
            states, next_states, actions, rewards, done = move_batch(batch)
            bias = make_bias(states)
            next_bias = make_bias(next_states)
            logits, values = model(states, bias)
            _, next_values = model(next_states, next_bias)
            returns = rewards + gamma * next_values * (1.0 - done)
            policy_loss = F.cross_entropy(logits, actions)
            value_loss = F.mse_loss(values, returns)
            total += float((policy_loss + value_coef * value_loss).detach().cpu())
            batches += 1
    return total / max(1, batches)
