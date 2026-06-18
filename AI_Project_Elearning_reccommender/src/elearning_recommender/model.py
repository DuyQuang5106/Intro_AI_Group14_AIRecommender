from __future__ import annotations

import torch
from torch import nn


class ActorCritic(nn.Module):
    def __init__(
        self,
        *,
        state_dim: int,
        num_courses: int,
        hidden_dim_1: int = 256,
        hidden_dim_2: int = 128,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(state_dim, hidden_dim_1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim_1, hidden_dim_2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim_2, num_courses),
        )
        self.critic = nn.Sequential(
            nn.Linear(state_dim, hidden_dim_1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim_1, hidden_dim_2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim_2, 1),
        )

    def forward(
        self, states: torch.Tensor, logit_bias: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self.actor(states)
        if logit_bias is not None:
            logits = logits + logit_bias
        values = self.critic(states).squeeze(-1)
        return logits, values
