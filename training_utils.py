"""Small helpers for validating values returned by the training environment."""

from __future__ import annotations

import torch


def zero_nan_rewards(rewards: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Zero NaN rewards for the known environment issue; reject infinities."""
    infinite = torch.isinf(rewards)
    if infinite.any():
        count = int(infinite.sum().item())
        raise FloatingPointError(
            f"Среда вернула бесконечную награду в {count} параллельных средах."
        )

    nan_mask = torch.isnan(rewards)
    count = int(nan_mask.sum().item())
    if count:
        rewards = torch.where(nan_mask, torch.zeros_like(rewards), rewards)
    return rewards, count
