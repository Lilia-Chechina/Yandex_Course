import pytest
import torch

from training_utils import zero_nan_rewards


def test_zero_nan_rewards_replaces_only_nan_values():
    rewards = torch.tensor([1.0, float("nan"), -2.0])

    sanitized, count = zero_nan_rewards(rewards)

    assert count == 1
    assert torch.equal(sanitized, torch.tensor([1.0, 0.0, -2.0]))


@pytest.mark.parametrize("value", [float("inf"), float("-inf")])
def test_zero_nan_rewards_rejects_infinities(value):
    with pytest.raises(FloatingPointError, match="бесконечную награду"):
        zero_nan_rewards(torch.tensor([value]))
