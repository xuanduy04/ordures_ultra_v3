from __future__ import annotations

from typing import Any, Mapping, Sequence

import torch
from torch import Tensor

from nemo_rl.algorithms.advantage_estimator.ebpo import EmpiricalBayesAdvantageEstimator
from nemo_rl.algorithms.advantage_estimator.grpo import GRPOAdvantageEstimator
from nemo_rl.algorithms.advantage_estimator.jspo import JamesSteinAdvantageEstimator
from nemo_rl.algorithms.advantage_estimator.reinforce import ReinforcePlusPlusAdvantageEstimator

# Exact native reward bounds (min, max) verified from NeMo-Gym resources_servers:
# - math_with_judge: {0.0, 1.0}
# - code_gen: -0.1 (empty / extract / compile failure) or [0.0, 1.0] (unit-test pass rate)
# - llm_judge_with_ground_truth: preference in {2.0..6.0} + helpfulness in {1.0..5.0} -> {3.0..11.0}
ENV_REWARD_BOUNDS: dict[str, tuple[float, float]] = {
    "math_with_judge_simple_agent": (0.0, 1.0),
    "code_gen_simple_agent": (-0.1, 1.0),
    "llm_judge_with_ground_truth_simple_agent": (3.0, 11.0),
}


def scale_rewards_to_unit_interval(rewards: Tensor, agent_refs: Sequence[Any] | None) -> Tensor:
    """Deterministically map each sample's reward to [0, 1] using its environment's exact (min, max) bounds."""
    if agent_refs is None:
        raise ValueError("Scale-fix advantage estimators require `agent_refs` to look up per-environment bounds.")
    if len(agent_refs) != len(rewards):
        raise ValueError(f"`agent_refs` length ({len(agent_refs)}) must match `rewards` length ({len(rewards)}).")

    mins: list[float] = []
    spans: list[float] = []
    for ref in agent_refs:
        env_name = ref["name"] if isinstance(ref, Mapping) else str(ref)
        bounds = ENV_REWARD_BOUNDS.get(env_name)
        if bounds is None:
            raise KeyError(
                f"Unknown environment {env_name!r} in `agent_refs` for [0, 1] scale-fix. "
                f"Known environments: {sorted(ENV_REWARD_BOUNDS.keys())}."
            )
        r_min, r_max = bounds
        span = r_max - r_min
        if span <= 0.0:
            raise ValueError(f"Invalid reward bounds ({r_min}, {r_max}) for environment {env_name!r}.")
        mins.append(r_min)
        spans.append(span)

    r_min_t = rewards.new_tensor(mins)
    span_t = rewards.new_tensor(spans)
    return (rewards - r_min_t) / span_t


class ScaleFixMixin:
    """Mixin that maps native per-environment rewards linearly to [0, 1] before running the parent estimator."""

    def __init__(self, estimator_config: dict, loss_config: dict):
        super().__init__(estimator_config, loss_config)  # type: ignore[misc]
        self.name = f"{self.name} [0,1]-scale-fix"

    def compute_advantage(self, prompt_ids: Tensor, rewards: Tensor, mask: Tensor, agent_refs=None, **kwargs) -> Tensor:
        scaled_rewards = scale_rewards_to_unit_interval(rewards, agent_refs)
        return super().compute_advantage(  # type: ignore[misc]
            prompt_ids=prompt_ids,
            rewards=scaled_rewards,
            mask=mask,
            agent_refs=agent_refs,
            **kwargs,
        )


class ReinforcePlusPlusScaleFixAdvantageEstimator(ScaleFixMixin, ReinforcePlusPlusAdvantageEstimator):
    """REINFORCE++ / RLOO on per-environment [0, 1] min-max scaled rewards."""


class JamesSteinScaleFixAdvantageEstimator(ScaleFixMixin, JamesSteinAdvantageEstimator):
    """JSPO on per-environment [0, 1] min-max scaled rewards."""


class EmpiricalBayesScaleFixAdvantageEstimator(ScaleFixMixin, EmpiricalBayesAdvantageEstimator):
    """EBPO on per-environment [0, 1] min-max scaled rewards."""


class GRPOScaleFixAdvantageEstimator(ScaleFixMixin, GRPOAdvantageEstimator):
    """GRPO / DR.GRPO on per-environment [0, 1] min-max scaled rewards."""
