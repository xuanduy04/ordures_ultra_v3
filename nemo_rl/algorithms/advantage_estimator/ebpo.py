from __future__ import annotations

from typing import Any, Mapping

import torch

from nemo_rl.algorithms.advantage_estimator.base import BaseAdvantageEstimator

EPSILON = 1e-6


class EmpiricalBayesAdvantageEstimator(BaseAdvantageEstimator):
    name = "EBPO"
    """EBPO advantage estimator: the group mean baseline shrunk toward the mean reward of the training history.

    As in Algorithm 1 of the paper, two Welford accumulators span all of training: one over every reward, one over every
    prompt's mean reward. Once they absorb the current batch, the baseline of prompt i is (1 - S_i) * μ_i + S_i * μ_glob
    with S_i = (σ² / m_i) / (σ² / m_i + τ² + EPSILON): μ_i and m_i are the mean and count of prompt i's rewards, μ_glob
    and σ² the mean and population variance of every reward seen, τ² the population variance of every prompt mean seen.
    The centered rewards A are then standardized over the batch's responses: (A - mean(A)) / (std(A) + EPSILON), with
    the population std. The accumulators are saved in and restored from checkpoints.

    Args:
        per_environment (Optional, default False): If True (EBPO-topic), keep one pair of accumulators per environment
            (samples sharing an ``agent_ref["name"]``), so that each prompt is shrunk toward the history of its own
            environment, i.e. the topic-coherent prior of the paper's Proposition 3.8. The centered rewards are still
            standardized over the whole batch.
    """

    def __init__(self, estimator_config: dict, loss_config: dict):
        super().__init__(estimator_config, loss_config)
        self.welford_stats: dict[str, dict[str, list[float]]] = {}
        self.last_metrics: dict[str, float] = {}
        # Baseline usage
        self._ignore_non_default("minus_baseline", True, "EBPO without baseline is not defined.")
        self._ignore_non_default(
            "use_leave_one_out_baseline", False, "EBPO with leave-one-out baseline is not defined."
        )
        self._ignore_non_default(
            "batch_level_baseline", False, "EBPO already shrinks toward the mean reward of the training history."
        )

        # Normalization
        self._ignore_non_default("normalize_rewards", True, "EBPO without batch normalization is not defined.")

        # Per-environment
        self.per_environment = estimator_config.get("per_environment", False)

        # Name
        if self.per_environment:
            self.name += "-topic"

    def state_dict(self) -> dict[str, Any]:
        return {"ebpo_welford_stats": self.welford_stats}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.welford_stats = state.get("ebpo_welford_stats", self.welford_stats)

    def compute_advantage(self, prompt_ids, rewards, mask, agent_refs=None, **kwargs):
        """Compute EBPO advantages.

        Args:
            prompt_ids: Tensor of shape [batch_size, ...] identifying which prompt each sample belongs to.
            rewards: Tensor of shape [batch_size] containing reward for each sample.
            mask: Response token mask of shape [batch_size, seq_len], 1 for valid response tokens, 0 for padding. Used
                only for expanding advantages to token-level shape.
            agent_refs: List of batch_size NeMo-Gym agent references, required if `per_environment` is True.
            **kwargs: Additional arguments (unused).

        Returns:
            Advantages tensor of shape [batch_size, seq_len].
        """
        if self.per_environment:
            if agent_refs is None:
                raise ValueError("EBPO-topic requires `agent_refs`")
            env_names = [agent_ref["name"] for agent_ref in agent_refs]
        else:
            env_names = ["all"] * len(rewards)

        env_of_name = {}
        env_ids = torch.tensor(
            [env_of_name.setdefault(name, len(env_of_name)) for name in env_names], device=rewards.device
        )
        unique_prompts, group_ids = torch.unique(prompt_ids.to(rewards.device), dim=0, return_inverse=True)
        zeros_per_group = rewards.new_zeros(len(unique_prompts))
        m = zeros_per_group.index_add(0, group_ids, torch.ones_like(rewards))
        mu = zeros_per_group.index_add(0, group_ids, rewards) / m
        group_env = group_ids.new_zeros(len(unique_prompts)).scatter(0, group_ids, env_ids)

        prior = rewards.new_empty(len(env_of_name), 3)
        for name, env in env_of_name.items():
            stats = self.welford_stats.setdefault(name, {"rewards": [0, 0.0, 0.0], "group_means": [0, 0.0, 0.0]})
            for key, values in (("rewards", rewards[env_ids == env]), ("group_means", mu[group_env == env])):
                n_a, mean_a, m2_a = stats[key]
                n_b, mean_b = len(values), values.mean().item()
                n, delta = n_a + n_b, mean_b - mean_a
                m2_b = (values - mean_b).square().sum().item()
                stats[key] = [n, mean_a + delta * n_b / n, m2_a + m2_b + delta**2 * n_a * n_b / n]
            (n, mean, m2), (n_means, _, m2_means) = stats["rewards"], stats["group_means"]
            prior[env] = rewards.new_tensor([mean, m2 / n, m2_means / n_means])

        mu_glob, sigma2, tau2 = prior[group_env].T
        s = (sigma2 / m) / (sigma2 / m + tau2 + EPSILON)
        advantages = rewards - ((1 - s) * mu + s * mu_glob)[group_ids]
        advantages = (advantages - advantages.mean()) / (advantages.std(correction=0) + EPSILON)
        self.last_metrics = {"ebpo/shrinkage_mean": s.mean().item()}

        return advantages.unsqueeze(-1).expand(mask.shape)
