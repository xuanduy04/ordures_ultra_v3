from __future__ import annotations

from typing import Any, Mapping

import torch

from nemo_rl.algorithms.advantage_estimator.base import BaseAdvantageEstimator

EPSILON = 1e-6


class EmpiricalBayesAdvantageEstimator(BaseAdvantageEstimator):
    name = "EBPO"
    """EBPO advantage estimator: Algorithm 1 of the paper, whose notation and line numbers the comments use.

    The baseline V^EB_{q_m} shrinks the mean reward μ_group,m of prompt q_m toward μ_glob, the mean of every reward seen
    in training, and the advantages r_{m,i} - V^EB_{q_m} are standardized over the batch. Not in Algorithm 1:
        - Variances and standard deviations are population ones (divided by n, not n - 1).
        - S_{q_m} = (σ²/G) / (σ²/G + τ² + EPSILON), so that S_{q_m} = 0 instead of 0/0 while every reward seen is
          equal. The ϵ of line 25 is EPSILON too.
        - G is counted per prompt, so prompts may have different numbers of responses.
        - W_glob and W_means are saved in and restored from checkpoints.

    Args:
        normalize_rewards (Optional, default True): If False, normalization and return Â^raw.
        per_environment (Optional, default False): If True, keep one pair of W_glob and W_means per environment
            (samples sharing an ``agent_ref["name"]``), so that each prompt is shrunk toward the history of its own
            environment.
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
        self.normalize_rewards = estimator_config.get("normalize_rewards", True)

        # Per-environment
        self.per_environment = estimator_config.get("per_environment", False)

        # Name
        if not self.normalize_rewards:
            self.name += " (no normalization)"
        if self.per_environment:
            self.name += " (per-environment)"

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
                raise ValueError(f"{self.name} requires `agent_refs`")
            env_names = [agent_ref["name"] for agent_ref in agent_refs]
        else:
            env_names = ["all"] * len(rewards)

        env_of_name = {name: env for env, name in enumerate(dict.fromkeys(env_names))}
        env_ids = torch.tensor([env_of_name[name] for name in env_names], device=rewards.device)
        # The batch is flat: rewards[j] is r_{m,i} for some response i of prompt q_m, where m = group_ids[j].
        unique_prompts, group_ids = torch.unique(prompt_ids.to(rewards.device), dim=0, return_inverse=True)
        zeros_per_group = rewards.new_zeros(len(unique_prompts))
        G = zeros_per_group.index_add(0, group_ids, torch.ones_like(rewards))
        mu_group = zeros_per_group.index_add(0, group_ids, rewards) / G  # Line 7
        group_env = group_ids.new_zeros(len(unique_prompts)).scatter(0, group_ids, env_ids)

        # Lines 2, 8-9 and 11-13, once per environment. W_glob is stats["rewards"] and W_means is stats["group_means"],
        # each [count, mean, M2] with M2 the sum of squared deviations from the mean, so that variance = M2 / count.
        # The batch is merged in one step (Chan et al.), with the same result as Welford's update value by value.
        prior = rewards.new_empty(len(env_of_name), 3)
        for name, env in env_of_name.items():
            stats = self.welford_stats.setdefault(name, {"rewards": [0, 0.0, 0.0], "group_means": [0, 0.0, 0.0]})
            for key, values in (("rewards", rewards[env_ids == env]), ("group_means", mu_group[group_env == env])):
                n_hist, mean_hist, m2_hist = stats[key]
                n_batch, mean_batch = len(values), values.mean().item()
                n, delta = n_hist + n_batch, mean_batch - mean_hist
                m2_batch = (values - mean_batch).square().sum().item()
                stats[key] = [n, mean_hist + delta * n_batch / n, m2_hist + m2_batch + delta**2 * n_hist * n_batch / n]
            (n_glob, mean_glob, m2_glob), (n_means, _, m2_means) = stats["rewards"], stats["group_means"]
            prior[env] = rewards.new_tensor([mean_glob, m2_glob / n_glob, m2_means / n_means])  # μ_glob, σ², τ²

        mu_glob, sigma2, tau2 = prior[group_env].T
        S = (sigma2 / G) / (sigma2 / G + tau2 + EPSILON)  # Line 15
        V_EB = (1 - S) * mu_group + S * mu_glob  # Line 16
        advantages = rewards - V_EB[group_ids]  # Line 18
        if self.normalize_rewards:  # Lines 21-25
            advantages = (advantages - advantages.mean()) / (advantages.std(correction=0) + EPSILON)
        self.last_metrics = {"ebpo/shrinkage_mean": S.mean().item()}

        return advantages.unsqueeze(-1).expand(mask.shape)
