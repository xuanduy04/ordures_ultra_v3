from __future__ import annotations

from typing import Any, Mapping

from nemo_rl.algorithms.advantage_estimator.base import BaseAdvantageEstimator

EMA_DECAY = 0.95


class RoleConditionedAdvantageEstimator(BaseAdvantageEstimator):
    name = "RAE"
    """RAE advantage estimator: rewards minus an exponential moving average of past rewards per game and role.

    As in the official code, every (game, role) pair keeps a baseline b that starts at 0, and the samples are fed one at
    a time in batch order: the advantage of a sample is r - b, with b read before the sample is added, after which b
    becomes EMA_DECAY * b + (1 - EMA_DECAY) * r. Rewards are not normalized. NeMo-Gym environments are single-player, so
    each environment (samples sharing an ``agent_ref["name"]``) is a game with a single role. The baselines are saved in
    and restored from checkpoints.
    """

    def __init__(self, estimator_config: dict, loss_config: dict):
        super().__init__(estimator_config, loss_config)
        self.baselines: dict[str, float] = {}
        # Baseline usage
        self._ignore_non_default("minus_baseline", True, "RAE without baseline is just 'REINFORCE (plain)'.")
        self._ignore_non_default("use_leave_one_out_baseline", False, "RAE with leave-one-out baseline is not defined.")
        self._ignore_non_default("batch_level_baseline", False, "RAE's baseline already spans all batches.")

        # Normalization
        self._ignore_non_default("normalize_rewards", False, "RAE does not normalize rewards.")

        # Per-environment
        self._ignore_non_default("per_environment", True, "RAE is innately per-environment.")

    def state_dict(self) -> dict[str, Any]:
        return {"rae_baselines": self.baselines}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.baselines = state.get("rae_baselines", self.baselines)

    def compute_advantage(self, prompt_ids, rewards, mask, agent_refs=None, **kwargs):
        """Compute RAE advantages.

        Args:
            prompt_ids: Unused.
            rewards: Tensor of shape [batch_size] containing reward for each sample.
            mask: Response token mask of shape [batch_size, seq_len], 1 for valid response tokens, 0 for padding. Used
                only for expanding advantages to token-level shape.
            agent_refs: List of batch_size NeMo-Gym agent references.
            **kwargs: Additional arguments (unused).

        Returns:
            Advantages tensor of shape [batch_size, seq_len].
        """
        if agent_refs is None:
            raise ValueError("RAE requires `agent_refs`")

        advantages = []
        for agent_ref, reward in zip(agent_refs, rewards.tolist()):
            baseline = self.baselines.get(agent_ref["name"], 0.0)
            advantages.append(reward - baseline)
            self.baselines[agent_ref["name"]] = EMA_DECAY * baseline + (1 - EMA_DECAY) * reward

        return rewards.new_tensor(advantages).unsqueeze(-1).expand(mask.shape)
