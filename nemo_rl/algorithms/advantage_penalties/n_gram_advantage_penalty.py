from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Mapping, NotRequired, Self, TypedDict

import torch

from nemo_rl.algorithms.advantage_penalties.base_advantage_penalty import (
    BaseAdvantagePenalty,
    BaseAdvantagePenaltyDefinition,
    BaseAdvantagePenaltySettings,
    _resolve_common_settings,
)
from nemo_rl.algorithms.advantage_penalties.semantic_loop import SemanticOnsetConfig

if TYPE_CHECKING:
    from torch import Tensor

    from nemo_rl.distributed.batched_data_dict import BatchedDataDict


# ========================= Config ========================= #
class NGramAdvantagePenaltyConfig(TypedDict):
    """Config of the N-gram repetition advantage penalty in the grpo config."""

    enabled: bool

    size: int  # the N-gram size
    threshold: int  # occurrence count at which an N-gram is counted as a repeated phrase

    # Scale factor for the penalty magnitude (sign is ignored, falls back to ``advantage_penalty.default_weight``).
    weight: NotRequired[float]
    # Per-penalty normalizer override (falls back to ``advantage_penalty.default_advantage_penalty_normalizer``).
    advantage_penalty_normalizer: NotRequired[str]
    # Per-penalty max override (sign is ignored, falls back to ``advantage_penalty.default_max_advantage_penalty``).
    max_advantage_penalty: NotRequired[float]
    # Semantic loop onset detection (its presence turns it on): start the penalty where the model begins re-saying
    # earlier steps in new words, before the first verbatim repeat. Megatron backend with sequence packing only.
    semantic_onset: NotRequired[SemanticOnsetConfig]


# ========================= Settings ========================= #
@dataclass(frozen=True, kw_only=True)
class NGramAdvantagePenaltySettings(BaseAdvantagePenaltySettings):
    size: int  # the N-gram size
    threshold: int  # occurrence count at which an N-gram is counted as a repeated phrase

    @classmethod
    def from_config(cls, name: str, block: Mapping[str, Any], cfg: Mapping[str, Any], loss_config: dict) -> Self:
        """Resolve settings for penalty ``name`` from its sub-block, falling back to ``cfg``'s default_* keys."""
        return cls(
            size=block["size"], threshold=block["threshold"], **_resolve_common_settings(name, block, cfg, loss_config)
        )


# ========================= Main class ========================= #
class NGramAdvantagePenalty(BaseAdvantagePenalty[BaseAdvantagePenaltyDefinition, NGramAdvantagePenaltySettings]):
    """Penalty driven by the per-token N-gram repetition masks attached during rollouts.

    The detector attaches loop_onset_mask to every assistant message that repeats: it marks the tokens from the first
    repeat of each N-gram that reaches the threshold (extended back to the semantic onset by
    nemo_rl/algorithms/advantage_penalties/semantic_loop.py when that detection is on). compute_signal() counts a
    rollout's repeating messages as its severity. apply() puts the full weighted penalty on every marked token, so the
    penalty starts where the loop starts, not where it was detected.
    """

    DEFINITIONS = (
        BaseAdvantagePenaltyDefinition(name="n_gram_repetition", config_key="n_gram_repetition"),
    )  # fmt: skip

    def compute_signal(self, batch: BatchedDataDict) -> dict[str, Tensor]:
        message_logs = batch["message_log"]
        signals = {penalty.name: torch.zeros(len(message_logs), dtype=torch.float64) for penalty in self.penalties}
        for i, message_log in enumerate(message_logs):
            for message in message_log:
                # loop_onset_mask is only attached to messages that repeat: every such message counts once
                if "loop_onset_mask" in message:
                    signals[self.penalties[0].name][i] += 1.0
        return signals

    def apply(self, advantages: Tensor, batch: BatchedDataDict, penalties: dict[str, Tensor]) -> None:
        message_logs = batch["message_log"]
        # Placement diagnostics, printed once per call (see _gradient_weight)
        num_flagged_rollouts = 0
        gradient_weight = 0.0
        for i, message_log in enumerate(message_logs):
            token_offset = 0
            rollout_is_flagged = False
            for j, message in enumerate(message_log):
                msg_len = len(message["token_ids"])
                if "loop_onset_mask" in message:
                    # Full penalty on every token from the loop onset on (first repeat, or earlier when the semantic
                    # onset detection extended the mask)
                    penalty_weights = message["loop_onset_mask"].to(device=advantages.device, dtype=advantages.dtype)
                    rollout_is_flagged = True
                    if "generation_logprobs" in message:
                        gradient_weight += _gradient_weight(penalty_weights, message["generation_logprobs"])
                    for penalty in self.penalties:
                        penalty_value = penalties[penalty.name][i].item()
                        if penalty_value < 0:
                            print(
                                f"Applying advantage penalty (max_penalty={penalty_value:.4f}) for {penalty.settings.size}-gram repetition in assistant message {i} turn {j}"
                                f"  (penalized tokens = {int(penalty_weights.sum())})",
                                flush=True,
                            )
                            advantages[i, token_offset : token_offset + msg_len].add_(penalty_weights * penalty_value)
                token_offset += msg_len
            num_flagged_rollouts += rollout_is_flagged
        if num_flagged_rollouts > 0:
            print(
                f"N-gram penalty placement: {num_flagged_rollouts} flagged rollouts; "
                f"gradient weight per flagged rollout: {gradient_weight / num_flagged_rollouts:.2f}",
                flush=True,
            )


def _gradient_weight(penalty_weights: Tensor, generation_logprobs: Tensor) -> float:
    """Sum of weight x (1 - p) over the tokens of a message: how much of a per-token penalty can reach the gradient.

    The policy gradient of a token is proportional to 1 - p, with p the probability of the sampled token. A penalty on
    tokens the policy emitted with p close to 1 (the inside of a loop) therefore changes almost nothing.

    Args:
        penalty_weights: Per-token share of the penalty, shape [num_tokens].
        generation_logprobs: Log probability of every sampled token, shape [num_tokens].

    Returns:
        The summed gradient weight of the message.
    """
    token_probs = generation_logprobs.to(device=penalty_weights.device, dtype=penalty_weights.dtype).exp()
    return float((penalty_weights * (1.0 - token_probs)).sum())
