import asyncio
import faulthandler
import gc
import json
import os
import time
import traceback
import warnings
from typing import Any, Optional, cast

import numpy as np
import ray
import torch
from torchdata.stateful_dataloader import StatefulDataLoader

from nemo_rl.algorithms import opd_outsource as opd_module
from nemo_rl.algorithms.advantage_estimator import create_advantage_estimator
from nemo_rl.algorithms.advantage_penalties import apply_advantage_penalties, create_advantage_penalties
from nemo_rl.algorithms.advantage_penalties.semantic_loop import (
    build_boundary_tables,
    detect_semantic_onsets,
    get_segment_probe,
    get_semantic_onset_config,
    segment_stops,
)
from nemo_rl.algorithms.grpo import (
    GRPOSaveState,
    MasterConfig,
    TokenizerType,
    _distribution_stats,
    _distribution_stats_str,
    _log_rss,
    _malloc_trim,
    _should_log_hashed_nemo_gym_responses,
    _should_log_nemo_gym_responses,
    _should_use_nemo_gym,
    compute_and_apply_seq_logprob_error_masking,
    extract_initial_prompt_messages,
    refit_policy_generation,
)
from nemo_rl.algorithms.interfaces import LossFunction
from nemo_rl.algorithms.loss_functions import ClippedPGLossDataDict
from nemo_rl.algorithms.reward_functions import apply_reward_shaping
from nemo_rl.algorithms.utils import log_generation_metrics_to_wandb, print_performance_metrics
from nemo_rl.data.interfaces import DatumSpec
from nemo_rl.data.llm_message_utils import batched_message_log_to_flat_message
from nemo_rl.distributed.batched_data_dict import BatchedDataDict
from nemo_rl.environments.interfaces import EnvironmentInterface
from nemo_rl.experience.rollouts import _calculate_single_metric, merge_histograms, run_async_nemo_gym_rollout
from nemo_rl.models.generation.interfaces import GenerationInterface
from nemo_rl.models.generation.vllm import VllmConfig
from nemo_rl.models.policy.interfaces import ColocatablePolicyInterface
from nemo_rl.utils.checkpoint import CheckpointManager
from nemo_rl.utils.hash import get_user_turns, hash_list_dicts
from nemo_rl.utils.logger import Logger
from nemo_rl.utils.nsys import maybe_gpu_profile_step
from nemo_rl.utils.timer import TimeoutChecker, Timer


# Retries of a failed SYNC GRPO generation batch, as in AsyncTrajectoryCollector._run_prompt_group_worker
SYNC_ROLLOUT_MAX_RETRIES = 3
SYNC_ROLLOUT_RETRY_DELAY_BASE_S = 1.0
# SYNC GRPO dumps the driver's stacks when one training step takes this long, and again every time it elapses
SYNC_STEP_STACK_DUMP_TIMEOUT_S = 3600


def _aggregate_rollout_metrics(per_group_rollout_metrics: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate the rollout metrics of several prompt groups into one dict.

    Args:
        per_group_rollout_metrics: One rollout-metrics dict per prompt group.

    Returns:
        The merged rollout metrics: histograms are merged, min/max metrics reduced with min/max, totals summed and the
        other numeric metrics averaged over the groups.
    """
    # Aggregate rollout metrics across groups with proper aggregation per metric type
    rollout_metrics = {}
    for group_rollout_metrics in per_group_rollout_metrics:
        for k, v in group_rollout_metrics.items():
            rollout_metrics.setdefault(k, []).append(v)
    # Aggregate metrics properly based on their semantics
    aggregated_rollout_metrics = {}
    for k, v in rollout_metrics.items():
        if k.endswith("/histogram") and isinstance(v[0], dict):
            # Per-group TensorBoardHistograms: merge into one so the loggers can render it.
            aggregated_rollout_metrics[k] = merge_histograms(v)
        elif not isinstance(v[0], (int, float)):
            aggregated_rollout_metrics[k] = v
        elif k.endswith("/min") or (k.startswith("min_") and not k.endswith("_rate")):
            # For min metrics, take the actual minimum
            # Handles both "key/min" format and "min_key" format (but not "min_*_rate" which are averages)
            aggregated_rollout_metrics[k] = min(v)
        elif k.endswith("/max") or (k.startswith("max_") and not k.endswith("_rate")):
            # For max metrics, take the actual maximum
            # Handles both "key/max" format and "max_key" format (but not "max_*_rate" which are averages)
            aggregated_rollout_metrics[k] = max(v)
        elif k == "total_turns":
            # For total counts, sum them
            aggregated_rollout_metrics[k] = sum(v)
        elif k == "trajectory_duration_s":
            # Per-trajectory duration: report mean, max, p95 for diagnostics
            sorted_v = sorted(v)
            p95_idx = min(int(len(sorted_v) * 0.95), len(sorted_v) - 1)
            aggregated_rollout_metrics[k] = sum(v) / len(v)
            aggregated_rollout_metrics["trajectory_duration_s/max"] = max(v)
            aggregated_rollout_metrics["trajectory_duration_s/p95"] = sorted_v[p95_idx] if sorted_v else 0
        else:
            # For all other metrics (expected to just be mean/rate), take the average
            aggregated_rollout_metrics[k] = sum(v) / len(v)
    return aggregated_rollout_metrics


def _get_prompt_ids_for_adv(repeated_batch: BatchedDataDict[DatumSpec], tokenizer: TokenizerType) -> torch.Tensor:
    """Tokenize the original prompt of every sample, so the advantage estimators can group the samples by prompt.

    Args:
        repeated_batch: Rollout batch with "message_log" and "length" (the original prompt length).
        tokenizer: Tokenizer providing the padding token.

    Returns:
        Right-padded prompt token ids of shape [batch_size, max_prompt_length].
    """
    # Extract original prompt messages using the length field
    # This correctly handles multi-turn prompts that contain assistant messages
    initial_prompt_message_logs = extract_initial_prompt_messages(
        repeated_batch["message_log"], repeated_batch["length"]
    )

    prompt_batched_flat, prompt_input_lengths = batched_message_log_to_flat_message(
        initial_prompt_message_logs, pad_value_dict={"token_ids": tokenizer.pad_token_id}
    )
    prompt_ids_for_adv = prompt_batched_flat["token_ids"]
    del initial_prompt_message_logs, prompt_batched_flat
    return prompt_ids_for_adv


def _shape_rewards(
    repeated_batch: BatchedDataDict[DatumSpec], master_config: MasterConfig
) -> BatchedDataDict[DatumSpec]:
    """Apply the configured reward shaping to "total_reward", printing the reward stats before and after.

    Args:
        repeated_batch: Rollout batch with "total_reward". Shaping may edit that tensor in place.
        master_config: Master configuration.

    Returns:
        The batch with shaped rewards.
    """
    rewards = repeated_batch["total_reward"]
    print(f"  📊 Rewards stats (from the environment): {_distribution_stats_str(rewards)}", flush=True)

    if master_config["grpo"]["reward_shaping"]["enabled"]:
        repeated_batch = apply_reward_shaping(
            repeated_batch, master_config["grpo"]["reward_shaping"], dry_run=False, verbose=False
        )
        rewards = repeated_batch["total_reward"]
        print(f"  📊 Rewards stats (after reward_shaping): {_distribution_stats_str(rewards)}", flush=True)
    return repeated_batch


def _prepare_train_data(
    repeated_batch: BatchedDataDict[DatumSpec], tokenizer: TokenizerType, master_config: MasterConfig, timer: Timer
) -> tuple[BatchedDataDict[ClippedPGLossDataDict], torch.Tensor, torch.Tensor, list, int]:
    """Mask the filtered samples, add the token loss masks and flatten the rollout batch into training data.

    Args:
        repeated_batch: Rollout batch. Its "loss_multiplier" and message logs are updated in place.
        tokenizer: Tokenizer providing the padding token.
        master_config: Master configuration.
        timer: Timer for the data-processing phases.

    Returns:
        The training data (logprobs and advantages are added later), the per-sample input lengths, the flat token loss
        mask (bool), the flat message content, and the number of samples masked because the environment flagged them.
    """
    num_mask_sample_filtered = 0
    with timer.time("data_processing"):
        # Apply overlong filtering - mask out truncated sequences from loss computation
        with timer.time("overlong_filter"):
            use_overlong_filtering = master_config["grpo"]["overlong_filtering"]
            if use_overlong_filtering:
                loss_multiplier = repeated_batch["loss_multiplier"].clone()
                truncated = repeated_batch["truncated"]

                if isinstance(truncated, list):
                    truncated = torch.tensor(truncated, dtype=torch.bool)

                loss_multiplier[truncated] = 0
                repeated_batch["loss_multiplier"] = loss_multiplier

        # Mask samples flagged by the environment (keep for advantage, mask for gradient)
        with timer.time("mask_sample_filter"):
            if "mask_sample" in repeated_batch:
                loss_multiplier = repeated_batch["loss_multiplier"].clone()
                mask_sample = repeated_batch["mask_sample"]

                if isinstance(mask_sample, list):
                    mask_sample = torch.tensor(mask_sample, dtype=torch.bool)
                mask_sample_bool = mask_sample.bool()

                num_masked = int(mask_sample_bool.sum().item())
                if num_masked > 0:
                    print(
                        f"  📊 mask_sample filtering: masking {num_masked}/{len(mask_sample_bool)} env-flagged samples",
                        flush=True,
                    )
                loss_multiplier[mask_sample_bool] = 0
                repeated_batch["loss_multiplier"] = loss_multiplier
                num_mask_sample_filtered = num_masked

        with timer.time("add_loss_mask"):
            # Add loss mask to each message
            # Only unmask assistant messages that were actually generated (have generation_logprobs),
            # not assistant messages that were part of the prompt history
            for i, message_log in enumerate(repeated_batch["message_log"]):
                for j, message in enumerate(message_log):
                    token_ids = message["token_ids"]
                    is_assistant = message["role"] == "assistant" and "generation_logprobs" in message

                    if is_assistant:
                        message["token_loss_mask"] = torch.ones_like(token_ids)
                    else:
                        message["token_loss_mask"] = torch.zeros_like(token_ids)

                    if "generation_logprobs" not in message:
                        message["generation_logprobs"] = torch.zeros_like(token_ids, dtype=torch.float32)

        # Convert to flat format for training
        flat_messages, input_lengths = batched_message_log_to_flat_message(
            repeated_batch["message_log"],
            pad_value_dict={"token_ids": tokenizer.pad_token_id},
            make_sequence_length_divisible_by=master_config["policy"]["make_sequence_length_divisible_by"],
        )

        if input_lengths.numel() > 0 and (input_lengths <= 0).any():
            n_zero = int((input_lengths <= 0).sum().item())
            print(
                f"⚠ Clamping {n_zero} sample(s) with zero sequence length to 1 "
                f"(empty-message-log rollouts are already loss-masked; "
                f"this keeps sequence packing alive).",
                flush=True,
            )
            input_lengths = input_lengths.clamp(min=1)

        # Create training data
        # Note: advantages will be computed and added after logprobs are available
        train_data = BatchedDataDict[ClippedPGLossDataDict](
            {
                "input_ids": flat_messages["token_ids"],
                "input_lengths": input_lengths,
                "generation_logprobs": flat_messages["generation_logprobs"],
                "token_mask": flat_messages["token_loss_mask"],
                "sample_mask": repeated_batch["loss_multiplier"],
            }
        )
        train_data.to("cpu")
        # flat_messages's "token_loss_mask" and "content" is used for logging, otherwise delete it
        flat_token_mask = flat_messages["token_loss_mask"].bool()
        flat_messages_content = flat_messages.get("content", [])
        del flat_messages
        # input_lengths is used below, so we delete it later
    return train_data, input_lengths, flat_token_mask, flat_messages_content, num_mask_sample_filtered


def _compute_logprobs(
    policy: ColocatablePolicyInterface,
    train_data: BatchedDataDict[ClippedPGLossDataDict],
    rewards: torch.Tensor,
    master_config: MasterConfig,
    timer: Timer,
    segment_probe: Optional[dict[str, Any]] = None,
    segment_stop: Optional[torch.Tensor] = None,
) -> tuple[dict[str, float | int], Optional[BatchedDataDict[Any]]]:
    """Compute the previous and reference policy logprobs, then the sequence-level logprob error masking.

    Sets train_data["prev_logprobs"] and train_data["reference_policy_logprobs"] (zeros when their pass is skipped) and
    may update train_data["sample_mask"].

    Args:
        policy: Training policy.
        train_data: Training data from _prepare_train_data.
        rewards: Per-sample rewards, used by the masking statistics.
        master_config: Master configuration.
        timer: Timer for the logprob phases.
        segment_probe: Settings of the semantic loop onset detection for the policy workers, or None when it is off.
            When given, the policy's forward pass runs even if the previous logprobs are skipped.
        segment_stop: Per-sample index where segmentation stops (from segment_stops), required with segment_probe.

    Returns:
        Sequence-level logprob error metrics, keyed as they are logged, and the output of the policy's logprob pass when
        segment_probe is given (None otherwise).
    """
    to_compute_kl = master_config["loss_fn"]["reference_policy_kl_penalty"] > 0

    # Skip prev_logprobs computation when force_on_policy_ratio=True
    # unless seq_logprob_error_threshold is set (which requires prev_logprobs)
    seq_logprob_error_threshold = master_config["grpo"].get("seq_logprob_error_threshold", None)
    force_on_policy_ratio = master_config["loss_fn"].get("force_on_policy_ratio", False)
    skip_prev_logprobs = force_on_policy_ratio and seq_logprob_error_threshold is None

    # todo @jiaqi: is there a better way to skip prev_logprobs computation while still computing the seq-level error metrics?
    if force_on_policy_ratio and seq_logprob_error_threshold is not None:
        warnings.warn(
            "force_on_policy_ratio=True but seq_logprob_error_threshold is set. "
            "Computing prev_logprobs anyway for seq-level error masking."
        )

    if skip_prev_logprobs:
        print("▶ Skipping prev_logprobs (force_on_policy_ratio=True)...", flush=True)
        fprop_logprobs = torch.zeros_like(train_data["generation_logprobs"])
    # The reference logprobs pass needs the prepared policy too, so only skip the preparation when both passes are
    # skipped (NeMo-RL v0.7.0): a colocated policy is offloaded until then
    # The semantic loop onset detection reads the hidden states of the policy's forward pass, so with a segment_probe
    # that pass runs (and the policy is prepared for it) even though prev_logprobs stay skipped
    if not skip_prev_logprobs or to_compute_kl or segment_probe is not None:
        print("▶ Preparing for logprob inference...")
        with timer.time("logprob_inference_prep"):
            gc.collect()
            torch.cuda.empty_cache()
            policy.prepare_for_lp_inference()

    print("▶ Computing logprobs...", flush=True)
    policy_logprob_output = None
    with timer.time("policy_and_reference_logprobs"):
        if segment_probe is not None:
            train_data["segment_stop"] = segment_stop
            policy_logprob_output = policy.get_logprobs(
                train_data,  # pyrefly: ignore[bad-argument-type]  Same data type as the plain call below
                timer=timer,
                segment_probe=segment_probe,
            )
            # Only the pass above needs the stop indices: keep them out of the reference pass and training
            del train_data["segment_stop"]
            if not skip_prev_logprobs:
                fprop_logprobs = policy_logprob_output["logprobs"]
        elif not skip_prev_logprobs:
            fprop_logprobs = policy.get_logprobs(train_data, timer=timer)["logprobs"]

        if to_compute_kl:
            reference_logprobs = policy.get_reference_policy_logprobs(train_data, timer=timer)["reference_logprobs"]
        else:
            reference_logprobs = torch.zeros_like(train_data["generation_logprobs"])
    train_data["prev_logprobs"] = fprop_logprobs
    train_data["reference_policy_logprobs"] = reference_logprobs

    # Seq-level logprob error metrics/masking require real prev_logprobs
    if skip_prev_logprobs:
        # Cannot compute seq-level metrics with placeholder prev_logprobs
        max_seq_mult_prob_error = 0.0
        mean_seq_mult_prob_error = 0.0
        min_seq_mult_prob_error = 0.0
        max_seq_mult_prob_error_after_mask = 0.0
        mean_seq_mult_prob_error_after_mask = 0.0
        min_seq_mult_prob_error_after_mask = 0.0
        num_masked_seqs = 0
        masked_correct_pct = 0.0
    else:
        seq_error_result = compute_and_apply_seq_logprob_error_masking(
            train_data=train_data, rewards=rewards, seq_logprob_error_threshold=seq_logprob_error_threshold
        )
        max_seq_mult_prob_error = seq_error_result["max_seq_mult_prob_error"]
        mean_seq_mult_prob_error = seq_error_result["mean_seq_mult_prob_error"]
        min_seq_mult_prob_error = seq_error_result["min_seq_mult_prob_error"]
        max_seq_mult_prob_error_after_mask = seq_error_result["max_seq_mult_prob_error_after_mask"]
        mean_seq_mult_prob_error_after_mask = seq_error_result["mean_seq_mult_prob_error_after_mask"]
        min_seq_mult_prob_error_after_mask = seq_error_result["min_seq_mult_prob_error_after_mask"]
        num_masked_seqs = seq_error_result["num_masked_seqs"]
        masked_correct_pct = seq_error_result["masked_correct_pct"]

        # Update sample_mask if masking was applied
        if seq_error_result["updated_sample_mask"] is not None:
            train_data["sample_mask"] = seq_error_result["updated_sample_mask"]

    return {
        "max_seq_mult_prob_error": max_seq_mult_prob_error,
        "mean_seq_mult_prob_error": mean_seq_mult_prob_error,
        "min_seq_mult_prob_error": min_seq_mult_prob_error,
        "max_seq_mult_prob_error_after_mask": max_seq_mult_prob_error_after_mask,
        "mean_seq_mult_prob_error_after_mask": mean_seq_mult_prob_error_after_mask,
        "min_seq_mult_prob_error_after_mask": min_seq_mult_prob_error_after_mask,
        "num_masked_seqs_by_logprob_error": num_masked_seqs,
        "masked_correct_pct": masked_correct_pct,
    }, policy_logprob_output


def _compute_advantages(
    train_data: BatchedDataDict[ClippedPGLossDataDict],
    repeated_batch: BatchedDataDict[DatumSpec],
    rewards: torch.Tensor,
    prompt_ids_for_adv: torch.Tensor,
    trajectory_teacher_logprobs: Optional[torch.Tensor],
    advantage_estimator: Any,
    advantage_penalties: list[Any],
    master_config: MasterConfig,
    timer: Timer,
) -> dict[str, Any]:
    """Compute the token-level advantages into train_data["advantages"].

    Runs the advantage estimator, the advantage penalties, the calibration of empty-generation samples and the advantage
    clipping, in that order.

    Args:
        train_data: Training data with the logprobs from _compute_logprobs.
        repeated_batch: Rollout batch (message logs, agent references).
        rewards: Per-sample rewards.
        prompt_ids_for_adv: Prompt token ids from _get_prompt_ids_for_adv.
        trajectory_teacher_logprobs: Teacher logprobs for on-policy distillation (async GRPO only), or None.
        advantage_estimator: Advantage estimator.
        advantage_penalties: Advantage penalties.
        master_config: Master configuration.
        timer: Timer for the advantage phase.

    Returns:
        Advantage penalty metrics, reduced to scalars.
    """
    # Pad teacher logprobs to match train_data sequence length.
    # from_batches pads to max(S_i); train_data may be longer
    # due to make_sequence_length_divisible_by. Zero-pad is safe
    # because the mask zeros out padding in advantage computation.
    if trajectory_teacher_logprobs is not None:
        train_S = train_data["input_ids"].shape[1]
        teacher_S = trajectory_teacher_logprobs.shape[1]
        if teacher_S > train_S:
            raise ValueError(
                f"Teacher logprobs seq length ({teacher_S}) > train_data seq length ({train_S}). "
                f"This should not happen - teacher logprobs are padded to max(S_i) by from_batches, "
                f"and train_data is padded to roundup(max(S_i), make_sequence_length_divisible_by)."
            )
        if teacher_S < train_S:
            trajectory_teacher_logprobs = torch.nn.functional.pad(
                trajectory_teacher_logprobs, (0, train_S - teacher_S), value=0.0
            )

    # Compute advantages with advantage_estimator using correct mask and logprobs
    with timer.time("advantage_calculation"):
        print("▶ Computing advantages...", flush=True)
        # Get token-level mask: token_mask * sample_mask
        token_mask = train_data["token_mask"]
        sample_mask = train_data["sample_mask"]
        mask = token_mask * sample_mask.unsqueeze(-1)

        train_data["advantages"] = advantage_estimator.compute_advantage(
            prompt_ids=prompt_ids_for_adv,
            rewards=rewards,
            mask=mask,
            logprobs_policy=train_data["prev_logprobs"],
            logprobs_reference=train_data.get("reference_policy_logprobs"),
            # "Per-environment"-style advantage estimators' kwargs
            agent_refs=repeated_batch.get("agent_ref"),
            # OPD kwargs
            teacher_logprobs=trajectory_teacher_logprobs.to(train_data["prev_logprobs"].device)
            if trajectory_teacher_logprobs is not None
            else None,
            prev_logprobs=train_data["prev_logprobs"],
            generation_logprobs=train_data["generation_logprobs"],
            sample_mask=train_data["sample_mask"],
        )
        del mask, token_mask, sample_mask

        # Log advantages stats
        print(
            f"  📊 Advantages stats (from estimator): {_distribution_stats_str(train_data['advantages'])}", flush=True
        )

        # Apply advantage-level penalties (GDPO-style)
        advantage_penalty_metrics: dict[str, Any] = {}  # helper variable for logging
        # Penalties write in-place into token slices; estimators may return a stride-0 .expand() view
        # (e.g. GRPO), which rejects in-place writes, so materialize it first.
        train_data["advantages"] = train_data["advantages"].contiguous()
        advantage_penalties_log = apply_advantage_penalties(
            advantages=train_data["advantages"],
            batch=repeated_batch,
            penalties=advantage_penalties,
            prompt_ids=prompt_ids_for_adv,
        )
        del prompt_ids_for_adv

        if advantage_penalties_log:
            print(
                "  📊 Advantage penalties stats:\n"
                + "\n".join(f"    - {k}: {_distribution_stats_str(p)}" for k, p in advantage_penalties_log.items()),
                flush=True,
            )
            # Reduce per-rollout penalties to scalars now so the tensors are not held across training/refit
            for k, p in advantage_penalties_log.items():
                advantage_penalty_metrics.update(
                    _calculate_single_metric(
                        p.detach().cpu().tolist(), p.numel(), f"advantage_penalties/{k}", percentile=[33, 67]
                    )
                )
        del advantage_penalties_log

        # Calibrate advantages of empty-generation samples
        empty_gen_sample_idxs = [
            i
            for i, message_log in enumerate(repeated_batch["message_log"])
            if any(message.get("has_empty_generation") for message in message_log)
        ]
        if empty_gen_sample_idxs:
            max_abs_adv = train_data["advantages"].abs().max().item()
            train_data["advantages"][empty_gen_sample_idxs] = -max_abs_adv
            print(
                f"⚖️ Advantage calibration: {len(empty_gen_sample_idxs)} empty-generation sample(s) set to -max|adv| = {-max_abs_adv:.4f}",
                flush=True,
            )
        del empty_gen_sample_idxs

        # Clip advantages to prevent extreme values from small std normalization
        clip_low = master_config["grpo"].get("advantage_clip_low")
        clip_high = master_config["grpo"].get("advantage_clip_high")
        if clip_low is not None:
            train_data["advantages"] = train_data["advantages"].clamp(min=clip_low)
        if clip_high is not None:
            train_data["advantages"] = train_data["advantages"].clamp(max=clip_high)
        del clip_low, clip_high

        print(
            f"  📊 Advantages stats (post-penalties): {_distribution_stats_str(train_data['advantages'])}", flush=True
        )
    return advantage_penalty_metrics


def _build_train_metrics(
    train_results: dict[str, Any],
    repeated_batch: BatchedDataDict[DatumSpec],
    input_lengths: torch.Tensor,
    train_data: BatchedDataDict[ClippedPGLossDataDict],
    flat_token_mask: torch.Tensor,
    advantage_penalty_metrics: dict[str, Any],
    rollout_metrics: dict[str, Any],
    advantage_estimator: Any,
    policy_generation: GenerationInterface,
    generation_logger_metrics: Optional[dict[str, Any]],
    seq_error_metrics: dict[str, float | int],
    num_mask_sample_filtered: int,
) -> dict[str, Any]:
    """Build the training metrics of a step.

    Args:
        train_results: Output of policy.train.
        repeated_batch: Training rollout batch.
        input_lengths: Per-sample input lengths.
        train_data: Training data with the final advantages.
        flat_token_mask: Flat token loss mask (bool).
        advantage_penalty_metrics: Output of _compute_advantages.
        rollout_metrics: Aggregated rollout metrics.
        advantage_estimator: Advantage estimator (its last_metrics are logged).
        policy_generation: Generation interface (its step metrics are logged and re-snapshotted).
        generation_logger_metrics: vLLM logger metrics, or None.
        seq_error_metrics: Output of _compute_logprobs.
        num_mask_sample_filtered: Number of samples masked because the environment flagged them.

    Returns:
        The step's training metrics. "generation_logger_metrics", when present, must be popped before logging.
    """
    # # Masked advantages tracking metrics (only for valid response tokens)
    response_advantages = torch.masked_select(train_data["advantages"], flat_token_mask)

    metrics: dict[str, Any] = {
        "loss": train_results["loss"].numpy(),
        "grad_norm": train_results["grad_norm"].numpy(),
        "mean_prompt_length": repeated_batch["length"].numpy(),
        "total_num_tokens": input_lengths.numpy(),  # must be logged, used downstream for other logs
        **_calculate_single_metric(
            response_advantages.detach().cpu().tolist(),
            response_advantages.numel(),
            "final_advantages",
            percentile=[1, 5, 10, 30, 70, 90, 95, 99],
        ),
        **advantage_penalty_metrics,
    }
    del response_advantages
    gc.collect()
    _malloc_trim()

    if "moe_metrics" in train_results:
        metrics.update({f"moe/{k}": v for k, v in train_results["moe_metrics"].items()})
    if "mtp_metrics" in train_results:
        metrics.update({f"mtp/{k}": v for k, v in train_results["mtp_metrics"].items()})
    if "mtp_grad_norm" in train_results:
        metrics["mtp/grad_norm"] = train_results["mtp_grad_norm"].numpy()
    metrics.update(train_results["all_mb_metrics"])
    for k, v in metrics.items():
        if k in {"probs_ratio_min", "probs_ratio_clamped_min"}:
            valid_values = [x for x in v if not np.isinf(x)]
            metrics[k] = np.min(valid_values).item() if valid_values else -1.0
        elif k in {"probs_ratio_max", "probs_ratio_clamped_max"}:
            valid_values = [x for x in v if not np.isinf(x)]
            metrics[k] = np.max(valid_values).item() if valid_values else -1.0
        elif k in {"lr", "wd", "reward", "global_valid_seqs", "global_valid_toks", "mean_prompt_length"}:
            metrics[k] = np.mean(v).item()
        else:
            metrics[k] = np.sum(v).item()
    metrics.update(rollout_metrics)
    metrics["num_mask_sample_filtered"] = num_mask_sample_filtered

    if hasattr(advantage_estimator, "last_metrics") and advantage_estimator.last_metrics:
        metrics.update(advantage_estimator.last_metrics)
    if hasattr(policy_generation, "get_step_metrics"):
        gen_step_metrics = policy_generation.get_step_metrics()  # pyrefly: ignore[missing-attribute]
        metrics.update(gen_step_metrics)
        policy_generation.snapshot_step_metrics()  # pyrefly: ignore[missing-attribute]
    if generation_logger_metrics is not None:
        metrics["generation_logger_metrics"] = generation_logger_metrics

    # Always log sequence-level error metrics (useful for deciding threshold)
    metrics.update(seq_error_metrics)
    return metrics


def _set_checkpoint_metric(
    grpo_save_state: GRPOSaveState, metrics: dict[str, Any], master_config: MasterConfig
) -> None:
    """Store this step's value of checkpointing.metric_name in the save state.

    Args:
        grpo_save_state: Training state about to be checkpointed.
        metrics: This step's training metrics.
        master_config: Master configuration.
    """
    full_metric_name = master_config["checkpointing"]["metric_name"]
    if full_metric_name is not None:
        assert full_metric_name.startswith("train:") or full_metric_name.startswith("val:"), (
            f"metric_name={full_metric_name} must start with 'val:' or 'train:',\n"
            f'followed by the corresponding name in the "val" or "train" metrics dictionary.'
            f"  If you are using an old config, please updated checkpointing.metric_name to the new format, "
            f" e.g. 'val_reward --> 'val:accuracy'"
        )
        prefix, metric_name = full_metric_name.split(":", 1)
        if prefix == "val":
            print(
                f"⚠️ Validation is not supported by this codebase; skipping checkpoint metric {full_metric_name}.",
                flush=True,
            )
            if full_metric_name in grpo_save_state:
                del grpo_save_state[full_metric_name]
        else:
            if metric_name not in metrics:
                raise ValueError(f"Metric {metric_name} not found in {prefix} metrics")
            grpo_save_state[full_metric_name] = metrics[metric_name]


def _record_checkpoint_completion(checkpointer: CheckpointManager, checkpoint_step: int) -> None:
    """Record when the latest checkpoint was saved, and its step, in the checkpoint directory's training_info.json.

    Args:
        checkpointer: Checkpoint manager.
        checkpoint_step: Step of the checkpoint just saved.
    """
    # Record checkpoint completion for crash-recovery analysis
    cp_info_path = os.path.join(str(checkpointer.checkpoint_dir), "training_info.json")
    cp_info: dict[str, Any] = {}
    if os.path.exists(cp_info_path):
        with open(cp_info_path) as f:
            cp_info = json.load(f)
    cp_info["last_successful_cp_save_completion"] = time.time()
    cp_info["last_checkpoint_step"] = checkpoint_step
    with open(cp_info_path, "w") as f:
        json.dump(cp_info, f)

    del cp_info
    _malloc_trim()
    _log_rss("post-checkpoint")


def _log_train_data_jsonl(
    logger: Logger,
    repeated_batch: BatchedDataDict[DatumSpec],
    rewards: torch.Tensor,
    train_data: BatchedDataDict[ClippedPGLossDataDict],
    master_config: MasterConfig,
    log_step: int,
) -> None:
    """Write the step's per-sample training data to train_data_step{log_step}.jsonl when NeMo-Gym responses are logged.

    Args:
        logger: Logger.
        repeated_batch: Training rollout batch.
        rewards: Per-sample rewards.
        train_data: Training data with the final advantages.
        master_config: Master configuration.
        log_step: Step number used in the file name.
    """
    # NeMo Gym responses can be very large and expensive to log;
    # when `env.should_log_nemo_gym_responses`` is false, skip writing this jsonl
    if _should_log_nemo_gym_responses(master_config):
        log_data = {}
        if "agent_ref" in repeated_batch:
            log_data["agent_ref"] = repeated_batch["agent_ref"]
        # log_data["content"] = flat_messages_content
        log_data["rewards"] = rewards.tolist()
        # log_data["input_lengths"] = input_lengths.tolist()
        # log_data["token_ids"] = train_data["input_ids"].tolist()
        # log_data["token_loss_mask"] = train_data["token_mask"].tolist()
        # log_data["sample_loss_mask"] = train_data["sample_mask"].tolist()
        log_data["advantages"] = [
            _distribution_stats(train_data["advantages"][i], train_data["token_mask"][i])
            for i in range(train_data["advantages"].shape[0])
        ]
        # log_data["generation_logprobs"] = train_data["generation_logprobs"].tolist()
        # log_data["prev_logprobs"] = train_data["prev_logprobs"].tolist()

        if "full_result" in repeated_batch:
            if _should_log_hashed_nemo_gym_responses(master_config):
                log_data["full_result"] = [
                    {
                        "full_hash": hash_list_dicts(fr["responses_create_params"]["input"]),
                        "user_hash": hash_list_dicts(get_user_turns(fr["responses_create_params"]["input"])),
                    }
                    for fr in repeated_batch["full_result"]
                ]
            else:
                log_data["full_result"] = repeated_batch["full_result"]

        logger.log_batched_dict_as_jsonl(log_data, f"train_data_step{log_step}.jsonl")
        del log_data


def _shutdown_workers(
    task_to_env: dict[str, EnvironmentInterface],
    val_task_to_env: Optional[dict[str, EnvironmentInterface]],
    policy_generation: GenerationInterface,
    policy: ColocatablePolicyInterface,
) -> None:
    """Shut down the environments, then the generation workers, then the policy workers.

    Args:
        task_to_env: Training environments.
        val_task_to_env: Validation environments.
        policy_generation: Generation interface.
        policy: Training policy.
    """
    # Environments must be shut down before generation workers because
    # they may have in-flight HTTP requests to vLLM HTTP endpoints.
    # Killing generation first leaves environments retrying dead connections.
    for env_dict in (task_to_env, val_task_to_env):
        if env_dict is None:
            continue
        for task_name, env in env_dict.items():
            print(f"🛑 Shutting down environment {task_name}...")
            try:
                ray.get(env.shutdown.remote(), timeout=10)
            except Exception:
                try:
                    ray.kill(env)
                except Exception as e:
                    print(f"Error shutting down environment {task_name}: {e}")

    print("🛑 Shutting down generation workers...")
    try:
        policy_generation.shutdown()
    except Exception as e:
        print(f"Error shutting down generation workers: {e}")

    if policy is not policy_generation:
        print("🛑 Shutting down policy workers...")
        try:
            policy.shutdown()
        except Exception as e:
            print(f"Error shutting down policy workers: {e}")


async def _collect_sync_rollout_groups(
    policy_generation: GenerationInterface,
    repeated_batch: BatchedDataDict[DatumSpec],
    tokenizer: TokenizerType,
    task_to_env: dict[str, EnvironmentInterface],
    master_config: MasterConfig,
    step: Optional[int] = None,
) -> list[tuple[BatchedDataDict[DatumSpec], dict[str, Any]]]:
    """Roll out one SYNC GRPO generation batch with NeMo-Gym and collect its prompt groups.

    Mirrors AsyncTrajectoryCollector._run_prompt_group_worker: each prompt group is moved to CPU and timed as it
    completes, and a failed batch is retried with exponential backoff (its partial groups are discarded) before the
    error is raised.

    Args:
        policy_generation: Generation interface serving the NeMo-Gym requests.
        repeated_batch: Prompts repeated num_generations_per_prompt times, with stamped NeMo-Gym task indices.
        tokenizer: Tokenizer.
        task_to_env: Environments, including "nemo_gym".
        master_config: Master configuration.
        step: 1-indexed training step number for rollout logging.

    Returns:
        One (batch, rollout metrics) pair per prompt group, in dataloader order (sorted by NeMo-Gym task index), with
        the rows of each group in input order.
    """
    retry_count = 0
    while True:
        rollout_start = time.perf_counter()
        groups: list[tuple[Optional[int], BatchedDataDict[DatumSpec], dict[str, Any]]] = []
        try:
            async for nemo_gym_rollout_result in run_async_nemo_gym_rollout(
                policy_generation=policy_generation,
                input_batch=repeated_batch,
                tokenizer=tokenizer,
                task_to_env=task_to_env,
                generation_config=master_config["policy"]["generation"],
                num_generations=master_config["grpo"]["num_generations_per_prompt"],
                max_seq_len=None,
                max_rollout_turns=None,
                greedy=False,
                master_config=master_config,
                restore_input_order=True,
                step=step,
            ):
                rollout_metrics = dict(nemo_gym_rollout_result.rollout_metrics)
                # Per-group wall-clock duration for long-tail diagnostics, as in the trajectory collector
                rollout_metrics["trajectory_duration_s"] = time.perf_counter() - rollout_start
                groups.append(
                    (
                        nemo_gym_rollout_result.ng_task_index,
                        nemo_gym_rollout_result.final_batch.to("cpu"),
                        rollout_metrics,
                    )
                )
            break
        except Exception:
            if retry_count >= SYNC_ROLLOUT_MAX_RETRIES:
                raise
            retry_delay = SYNC_ROLLOUT_RETRY_DELAY_BASE_S * (2**retry_count)
            print(
                f"❌ SYNC GRPO rollout failed (attempt {retry_count + 1}/{SYNC_ROLLOUT_MAX_RETRIES + 1}), "
                f"retrying in {retry_delay:.1f}s: {traceback.format_exc()}",
                flush=True,
            )
            await asyncio.sleep(retry_delay)
            retry_count += 1

    if any(task_index is None for task_index, _, _ in groups):
        raise RuntimeError("SYNC GRPO needs a NeMo-Gym task index on every prompt group to keep the dataloader order")
    groups.sort(key=lambda group: cast(int, group[0]))
    return [(group_batch, group_rollout_metrics) for _, group_batch, group_rollout_metrics in groups]


def grpo_train(
    policy: ColocatablePolicyInterface,
    policy_generation: Optional[GenerationInterface],
    dataloader: StatefulDataLoader,
    val_dataloader: Optional[StatefulDataLoader],
    tokenizer: TokenizerType,
    loss_fn: LossFunction,
    task_to_env: dict[str, EnvironmentInterface],
    val_task_to_env: Optional[dict[str, EnvironmentInterface]],
    logger: Logger,
    checkpointer: CheckpointManager,
    grpo_save_state: GRPOSaveState,
    master_config: MasterConfig,
) -> None:
    """Run SYNC GRPO training: every step refits the generation workers, rolls out with NeMo-Gym, then trains.

    Every step generates with the current policy weights, so all trajectories are on-policy. Generation and training
    alternate, with colocated or non-colocated inference. Rewards, advantages, penalties and metrics go through the same
    helpers as async GRPO. On-policy distillation and reward scaling are not supported.

    Args:
        policy: Training policy
        policy_generation: Generation interface (None generates with the policy itself, without refits)
        dataloader: Training data loader
        val_dataloader: Validation data loader (unused: validation is not supported by this codebase)
        tokenizer: Tokenizer
        loss_fn: Loss function
        task_to_env: Training environments
        val_task_to_env: Validation environments (only shut down at the end)
        logger: Logger
        checkpointer: Checkpoint manager
        grpo_save_state: Training state
        master_config: Master configuration
    """
    grpo_config = master_config["grpo"]
    # On-policy distillation, in any form, needs the teacher logprobs that only the async trajectory collector computes
    if opd_module.is_opd_enabled(master_config) or (
        "advantage_estimator" in grpo_config and grpo_config["advantage_estimator"]["name"] == "opd"
    ):
        raise NotImplementedError(
            "On-policy distillation is not supported with SYNC GRPO. Enable async GRPO (grpo.async_grpo.enabled: true) "
            "to use on_policy_distillation or the 'opd' advantage estimator."
        )
    assert _should_use_nemo_gym(master_config), "SYNC GRPO only supports NeMo-Gym rollouts (env.should_use_nemo_gym)."
    if grpo_config["reward_scaling"]["enabled"]:
        raise NotImplementedError("grpo.reward_scaling is not supported with SYNC GRPO.")
    use_dynamic_sampling = grpo_config["use_dynamic_sampling"]
    if use_dynamic_sampling:
        assert (
            "dynamic_sampling_max_gen_batches" in grpo_config and grpo_config["dynamic_sampling_max_gen_batches"] > 0
        ), "grpo.dynamic_sampling_max_gen_batches must be set and > 0 when grpo.use_dynamic_sampling is true."
    elif "batch_multiplier" in grpo_config:
        assert grpo_config["batch_multiplier"] == 1, (
            "grpo.batch_multiplier > 1 can only be used with grpo.use_dynamic_sampling: true."
        )

    last_checkpoint_path = checkpointer.get_latest_checkpoint_path()
    if last_checkpoint_path is not None and os.path.exists(os.path.join(last_checkpoint_path, "replay_buffer.pt")):
        raise ValueError(
            f"SYNC GRPO cannot resume a checkpoint written by async GRPO ({last_checkpoint_path} has replay_buffer.pt). "
            "Resume it with grpo.async_grpo.enabled: true, or train SYNC GRPO in a new checkpoint directory."
        )

    # async_utils imports MasterConfig from this module, so import it lazily
    from nemo_rl.algorithms.async_utils import _NEXT_NG_TASK_INDEX_KEY, stamp_ng_task_indices

    timer = Timer(context={"worker": "driver"})
    timeout = TimeoutChecker(timeout=master_config["checkpointing"]["checkpoint_must_save_by"], fit_last_save_time=True)
    timeout.start_iterations()
    NEED_REFIT = True

    # Setup generation interface
    if policy_generation is None:
        policy_generation = policy
        NEED_REFIT = False
    POLICY_GENERATION_STALE = True  # tracks if generation needs a refit before running
    assert policy_generation is not None

    # Training state
    current_step = grpo_save_state["current_step"]  # current step within an epoch
    total_steps = grpo_save_state["total_steps"]  # total steps across all epochs
    current_epoch = grpo_save_state["current_epoch"]
    consumed_samples = grpo_save_state["consumed_samples"]
    total_valid_tokens = grpo_save_state["total_valid_tokens"]
    max_num_steps = grpo_config["max_num_steps"]
    max_num_epochs = grpo_config["max_num_epochs"]
    num_prompts_per_step = grpo_config["num_prompts_per_step"]
    num_generations_per_prompt = grpo_config["num_generations_per_prompt"]
    train_samples_per_step = num_prompts_per_step * num_generations_per_prompt
    colocated_inference = master_config["policy"]["generation"]["colocated"]["enabled"]
    policy_config = master_config["policy"]
    refit_buffer_size_gb = policy_config["refit_buffer_size_gb"] if "refit_buffer_size_gb" in policy_config else None
    if grpo_config["val_period"] > 0 or grpo_config["val_at_start"] or grpo_config["val_at_end"]:
        print(
            "⚠️ Validation is not supported by this codebase; skipping validation and continuing training.", flush=True
        )

    # Initialize advantage estimator and advantage penalties
    advantage_estimator = create_advantage_estimator(
        master_config["grpo"]["advantage_estimator"],
        master_config["loss_fn"],
        master_config.get("on_policy_distillation", None),
    )
    if hasattr(advantage_estimator, "load_state_dict"):
        advantage_estimator.load_state_dict(grpo_save_state)  # pyrefly: ignore[missing-attribute]
    advantage_penalties = create_advantage_penalties(grpo_config, cast(dict, master_config["loss_fn"]))
    for penalty in advantage_penalties:
        for config in penalty.penalties:
            print(f"  ✓ {config.name} uses {config.settings.normalizer.name} normalization for advantage penalties")

    # Semantic loop onset detection (optional block of the N-gram repetition penalty): locate where a looping rollout
    # begins re-saying earlier steps, from the policy's hidden states in the logprob pass
    semantic_onset = get_semantic_onset_config(master_config)
    semantic_onset_tables = build_boundary_tables(tokenizer) if semantic_onset is not None else None
    semantic_onset_bar: Optional[float] = None  # recalibrated every step from the clean rollouts
    if semantic_onset is not None:
        print(f"  ✓ Semantic loop onset detection is on: {dict(semantic_onset[0])}")

    # Continue the NeMo-Gym task indices of the latest checkpoint, as the trajectory collector does
    next_ng_task_index = 0
    if last_checkpoint_path is not None:
        rollouts_path = os.path.join(last_checkpoint_path, "rollouts.pt")
        if os.path.exists(rollouts_path):
            next_ng_task_index = int(torch.load(rollouts_path, weights_only=False)[_NEXT_NG_TASK_INDEX_KEY])

    # Snapshot spec decode counters so that each step reports its own deltas
    if hasattr(policy_generation, "snapshot_step_metrics"):
        policy_generation.snapshot_step_metrics()  # pyrefly: ignore[missing-attribute]

    # Dynamic sampling (DAPO) state of the current training step, kept across dataloader batches
    batch_cache: list[BatchedDataDict[DatumSpec]] = []
    step_rollout_metrics: list[dict[str, Any]] = []
    dynamic_sampling_num_gen_batches = 0
    dynamic_sampling_metrics: dict[str, Any] = {}

    print("🚀 Starting SYNC GRPO training", flush=True)
    try:
        while current_epoch < max_num_epochs and total_steps < max_num_steps:
            print(f"\n{'=' * 25} Epoch {current_epoch + 1}/{max_num_epochs} {'=' * 25}")
            for batch in dataloader:
                print(
                    f"\n{'=' * 25} Step {current_step + 1}/{min(len(dataloader), max_num_steps)} {'=' * 25}", flush=True
                )
                maybe_gpu_profile_step(policy, total_steps + 1)
                if policy != policy_generation:
                    maybe_gpu_profile_step(policy_generation, total_steps + 1)
                # Dump the driver's stacks if this step blocks for too long (e.g. in refit, rollouts or checkpointing),
                # so that a hang shows where the driver waits. Every step re-arms the timer.
                faulthandler.dump_traceback_later(SYNC_STEP_STACK_DUMP_TIMEOUT_S, repeat=True)

                with timer.time("total_step_time"):
                    # Bring the generation workers up to date with the latest policy weights
                    print("▶ Preparing for generation...", flush=True)
                    with timer.time("prepare_for_generation/total"):
                        if NEED_REFIT and POLICY_GENERATION_STALE:
                            refit_policy_generation(
                                policy,
                                policy_generation,
                                colocated_inference,
                                _refit_buffer_size_gb=refit_buffer_size_gb,
                                timer=timer,
                            )
                            POLICY_GENERATION_STALE = False
                        else:
                            if colocated_inference:
                                policy.offload_after_refit()  # unload optimizer to make space for generation
                            policy_generation.prepare_for_generation()

                    with timer.time("generation"):
                        policy_generation.clear_logger_metrics()
                        next_ng_task_index = stamp_ng_task_indices(batch, next_ng_task_index)
                        generation_input_batch = batch.repeat_interleave(num_generations_per_prompt)
                        print(f"▶ Generating responses for batch of size {generation_input_batch.size}...", flush=True)
                        rollout_groups = asyncio.run(
                            _collect_sync_rollout_groups(
                                policy_generation,
                                generation_input_batch,
                                tokenizer,
                                task_to_env,
                                master_config,
                                step=total_steps + 1,
                            )
                        )
                        del generation_input_batch
                        # inflight batch sizes and num pending samples are collected from each worker
                        generation_logger_metrics = policy_generation.get_logger_metrics()
                        policy_generation.finish_generation()
                    dynamic_sampling_num_gen_batches += 1
                    step_rollout_metrics.extend(group_rollout_metrics for _, group_rollout_metrics in rollout_groups)

                    print("▶ Processing rewards...")
                    with timer.time("reward_calculation"):
                        generation_batch = BatchedDataDict.from_batches(
                            [group_batch for group_batch, _ in rollout_groups]
                        )
                        del rollout_groups
                        # Dynamic sampling filters on the environment's rewards; reward shaping edits them in place
                        unshaped_rewards = generation_batch["total_reward"].clone()
                        generation_batch = _shape_rewards(generation_batch, master_config)

                    if use_dynamic_sampling:
                        with timer.time("dynamic_sampling"):
                            # Drop the prompt groups whose environment rewards are all equal (DAPO), by exact equality
                            # since a float std can be rounding noise (NeMo-RL v0.7.0/v0.8.0)
                            group_rewards = unshaped_rewards.view(-1, num_generations_per_prompt)
                            is_kept_group = group_rewards.amin(dim=1) != group_rewards.amax(dim=1)
                            kept_sample_idxs = torch.nonzero(
                                is_kept_group.repeat_interleave(num_generations_per_prompt)
                            ).squeeze(-1)
                            if kept_sample_idxs.numel() > 0:
                                batch_cache.append(generation_batch.select_indices(kept_sample_idxs.tolist()))
                            num_kept_samples = sum(cached_batch.size for cached_batch in batch_cache)
                            print(
                                f"Detected {num_kept_samples // num_generations_per_prompt} prompt groups with varying "
                                f"rewards; {num_prompts_per_step} are required and used for training.",
                                flush=True,
                            )
                            if num_kept_samples < train_samples_per_step:
                                dynamic_sampling_max_gen_batches = grpo_config["dynamic_sampling_max_gen_batches"]
                                if dynamic_sampling_num_gen_batches >= dynamic_sampling_max_gen_batches:
                                    raise ValueError(
                                        f"Dynamic sampling has reached the maximum allowed number of batches "
                                        f"({dynamic_sampling_max_gen_batches}). Consider evaluating the complexity of "
                                        "your data or adjusting the num_prompts_per_step or num_generations_per_prompt "
                                        "parameters to enhance the diversity of the samples."
                                    )
                                print(
                                    f"Processed {dynamic_sampling_num_gen_batches} generation batches so far out of "
                                    f"{dynamic_sampling_max_gen_batches}; generating more.",
                                    flush=True,
                                )
                                continue
                            repeated_batch = BatchedDataDict.from_batches(batch_cache).slice(0, train_samples_per_step)
                            dynamic_sampling_metrics = {
                                "dynamic_sampling_num_gen_batches": dynamic_sampling_num_gen_batches,
                                "dynamic_sampling_num_discarded_valid_samples": num_kept_samples
                                - train_samples_per_step,
                            }
                    else:
                        repeated_batch = generation_batch
                    del generation_batch, unshaped_rewards

                    # Enforce fixed training batch: num_prompts_per_step * num_generations_per_prompt
                    if repeated_batch.size != train_samples_per_step:
                        raise RuntimeError(
                            f"SYNC GRPO expected a training batch of {train_samples_per_step} samples, "
                            f"got {repeated_batch.size}."
                        )
                    # Optional sanity: ensure DP divisibility to avoid sharding issues
                    dp_size = policy.sharding_annotations.get_axis_size("data_parallel")
                    if train_samples_per_step % dp_size != 0:
                        raise AssertionError(
                            f"Configuration error: (num_prompts_per_step * num_generations_per_prompt) = {train_samples_per_step} must be divisible by data_parallel size {dp_size}."
                        )
                    print(f"Got trajectory batch (size: {repeated_batch.size})")
                    rollout_metrics = _aggregate_rollout_metrics(step_rollout_metrics)

                    with timer.time("reward_calculation"):
                        prompt_ids_for_adv = _get_prompt_ids_for_adv(repeated_batch, tokenizer)
                        rewards = repeated_batch["total_reward"]

                    # Prepare training data (same as async GRPO)
                    train_data, input_lengths, flat_token_mask, flat_messages_content, num_mask_sample_filtered = (
                        _prepare_train_data(repeated_batch, tokenizer, master_config, timer)
                    )
                    segment_probe, segment_stop, loop_anchors = None, None, None
                    if semantic_onset is not None:
                        segment_probe = get_segment_probe(semantic_onset[0], cast(dict, semantic_onset_tables))
                        segment_stop, loop_anchors = segment_stops(
                            repeated_batch["message_log"], train_data["input_lengths"], semantic_onset[1]
                        )
                    seq_error_metrics, policy_logprob_output = _compute_logprobs(
                        policy, train_data, rewards, master_config, timer, segment_probe, segment_stop
                    )
                    if semantic_onset is not None:
                        # Before the advantages: the penalty may start at the semantic onset found here
                        semantic_onset_bar = detect_semantic_onsets(
                            repeated_batch,
                            train_data,
                            cast(torch.Tensor, segment_stop),
                            cast(list, loop_anchors),
                            cast(BatchedDataDict, policy_logprob_output),
                            cast(dict, semantic_onset_tables),
                            semantic_onset[0],
                            semantic_onset_bar,
                            tokenizer,
                        )
                    del policy_logprob_output, segment_stop, loop_anchors
                    advantage_penalty_metrics = _compute_advantages(
                        train_data,
                        repeated_batch,
                        rewards,
                        prompt_ids_for_adv,
                        None,
                        advantage_estimator,
                        advantage_penalties,
                        master_config,
                        timer,
                    )
                    del prompt_ids_for_adv
                    gc.collect()
                    _malloc_trim()
                    _log_rss("before train")

                    print("▶ Preparing for training...")
                    with timer.time("training_prep"):
                        policy.prepare_for_training()  # set model train and reload optim to GPU
                        POLICY_GENERATION_STALE = True

                    print("▶ Training policy...")
                    with timer.time("policy_training"):
                        train_results = policy.train(train_data, loss_fn, timer=timer)
                    del train_data["reference_policy_logprobs"]
                    gc.collect()
                    _malloc_trim()
                    _log_rss("after train")

                    is_last_step = (total_steps + 1 >= max_num_steps) or (
                        (current_epoch + 1 == max_num_epochs) and (current_step + 1 == len(dataloader))
                    )

                    metrics = _build_train_metrics(
                        train_results,
                        repeated_batch,
                        input_lengths,
                        train_data,
                        flat_token_mask,
                        advantage_penalty_metrics,
                        rollout_metrics,
                        advantage_estimator,
                        policy_generation,
                        generation_logger_metrics,
                        seq_error_metrics,
                        num_mask_sample_filtered,
                    )
                    del advantage_penalty_metrics, flat_token_mask, rollout_metrics, seq_error_metrics
                    if use_dynamic_sampling:
                        metrics.update(dynamic_sampling_metrics)
                        metrics["filtered_reward"] = rewards.float().mean().item()
                    total_valid_tokens += metrics["global_valid_toks"]

                    # Checkpointing
                    consumed_samples += num_prompts_per_step
                    timeout.mark_iteration()

                    # +1 because step is 0-indexed
                    checkpointing_config = master_config["checkpointing"]
                    ft_save_period = (
                        checkpointing_config["ft_save_period"] if "ft_save_period" in checkpointing_config else None
                    )
                    should_save_by_step = (
                        is_last_step
                        or (total_steps + 1) % checkpointing_config["save_period"] == 0
                        or (ft_save_period is not None and (total_steps + 1) % ft_save_period == 0)
                    )
                    # Check if timeout-based checkpointing is enabled in config.
                    should_save_by_timeout = timeout.check_save()

                    if checkpointing_config["enabled"] and (should_save_by_step or should_save_by_timeout):
                        policy.prepare_for_training()

                        # +1 because step is 0-indexed
                        grpo_save_state["current_step"] = current_step + 1
                        grpo_save_state["total_steps"] = total_steps + 1
                        grpo_save_state["current_epoch"] = current_epoch
                        grpo_save_state["total_valid_tokens"] = total_valid_tokens
                        grpo_save_state["consumed_samples"] = consumed_samples
                        if hasattr(advantage_estimator, "state_dict"):
                            estimator_state = advantage_estimator.state_dict()  # pyrefly: ignore[missing-attribute]
                            grpo_save_state.update(estimator_state)
                        _set_checkpoint_metric(grpo_save_state, metrics, master_config)

                        with timer.time("checkpointing"):
                            # Settle the previous (possibly async) checkpoint before starting a new one
                            checkpointer.finalize_pending()

                            print(f"Saving checkpoint for step {total_steps + 1}...", flush=True)
                            checkpoint_path = checkpointer.init_tmp_checkpoint(
                                total_steps + 1, grpo_save_state, master_config
                            )
                            policy.save_checkpoint(
                                weights_path=os.path.join(checkpoint_path, "policy", "weights"),
                                optimizer_path=os.path.join(checkpoint_path, "policy", "optimizer"),
                                tokenizer_path=os.path.join(checkpoint_path, "policy", "tokenizer"),
                                checkpointing_cfg=checkpointing_config,
                            )
                            torch.save(dataloader.state_dict(), os.path.join(checkpoint_path, "train_dataloader.pt"))
                            torch.save(
                                {_NEXT_NG_TASK_INDEX_KEY: next_ng_task_index},
                                os.path.join(checkpoint_path, "rollouts.pt"),
                            )
                            checkpointer.begin_finalization(
                                checkpoint_path,
                                wait_fn=policy.finalize_async_save,  # pyrefly: ignore[missing-attribute]
                            )
                            _record_checkpoint_completion(checkpointer, total_steps + 1)

                # Logging
                _log_train_data_jsonl(logger, repeated_batch, rewards, train_data, master_config, total_steps + 1)
                del train_data, flat_messages_content, repeated_batch, input_lengths
                gc.collect()
                _malloc_trim()

                timing_metrics: dict[str, float] = timer.get_timing_metrics(reduction_op="sum")  # type: ignore

                # NeMo-Gym requires the vLLM backend, so the generation config is a VllmConfig
                vllm_config = cast(VllmConfig, master_config["policy"]["generation"])["vllm_cfg"]
                if (
                    "enable_vllm_metrics_logger" in vllm_config
                    and vllm_config["enable_vllm_metrics_logger"]
                    and master_config["logger"]["wandb_enabled"]
                ):
                    log_generation_metrics_to_wandb(
                        generation_logger_metrics, total_steps + 1, vllm_config["vllm_metrics_logger_interval"], logger
                    )

                # Plot ISL/OSL/ISL+OSL histograms to wandb (NeMo-Gym always runs the async engine)
                for metric_name in metrics.keys():
                    if metric_name.startswith("histogram/"):
                        logger.log_histogram(metrics[metric_name], total_steps + 1, f"generation_metrics/{metric_name}")

                print("\n📊 Training Results:")
                print(f"  • Loss: {metrics['loss']:.4f}")
                print(f"  • Generation KL Error: {metrics['gen_kl_error']:.4f}")
                print(f"  • Avg Reward: {np.mean(rewards.numpy()):.4f}")

                print("\n⏱️  Timing:")
                total_time = timing_metrics.get("total_step_time", 0)
                print(f"  • Total step time: {total_time:.2f}s")
                for k, v in sorted(timing_metrics.items(), key=lambda item: item[1], reverse=True):
                    if k != "total_step_time":
                        percent = (v / total_time * 100) if total_time > 0 else 0
                        print(f"  • {k}: {v:.2f}s ({percent:.1f}%)")

                total_num_gpus = master_config["cluster"]["num_nodes"] * master_config["cluster"]["gpus_per_node"]
                timing_metrics["valid_tokens_per_sec_per_gpu"] = (
                    metrics["global_valid_toks"] / total_time / total_num_gpus
                )

                # print_performance_metrics reads generation_logger_metrics and
                # per_worker_token_counts from metrics dict, then deletes per_worker_token_counts.
                performance_metrics = print_performance_metrics(train_results, metrics, timing_metrics, master_config)

                # Remove non-scalar generation metrics that are logged separately.
                metrics.pop("generation_logger_metrics", None)
                for _hk in [k for k in metrics if k.startswith("histogram/")]:
                    del metrics[_hk]
                del train_results, generation_logger_metrics
                gc.collect()

                logger.log_metrics(performance_metrics, total_steps + 1, prefix="performance")
                logger.log_metrics(metrics, total_steps + 1, prefix="train")
                # step_finished=True here since this is the final log of our current step.
                logger.log_metrics(timing_metrics, total_steps + 1, prefix="timing/train", step_finished=True)

                del metrics, timing_metrics, performance_metrics, rewards
                gc.collect()
                _malloc_trim()
                _log_rss("end-step")

                # The next training step starts with an empty dynamic sampling cache
                batch_cache = []
                step_rollout_metrics = []
                dynamic_sampling_num_gen_batches = 0
                dynamic_sampling_metrics = {}

                timer.reset()
                current_step += 1
                total_steps += 1
                if should_save_by_timeout:
                    print("Timeout has been reached, stopping training early", flush=True)
                    return
                if total_steps >= max_num_steps:
                    print("Max number of steps has been reached, stopping training early", flush=True)
                    return

            current_epoch += 1
            current_step = 0  # Reset step counter for new epoch

    finally:
        faulthandler.cancel_dump_traceback_later()
        # Flushes the last checkpoint's background finalization on every exit, including the end of the last epoch
        try:
            checkpointer.shutdown()
        except Exception as e:
            print(f"Error finalizing pending checkpoint: {e}")
        try:
            logger.close()
        except Exception as e:
            print(f"Error closing logger: {e}")
        _shutdown_workers(task_to_env, val_task_to_env, policy_generation, policy)
        print("SYNC GRPO training complete!")
