from __future__ import annotations

import math
import statistics
from typing import TYPE_CHECKING, Any, Mapping, Sequence, TypedDict

import torch

if TYPE_CHECKING:
    from torch import Tensor
    from transformers.tokenization_utils_base import PreTrainedTokenizerBase


# ========================= Config ========================= #
class SemanticOnsetConfig(TypedDict):
    """Config of the semantic loop onset detection, nested in the N-gram repetition penalty config.

    A looping rollout starts re-saying earlier steps in new words before it repeats them verbatim. The detection locates
    the token where that re-saying begins, from the policy's own final hidden states, so the N-gram penalty can start
    there instead of at the first verbatim repeat.
    """

    # False: only annotate the rollouts and print what was found. True: also extend the penalty back to the onset.
    extend_penalty: bool
    # Quantile of the clean rollouts' similarities that a segment has to reach to count as re-said.
    quantile: float
    # Number of earlier segments searched for the segment that is being re-said.
    match_window: int
    # Score of a re-said segment in the backward walk from the verbatim start (any other segment costs 1).
    hit_score: float
    # Segments shorter than this are merged into the following one.
    min_segment_tokens: int
    # Segments longer than this are split.
    max_segment_tokens: int


def get_semantic_onset_config(master_config: Mapping[str, Any]) -> tuple[SemanticOnsetConfig, int] | None:
    """Read the semantic loop onset settings from the master config.

    The detection is on when the N-gram repetition penalty is enabled and its config has a ``semantic_onset`` block.

    Args:
        master_config: Master configuration.

    Returns:
        The ``semantic_onset`` block and the N-gram size of the repetition penalty, or None when the detection is off.
    """
    grpo_config = master_config["grpo"]
    if "advantage_penalty" not in grpo_config or not grpo_config["advantage_penalty"]:
        return None
    advantage_penalty_config = grpo_config["advantage_penalty"]
    if "n_gram_repetition" not in advantage_penalty_config or not advantage_penalty_config["n_gram_repetition"]:
        return None
    n_gram_config = advantage_penalty_config["n_gram_repetition"]
    if "semantic_onset" not in n_gram_config or not n_gram_config["enabled"]:
        return None
    return n_gram_config["semantic_onset"], n_gram_config["size"]


def get_segment_probe(settings: SemanticOnsetConfig, tables: dict[str, Tensor]) -> dict[str, Any]:
    """Assemble what the policy workers need (the `segment_probe` argument of get_logprobs).

    The boundary tables travel with it, so the workers cut the rollouts into exactly the segments the driver cuts.

    Args:
        settings: The semantic_onset config block.
        tables: Output of build_boundary_tables.

    Returns:
        The boundary tables, the window of the match search and the segment length limits.
    """
    return {
        "tables": tables,
        "match_window": settings["match_window"],
        "min_segment_tokens": settings["min_segment_tokens"],
        "max_segment_tokens": settings["max_segment_tokens"],
    }


# ========================= Sentences ========================= #
def build_boundary_tables(tokenizer: PreTrainedTokenizerBase) -> dict[str, Tensor]:
    """Build the lookup tables that tell where sentences and lines end, from the decoded text of every token.

    Args:
        tokenizer: Tokenizer of the policy.

    Returns:
        Bool tensors of shape [vocab_size], keyed "newline" (the token contains a newline), "sentence_end" (it ends with
        . ? or !), "leading_space" and "trailing_space" (it starts / ends with whitespace).
    """
    pieces = tokenizer.batch_decode([[token_id] for token_id in range(len(tokenizer))])
    return {
        "newline": torch.tensor(["\n" in piece for piece in pieces]),
        "sentence_end": torch.tensor([piece.rstrip(" ").endswith((".", "?", "!")) for piece in pieces]),
        "leading_space": torch.tensor([piece[:1].isspace() for piece in pieces]),
        "trailing_space": torch.tensor([piece[-1:].isspace() for piece in pieces]),
    }


def segment_tokens(
    token_ids: Tensor, segmentable: Tensor, tables: dict[str, Tensor], min_tokens: int, max_tokens: int
) -> Tensor:
    """Number the sentences / lines ("segments") of one rollout.

    A token ends a segment if it contains a newline, or if it ends a sentence (. ? !) and whitespace follows, so a
    decimal point inside a number does not split it. Segments shorter than `min_tokens` are merged into the following
    one; segments longer than `max_tokens` are split.

    The policy worker and the driver both call this with the same arguments, which is what keeps their segment numbers
    identical.

    Args:
        token_ids: Token ids of the rollout, shape [seq_len].
        segmentable: Bool tensor of shape [seq_len], True on the tokens to segment.
        tables: Output of build_boundary_tables, on the same device as `token_ids`.
        min_tokens: Shortest segment that is kept on its own.
        max_tokens: Longest allowed segment.

    Returns:
        Long tensor of shape [seq_len]: the segment number (1..n, in order) of every segmented token, 0 elsewhere.
    """
    num_tokens = token_ids.shape[0]
    positions = torch.arange(num_tokens, device=token_ids.device)
    next_leading_space = torch.zeros_like(segmentable)
    next_leading_space[:-1] = tables["leading_space"][token_ids[1:]]
    ends = tables["newline"][token_ids] | (
        tables["sentence_end"][token_ids] & (tables["trailing_space"][token_ids] | next_leading_space)
    )
    previous_segmentable = torch.zeros_like(segmentable)
    previous_segmentable[1:] = segmentable[:-1]
    previous_ends = torch.zeros_like(segmentable)
    previous_ends[1:] = ends[:-1]
    starts = segmentable & (previous_ends | ~previous_segmentable)

    # Merge a short segment into the next one by dropping the next one's start (never across a non-segmented gap).
    segments = torch.cumsum(starts.long(), 0) * segmentable
    lengths = torch.bincount(segments, minlength=int(segments.max()) + 1)
    follows_short = torch.zeros_like(segmentable)
    follows_short[1:] = (lengths[segments[:-1]] < min_tokens) & segmentable[:-1]
    starts = starts & ~(follows_short & previous_segmentable)

    # Split long segments.
    last_start = torch.cummax(torch.where(starts, positions, torch.zeros_like(positions)), 0).values
    starts = starts | (segmentable & ((positions - last_start) % max_tokens == 0))
    return torch.cumsum(starts.long(), 0) * segmentable


# ========================= Matching (policy worker) ========================= #
def match_segments(vectors: Tensor, window: int) -> tuple[Tensor, Tensor]:
    """For each segment of one rollout, find the most similar earlier segment.

    Similarity is the cosine after subtracting the rollout's mean vector (hidden states share a dominant direction that
    would otherwise make every pair look alike). Only the previous `window` segments are searched, so a long rollout
    does not look more repetitive than a short one just because it has more candidates, and the direct neighbour is
    skipped.

    Args:
        vectors: Mean hidden state of every segment, in order, shape [num_segments, hidden].
        window: Number of earlier segments searched.

    Returns:
        (similarity, match), both of shape [num_segments]: the cosine to the best earlier segment (0 where there is no
        candidate) and the 1-based number of that segment (0 for none).
    """
    unit = torch.nn.functional.normalize(vectors - vectors.mean(0), dim=-1)
    num_segments = unit.shape[0]
    best = unit.new_full((num_segments,), -2.0)
    match = torch.zeros(num_segments, dtype=torch.long, device=unit.device)
    for lag in range(2, min(window, num_segments - 1) + 1):  # one lag at a time: O(num_segments * hidden) memory
        similarity = (unit[lag:] * unit[:-lag]).sum(-1)
        better = similarity > best[lag:]
        best[lag:] = torch.where(better, similarity, best[lag:])
        match[lag:] = torch.where(better, torch.arange(1, num_segments - lag + 1, device=unit.device), match[lag:])
    return torch.where(match > 0, best, torch.zeros_like(best)), match


# ========================= Onset (driver) ========================= #
def calibrate_bar(clean_similarities: Tensor, quantile: float) -> float | None:
    """Similarity that a normal segment rarely reaches: a high quantile over the clean rollouts of this step.

    Args:
        clean_similarities: Similarities of the clean rollouts' segments that had a full window of candidates.
        quantile: Fraction of those segments that must stay below the bar.

    Returns:
        The bar, or None when there are too few values for a stable quantile.
    """
    if clean_similarities.numel() < 20 / (1.0 - quantile):
        return None
    rank = max(1, math.ceil(quantile * clean_similarities.numel()))
    return float(torch.kthvalue(clean_similarities.float(), rank).values)


def find_onset(similarity: Tensor, v_segment: int, first_segment: int, bar: float, hit_score: float) -> int:
    """Walk back from the verbatim start and return the segment where the re-saying begins.

    The walk keeps a running score: `hit_score` for a segment that re-says an earlier one (similarity >= bar), -1 for
    any other. The onset is the segment where that score peaks, so a single new sentence does not end the stretch but a
    run of new content does.

    Args:
        similarity: One rollout's per-segment similarity; index k - 1 belongs to segment k.
        v_segment: Number of the first segment at or after the verbatim start (one past the last candidate).
        first_segment: Number of the first candidate segment (the first one of the message that holds the loop).
        bar: Output of calibrate_bar.
        hit_score: Score added for a re-said segment.

    Returns:
        The onset segment; `v_segment` means the loop started verbatim.
    """
    if v_segment <= first_segment:
        return v_segment
    is_hit = similarity[first_segment - 1 : v_segment - 1] >= bar
    scores = torch.where(is_hit, float(hit_score), -1.0).double()
    # walk_scores[k]: running score of the backward walk when it has reached segment first_segment + k
    walk_scores = scores.flip(0).cumsum(0).flip(0)
    best = walk_scores.max()
    if best <= 0:
        return v_segment
    # Of equal peaks keep the one closest to the verbatim start (the later onset).
    return first_segment + int(torch.nonzero(walk_scores == best)[-1])


def group_repeats(similarity: Tensor, match: Tensor, onset_segment: int, v_segment: int, bar: float) -> list[list[int]]:
    """Chain every re-said segment to the segment it re-says.

    Args:
        similarity: One rollout's per-segment similarity; index k - 1 belongs to segment k.
        match: One rollout's per-segment match (1-based segment number, 0 for none).
        onset_segment: Output of find_onset.
        v_segment: Number of the first segment at or after the verbatim start.
        bar: Output of calibrate_bar.

    Returns:
        One list of segment numbers per statement that is said again between the onset and the verbatim start, in order
        of appearance; the first number is the original statement.
    """
    is_hit = (similarity[: v_segment - 1] >= bar).tolist()
    matched = match[: v_segment - 1].tolist()
    root = list(range(v_segment))  # indexed by segment number; a match is always an earlier segment
    for segment in range(1, v_segment):
        if is_hit[segment - 1] and matched[segment - 1] > 0:
            root[segment] = root[matched[segment - 1]]
    groups: dict[int, list[int]] = {}
    for segment in range(1, v_segment):
        groups.setdefault(root[segment], []).append(segment)
    return [members for members in groups.values() if len(members) > 1 and members[-1] >= onset_segment]


def longest_run(mask: Tensor, merge_gap: int) -> tuple[int, int] | None:
    """Find the longest run of marked tokens; runs separated by at most `merge_gap` tokens count as one.

    Args:
        mask: Bool tensor with one value per token.
        merge_gap: Largest distance between two marked tokens of the same run.

    Returns:
        Start and end (exclusive) of the longest run, or None when nothing is marked.
    """
    marked = torch.nonzero(mask).squeeze(-1)
    if marked.numel() == 0:
        return None
    breaks = torch.nonzero(marked[1:] - marked[:-1] > merge_gap).squeeze(-1)
    starts = torch.cat([marked[:1], marked[breaks + 1]])
    ends = torch.cat([marked[breaks], marked[-1:]]) + 1
    longest = int(torch.argmax(ends - starts))  # argmax returns the first maximum: ties keep the earlier run
    return int(starts[longest]), int(ends[longest])


def loop_anchor(message_log: list[dict[str, Any]], n_gram_size: int) -> tuple[int, int, int] | None:
    """Locate the verbatim start of one rollout.

    Args:
        message_log: Message log of the rollout.
        n_gram_size: N-gram size of the repetition penalty; closer runs of repeated text count as one.

    Returns:
        (message index, offset of that message in the rollout's flat token sequence, verbatim start inside the message)
        for the message with the longest run of repeated text; None when no message carries a loop_onset_mask.
    """
    best: tuple[int, int, int, int] | None = None  # message index, offset, run start, run length
    offset = 0
    for index, message in enumerate(message_log):
        if "loop_onset_mask" in message:
            run = longest_run(message["loop_onset_mask"], n_gram_size)
            if run is not None and (best is None or run[1] - run[0] > best[3]):
                best = (index, offset, run[0], run[1] - run[0])
        offset += len(message["token_ids"])
    return None if best is None else best[:3]


def segment_stops(
    message_logs: list[list[dict[str, Any]]], input_lengths: Tensor, n_gram_size: int
) -> tuple[Tensor, list[tuple[int, int, int] | None]]:
    """Decide per rollout where segmentation stops: at the verbatim start of a looping rollout, else at its end.

    The verbatim copies add nothing to the search for the semantic onset, they would dominate the rollout's mean vector
    and they can be thousands of segments.

    Args:
        message_logs: Message logs of the batch.
        input_lengths: Number of tokens of every rollout, shape [batch_size].
        n_gram_size: N-gram size of the repetition penalty.

    Returns:
        The stop index of every rollout in its flat token sequence (long tensor of shape [batch_size]) and the output of
        loop_anchor for every rollout.
    """
    anchors = [loop_anchor(message_log, n_gram_size) for message_log in message_logs]
    stops = [
        length if anchor is None else anchor[1] + anchor[2] for anchor, length in zip(anchors, input_lengths.tolist())
    ]
    return torch.tensor(stops, dtype=torch.long), anchors


def detect_semantic_onsets(
    repeated_batch: Mapping[str, Any],
    train_data: Mapping[str, Any],
    segment_stop: Tensor,
    anchors: list[tuple[int, int, int] | None],
    policy_logprob_output: Mapping[str, Any],
    tables: dict[str, Tensor],
    settings: SemanticOnsetConfig,
    previous_bar: float | None,
    tokenizer: PreTrainedTokenizerBase,
) -> float | None:
    """Run annotate_semantic_onsets on the training loop's batch structures.

    Args:
        repeated_batch: Rollout batch with "message_log" and "truncated"; its message logs are annotated in place.
        train_data: Flat training data with "input_ids", "token_mask" and "input_lengths".
        segment_stop: Output of segment_stops, as passed to the policy's logprob pass.
        anchors: Output of segment_stops.
        policy_logprob_output: Output of policy.get_logprobs with a segment_probe.
        tables: Output of build_boundary_tables.
        settings: The semantic_onset config block.
        previous_bar: The bar returned for an earlier step, or None.
        tokenizer: Tokenizer of the policy.

    Returns:
        The bar used this step, to pass as `previous_bar` in the next step (None if there is none yet).
    """
    truncated = repeated_batch["truncated"]
    return annotate_semantic_onsets(
        message_logs=repeated_batch["message_log"],
        input_ids=train_data["input_ids"],
        token_mask=train_data["token_mask"],
        input_lengths=train_data["input_lengths"],
        segment_stop=segment_stop,
        anchors=anchors,
        similarity=policy_logprob_output["segment_similarity"],
        match=policy_logprob_output["segment_match"],
        truncated=truncated.tolist() if isinstance(truncated, torch.Tensor) else truncated,
        tables=tables,
        settings=settings,
        previous_bar=previous_bar,
        tokenizer=tokenizer,
    )


def annotate_semantic_onsets(
    message_logs: list[list[dict[str, Any]]],
    input_ids: Tensor,
    token_mask: Tensor,
    input_lengths: Tensor,
    segment_stop: Tensor,
    anchors: list[tuple[int, int, int] | None],
    similarity: Tensor,
    match: Tensor,
    truncated: Sequence[bool],
    tables: dict[str, Tensor],
    settings: SemanticOnsetConfig,
    previous_bar: float | None,
    tokenizer: PreTrainedTokenizerBase,
) -> float | None:
    """Find the semantic onset of every looping rollout and record it on the message that holds the loop.

    Sets on that message:

    - "semantic_loop_onset": token index inside the message where the re-saying begins (the verbatim start when the loop
      started verbatim).
    - "semantic_loop_repeats": one list per repeated statement with its (start, end) token spans in the rollout's flat
      token sequence, the original statement first.
    - "loop_onset_mask": extended back from the verbatim start to the onset, when `settings["extend_penalty"]` is true.

    Also prints a one-line summary of the step and what was found in the first looping rollouts.

    Args:
        message_logs: Message logs of the batch; annotated in place.
        input_ids: Flat token ids of the batch, shape [batch_size, seq_len].
        token_mask: Flat mask of the generated tokens, shape [batch_size, seq_len].
        input_lengths: Number of tokens of every rollout, shape [batch_size].
        segment_stop: Output of segment_stops, shape [batch_size].
        anchors: Output of segment_stops, one entry per rollout.
        similarity: Per-segment similarity returned by the policy's logprob pass, shape [batch_size, max_segments].
        match: Per-segment match returned by the policy's logprob pass, shape [batch_size, max_segments].
        truncated: Per rollout, whether it was cut off at the maximum sequence length.
        tables: Output of build_boundary_tables.
        settings: The semantic_onset config block.
        previous_bar: The bar of an earlier step, used when this step has too few clean segments.
        tokenizer: Tokenizer of the policy, to print what was found.

    Returns:
        The bar used this step; None if there is none yet, in which case nothing was annotated.
    """
    window, hit_score = settings["match_window"], settings["hit_score"]
    # A rollout is clean when the N-gram detector did not flag it and it was not truncated (a truncated rollout may
    # hide a loop that never turned verbatim).
    clean_rows = [row for row, anchor in enumerate(anchors) if anchor is None and not truncated[row]]
    # Columns from `window` on had a full window of candidates; padding columns have match 0.
    clean_similarities = torch.cat(
        [similarity[row, window:][match[row, window:] > 0] for row in clean_rows] + [similarity.new_zeros(0)]
    )
    bar = calibrate_bar(clean_similarities, settings["quantile"])
    bar_source = f"from {clean_similarities.numel()} clean segments"
    if bar is None:
        bar = previous_bar
        bar_source = f"kept from an earlier step, this step has only {clean_similarities.numel()} clean segments"
    if bar is None:
        print(
            f"Semantic loop onset: no bar yet ({clean_similarities.numel()} clean segments with a full window of "
            f"{window}, {math.ceil(20 / (1.0 - settings['quantile']))} needed); nothing annotated this step",
            flush=True,
        )
        return None

    segment_leads, token_leads, examples = [], [], []
    for row, anchor in enumerate(anchors):
        if anchor is None:
            continue
        message_index, message_offset, v_local = anchor
        length, stop = int(input_lengths[row]), int(segment_stop[row])
        positions = torch.arange(length)
        segments = segment_tokens(
            input_ids[row, :length],
            token_mask[row, :length].bool() & (positions < stop),
            tables,
            settings["min_segment_tokens"],
            settings["max_segment_tokens"],
        )
        v_segment = int(segments.max()) + 1
        in_message = segments[message_offset:stop]
        # The walk stays inside the message that holds the loop.
        first_segment = int(in_message[in_message > 0].min()) if bool((in_message > 0).any()) else v_segment
        onset_segment = find_onset(similarity[row], v_segment, first_segment, bar, hit_score)
        first_token = torch.full((v_segment,), length).scatter_reduce(0, segments, positions, reduce="amin")
        last_token = torch.zeros(v_segment, dtype=torch.long).scatter_reduce(0, segments, positions, reduce="amax")
        onset_flat = stop if onset_segment == v_segment else int(first_token[onset_segment])
        groups = group_repeats(similarity[row], match[row], onset_segment, v_segment, bar)
        repeats = [[(int(first_token[k]), int(last_token[k]) + 1) for k in members] for members in groups]

        message = message_logs[row][message_index]
        if settings["extend_penalty"]:
            # A new tensor instead of an in-place write: the mask may be shared with the rollout buffer.
            onset_mask = message["loop_onset_mask"].clone()
            onset_mask[onset_flat - message_offset : v_local] = True
            message["loop_onset_mask"] = onset_mask
        message["semantic_loop_onset"] = onset_flat - message_offset
        message["semantic_loop_repeats"] = repeats

        segment_leads.append(v_segment - onset_segment)
        token_leads.append(stop - onset_flat)
        if len(examples) < 2:
            onset_span = (
                (onset_flat, int(last_token[onset_segment]) + 1)
                if onset_segment < v_segment
                else (onset_flat, onset_flat)
            )
            examples.append((row, message_index, onset_span, stop, repeats))

    # The same walk from the end of the clean rollouts: it should find next to nothing. If it reaches as far back as
    # in the looping rollouts, the similarity does not separate re-said segments from normal ones.
    clean_leads = []
    for row in clean_rows:
        scored = torch.nonzero(match[row] > 0)
        if scored.numel() > 0:
            num_segments = int(scored[-1]) + 1
            clean_leads.append(num_segments + 1 - find_onset(similarity[row], num_segments + 1, 1, bar, hit_score))

    summary = f"Semantic loop onset: bar {bar:.3f} ({bar_source}); {len(segment_leads)} looping rollouts"
    if segment_leads:
        summary += (
            f", {sum(lead > 0 for lead in segment_leads)} with an onset before the verbatim start, "
            f"median lead {statistics.median(segment_leads):g} segments / {statistics.median(token_leads):g} tokens"
        )
    if clean_leads:
        summary += f"; same walk on {len(clean_leads)} clean rollouts: mean {statistics.mean(clean_leads):.2f} segments"
    print(summary, flush=True)
    for row, message_index, onset_span, stop, repeats in examples:
        print(
            f"  rollout {row}, message {message_index}: verbatim start at flat token {stop}, "
            f"semantic onset at flat token {onset_span[0]} ({len(repeats)} repeated statements)",
            flush=True,
        )
        if onset_span[1] > onset_span[0]:
            onset_text = tokenizer.decode(input_ids[row, onset_span[0] : onset_span[1]])
            print(f"    onset sentence: {onset_text[:160]!r}", flush=True)
            for spans in repeats[:3]:
                texts = [repr(tokenizer.decode(input_ids[row, start:end])[:160]) for start, end in spans[:2]]
                print(f"    said {len(spans)} times: " + " | ".join(texts), flush=True)
    return bar
