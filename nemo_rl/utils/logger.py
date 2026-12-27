import atexit
from collections import deque
import glob
import io
import json
import logging
import os
import re
import socket
import subprocess
import tempfile
import threading
import time
import weakref
from abc import ABC, abstractmethod
from typing import Any, Callable, Mapping, NotRequired, Optional, TypedDict

import mlflow
import numpy as np
import ray
import requests
import swanlab
import torch
import wandb
from matplotlib import pyplot as plt
from prometheus_client.parser import text_string_to_metric_families
from prometheus_client.samples import Sample
from rich.box import ROUNDED
from rich.console import Console
from rich.logging import RichHandler
from rich.panel import Panel
from tensorboard.compat.proto import event_pb2
from tensorboard.summary.writer.event_file_writer import _global_uid
from tensorboard.summary.writer.record_writer import RecordWriter
from torch.utils.tensorboard._utils import figure_to_image
from torch.utils.tensorboard.summary import histogram_raw, hparams, image, scalar

from nemo_rl.data.interfaces import LLMMessageLogType
from nemo_rl.distributed.batched_data_dict import BatchedDataDict

# Flag to track if rich logging has been configured
_rich_logging_configured = False


class WandbConfig(TypedDict):
    project: NotRequired[str]
    name: NotRequired[str]
    entity: NotRequired[str]


class SwanlabConfig(TypedDict):
    project: NotRequired[str]
    name: NotRequired[str]


class TensorboardConfig(TypedDict):
    log_dir: NotRequired[str]


class MLflowConfig(TypedDict):
    experiment_name: NotRequired[str | None]
    run_id: NotRequired[str | None]
    run_name: NotRequired[str | None]
    tracking_uri: NotRequired[str | None]
    artifact_location: NotRequired[str | None]


class GPUMonitoringConfig(TypedDict):
    collection_interval: int | float
    flush_interval: int | float


class LoggerConfig(TypedDict):
    log_dir: str
    wandb_enabled: bool
    swanlab_enabled: bool
    tensorboard_enabled: bool
    mlflow_enabled: bool
    wandb: WandbConfig
    tensorboard: NotRequired[TensorboardConfig]
    swanlab: NotRequired[SwanlabConfig]
    mlflow: NotRequired[MLflowConfig]
    monitor_gpus: bool
    gpu_monitoring: GPUMonitoringConfig
    num_val_samples_to_print: NotRequired[int]


class LoggerInterface(ABC):
    """Abstract base class for logger backends."""

    @abstractmethod
    def log_metrics(
        self,
        metrics: dict[str, Any],
        step: int,
        prefix: Optional[str] = "",
        step_metric: Optional[str] = None,
        step_finished: bool = False,
    ) -> None:
        """Log a dictionary of metrics."""
        pass

    @abstractmethod
    def log_hyperparams(self, params: Mapping[str, Any]) -> None:
        """Log dictionary of hyperparameters."""
        pass

    @abstractmethod
    def log_histogram(self, histogram: list[Any], step: int, name: str) -> None:
        """Log histogram metrics."""
        pass

    @abstractmethod
    def log_plot(self, figure: plt.Figure, step: int, name: str) -> None:
        """Log a matplotlib figure."""
        pass

    def flush(self) -> None:
        """Flush any buffered telemetry to backing storage."""
        return

    def close(self) -> None:
        """Flush and release resources held by the logger backend."""
        return


def _serialize_events_to_tfrecords(events: list[event_pb2.Event]) -> bytes:
    """Serialize Event protocol buffers into framed TensorBoard TFRecord bytes in memory."""
    buf = io.BytesIO()
    rec_writer = RecordWriter(buf)
    for event in events:
        rec_writer.write(event.SerializeToString())
    return buf.getvalue()


def _make_tfevents_header_bytes() -> bytes:
    """Build the standard initial brain.Event:2 TFRecord header for a new .tfevents segment."""
    header_event = event_pb2.Event(
        wall_time=time.time(),
        file_version="brain.Event:2",
        source_metadata=event_pb2.SourceMetadata(writer="tensorboard.summary.writer.event_file_writer"),
    )
    return _serialize_events_to_tfrecords([header_event])


def _revalidate_and_makedirs(target_dir: str) -> None:
    """Revalidate ancestor directory caches on shared/FUSE mounts and ensure target_dir exists."""
    abs_dir = os.path.abspath(target_dir)
    ancestors: list[str] = []
    cur = abs_dir
    while True:
        ancestors.append(cur)
        parent = os.path.dirname(cur)
        if parent == cur:
            break
        cur = parent
    # Walk down the nearest 4 directory levels (e.g. EXP_DIR -> logs -> exp_xxx -> tensorboard)
    # to force kernel VFS/NFS/FUSE dcache revalidation before mkdir.
    for anc in reversed(ancestors[:4]):
        try:
            os.listdir(anc)
        except OSError:
            pass
    os.makedirs(abs_dir, exist_ok=True)


def _compute_sibling_recovery_dir(primary_dir: str) -> Optional[str]:
    """Compute a sibling recovery directory outside a potentially wedged exp_{xxx} dentry."""
    abs_primary = os.path.abspath(primary_dir)
    ts = int(time.time())

    # Standard layout: <EXP_DIR>/logs/exp_XXX/tensorboard (or .../tensorboard/<hparams_ts>)
    parent = os.path.dirname(abs_primary)
    base = os.path.basename(abs_primary)
    if base == "tensorboard":
        exp_name = os.path.basename(parent)
        logs_root = os.path.dirname(parent)
        if logs_root and logs_root != parent:
            return os.path.join(logs_root, f"{exp_name}_recovered_{ts}", "tensorboard")

    grandparent = os.path.dirname(parent)
    if os.path.basename(parent) == "tensorboard" and grandparent and grandparent != parent:
        exp_name = os.path.basename(grandparent)
        logs_root = os.path.dirname(grandparent)
        if logs_root and logs_root != grandparent:
            return os.path.join(logs_root, f"{exp_name}_recovered_{ts}", "tensorboard", base)

    if parent and parent != abs_primary:
        return os.path.join(parent, f"{base}_recovered_{ts}")
    return None


class _ResilientEventFileWriter:
    """Persistent-FD, self-healing TFRecord writer for TensorBoard Event protos.

    Avoids both EventFileWriter._AsyncWriterThread (which permanently latches its first exception and terminates)
    and tensorboard's tensorflow_stub GFile (which re-opens the .tfevents file with mode 'ab' on every metric).
    """

    DEFAULT_MAX_PENDING_BYTES = 64 * 1024 * 1024  # 64 MB (~2,500 full GRPO steps of TFRecords)
    DEFAULT_RETRY_DELAYS_S: tuple[float, ...] = (0.05, 0.2, 0.5)

    def __init__(
        self,
        log_dir: str,
        filename_suffix: str = "",
        *,
        max_pending_bytes: int = DEFAULT_MAX_PENDING_BYTES,
        retry_delays_s: tuple[float, ...] = DEFAULT_RETRY_DELAYS_S,
        register_atexit: bool = True,
    ) -> None:
        self._primary_log_dir = str(log_dir)
        self._active_log_dir = self._primary_log_dir
        self._filename_suffix = filename_suffix
        self._max_pending_bytes = max_pending_bytes
        self._retry_delays_s = retry_delays_s
        self._owner_pid = os.getpid()
        self._lock = threading.Lock()
        self._fh: Optional[io.BufferedWriter] = None
        self._current_file_path: Optional[str] = None
        self._pending_chunks: deque[bytes] = deque()
        self._pending_bytes = 0
        self._closed = False
        self._had_failure_since_last_success = False

        with self._lock:
            try:
                self._open_new_segment_locked(self._active_log_dir)
            except OSError as e:
                self._had_failure_since_last_success = True
                print(
                    f"Warning: Initial TensorBoard event file open at '{self._active_log_dir}' failed ({e}); "
                    "will retry automatically on subsequent metric writes."
                )

        if register_atexit:
            self_ref = weakref.ref(self)

            def _atexit_close() -> None:
                writer = self_ref()
                if writer is not None:
                    writer.close()

            atexit.register(_atexit_close)

    @property
    def active_log_dir(self) -> str:
        return self._active_log_dir

    def get_logdir(self) -> str:
        return self._active_log_dir

    def _discard_handle_locked(self) -> None:
        fh = self._fh
        self._fh = None
        self._current_file_path = None
        if fh is not None and os.getpid() == self._owner_pid:
            try:
                fh.close()
            except OSError:
                pass

    def _open_new_segment_locked(self, target_dir: str) -> None:
        self._discard_handle_locked()
        _revalidate_and_makedirs(target_dir)
        file_path = (
            os.path.join(
                target_dir,
                f"events.out.tfevents.{int(time.time()):010d}.{socket.gethostname()}.{os.getpid()}.{_global_uid.get()}",
            )
            + self._filename_suffix
        )
        raw_fh = io.open(file_path, "wb", buffering=262144)
        try:
            raw_fh.write(_make_tfevents_header_bytes())
            raw_fh.flush()
        except Exception:
            try:
                raw_fh.close()
            except OSError:
                pass
            raise
        self._fh = raw_fh
        self._current_file_path = file_path
        self._active_log_dir = target_dir

    def _enqueue_pending_locked(self, chunk: bytes) -> None:
        if not chunk:
            return
        # If a single chunk exceeds max_pending_bytes, keep at least that chunk if possible, else drop oldest first.
        while self._pending_chunks and (self._pending_bytes + len(chunk) > self._max_pending_bytes):
            dropped = self._pending_chunks.popleft()
            self._pending_bytes -= len(dropped)
            print(
                f"Warning: TensorBoard in-memory fallback buffer exceeded {self._max_pending_bytes} bytes; "
                f"dropped oldest {len(dropped)}-byte chunk."
            )
        self._pending_chunks.append(chunk)
        self._pending_bytes += len(chunk)

    def _write_all_pending_to_current_handle_locked(self) -> None:
        assert self._fh is not None
        while self._pending_chunks:
            head = self._pending_chunks[0]
            self._fh.write(head)
            self._pending_chunks.popleft()
            self._pending_bytes -= len(head)
        self._fh.flush()

    def _recover_and_drain_locked(self) -> Optional[OSError]:
        """Attempt Tier 1 (recreate/reopen in active/primary dir) and Tier 2 (sibling dir fallback) to drain queue."""
        last_err: Optional[OSError] = None

        # Tier 1: Revalidate parent dcache, recreate target directory if vanished, and open a new .tfevents segment.
        candidate_dirs: list[str] = [self._active_log_dir]
        if self._primary_log_dir != self._active_log_dir:
            candidate_dirs.insert(0, self._primary_log_dir)

        for target_dir in candidate_dirs:
            for attempt, delay_s in enumerate((0.0, *self._retry_delays_s)):
                if attempt > 0 and delay_s > 0:
                    time.sleep(delay_s)
                try:
                    self._open_new_segment_locked(target_dir)
                    self._write_all_pending_to_current_handle_locked()
                    return None
                except OSError as e:
                    last_err = e
                    self._discard_handle_locked()

        # Tier 2: Active/primary exp_{xxx} dentry may be wedged with EIO while parent logs/ is healthy.
        sibling_dir = _compute_sibling_recovery_dir(self._primary_log_dir)
        if sibling_dir is not None and sibling_dir != self._active_log_dir:
            try:
                self._open_new_segment_locked(sibling_dir)
                self._write_all_pending_to_current_handle_locked()
                print(
                    f"Warning: Primary TensorBoard directory '{self._primary_log_dir}' failed ({last_err}); "
                    f"recovered into sibling directory '{sibling_dir}'."
                )
                return None
            except OSError as e:
                last_err = e
                self._discard_handle_locked()

        return last_err

    def write_events(self, events: list[event_pb2.Event]) -> None:
        """Serialize events and write/flush them atomically with self-healing recovery on OSError."""
        if not events or os.getpid() != self._owner_pid:
            return

        chunk = _serialize_events_to_tfrecords(events)
        with self._lock:
            if self._closed:
                return

            # Fast path: write directly when a healthy handle is open and no prior chunks are queued.
            if self._fh is not None and not self._pending_chunks:
                try:
                    self._fh.write(chunk)
                    self._fh.flush()
                    if self._had_failure_since_last_success:
                        print(f"[INFO] TensorBoard logging healthy at '{self._current_file_path}'.")
                        self._had_failure_since_last_success = False
                    return
                except OSError:
                    self._discard_handle_locked()

            # Slow/recovery path: queue chunk and drain everything through Tier 1 / Tier 2 recovery.
            queued_before = len(self._pending_chunks)
            self._enqueue_pending_locked(chunk)
            err = self._recover_and_drain_locked()
            if err is None:
                if self._had_failure_since_last_success or queued_before > 0:
                    print(
                        f"[INFO] TensorBoard writer recovered at '{self._current_file_path}' "
                        f"(flushed {queued_before + 1} chunk(s))."
                    )
                self._had_failure_since_last_success = False
            else:
                self._had_failure_since_last_success = True
                print(
                    f"Warning: TensorBoard disk write failed ({err}); buffered {len(self._pending_chunks)} chunk(s) "
                    f"({self._pending_bytes} bytes) in memory for retry."
                )

    def flush(self) -> None:
        """Flush buffered events and attempt to drain any pending in-memory chunks."""
        if os.getpid() != self._owner_pid:
            return
        with self._lock:
            if self._closed:
                return
            if self._pending_chunks:
                err = self._recover_and_drain_locked()
                if err is None:
                    self._had_failure_since_last_success = False
                return
            if self._fh is not None:
                try:
                    self._fh.flush()
                except OSError:
                    self._discard_handle_locked()

    def _dump_emergency_tmp_locked(self) -> None:
        """Last-resort dump of buffered TFRecord chunks to /tmp if shared storage remains dead at shutdown."""
        if not self._pending_chunks:
            return
        try:
            emergency_dir = tempfile.mkdtemp(prefix=f"tensorboard_emergency_pid{os.getpid()}_")
            emergency_path = (
                os.path.join(
                    emergency_dir,
                    f"events.out.tfevents.{int(time.time()):010d}.{socket.gethostname()}.{os.getpid()}.{_global_uid.get()}",
                )
                + self._filename_suffix
            )
            with io.open(emergency_path, "wb") as fh:
                fh.write(_make_tfevents_header_bytes())
                while self._pending_chunks:
                    head = self._pending_chunks.popleft()
                    self._pending_bytes -= len(head)
                    fh.write(head)
                fh.flush()
            print(
                f"Warning: Shared TensorBoard directory '{self._primary_log_dir}' remained unreachable at shutdown; "
                f"saved complete emergency TensorBoard event file to '{emergency_path}'."
            )
        except Exception as e:
            print(f"Warning: Failed to write emergency TensorBoard backup to /tmp: {e}")

    def close(self) -> None:
        """Flush any pending chunks (or dump to /tmp if mount is unreachable) and close the file handle."""
        if os.getpid() != self._owner_pid:
            # Never touch or flush the parent's BufferedWriter from a forked child process.
            self._fh = None
            self._closed = True
            return

        with self._lock:
            if self._closed:
                return
            if self._pending_chunks:
                err = self._recover_and_drain_locked()
                if err is not None and self._pending_chunks:
                    self._dump_emergency_tmp_locked()
            if self._fh is not None:
                try:
                    self._fh.flush()
                except OSError:
                    pass
                self._discard_handle_locked()
            self._closed = True


class TensorboardLogger(LoggerInterface):
    """Tensorboard logger backend."""

    def __init__(self, cfg: TensorboardConfig, log_dir: Optional[str] = None):
        resolved_log_dir = log_dir or (cfg.get("log_dir") if isinstance(cfg, Mapping) else None)
        if not resolved_log_dir:
            current_time = time.strftime("%b%d_%H-%M-%S")
            resolved_log_dir = os.path.join("runs", f"{current_time}_{socket.gethostname()}")
        self.log_dir = str(resolved_log_dir)
        self._writer = _ResilientEventFileWriter(self.log_dir)
        self.writer = self._writer
        print(f"Initialized TensorboardLogger at {self.log_dir}")

    @staticmethod
    def _coerce_to_scalar(value: Any) -> int | float | bool | None:
        """Coerce a value to a numeric Python scalar for TensorBoard scalar logging.

        Returns the coerced value, or None if it cannot be converted to a numeric scalar.
        """
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            return value
        if isinstance(value, (np.floating, np.integer, np.bool_)):
            return value.item()
        if isinstance(value, np.ndarray) and (value.ndim == 0 or value.size == 1):
            if np.issubdtype(value.dtype, np.number) or value.dtype == np.bool_:
                return value.reshape(()).item()
            return None
        if isinstance(value, torch.Tensor) and (value.ndim == 0 or value.numel() == 1):
            if value.is_complex():
                return None
            return value.detach().cpu().reshape(()).item()
        # str, dict, list, complex, multi-element arrays/tensors, or incompatible types
        return None

    def log_metrics(
        self,
        metrics: dict[str, Any],
        step: int,
        prefix: Optional[str] = "",
        step_metric: Optional[str] = None,  # ignored in TensorBoard
        step_finished: bool = False,
    ) -> None:
        """Log metrics to Tensorboard.

        Args:
            metrics: Dict of metrics to log
            step: Global step value
            prefix: Optional prefix for metric names
            step_metric: Optional step metric name (ignored in TensorBoard)
            step_finished: Whether this call completes the step's metric logging
        """
        events: list[event_pb2.Event] = []
        wall_time = time.time()
        step_int = int(step)

        for name, value in metrics.items():
            if prefix:
                name = f"{prefix}/{name}"

            if isinstance(value, dict) and all(
                key in value for key in ["min", "max", "num", "sum", "sum_squares", "bins", "counts"]
            ):
                try:
                    bins = [float(b) for b in value["bins"]]
                    counts = [float(c) for c in value["counts"]]
                    bucket_limits = [] if (not bins and not counts) else bins[1:]
                    if len(bucket_limits) != len(counts):
                        raise ValueError(
                            f"len(bucket_limits) ({len(bucket_limits)}) != len(bucket_counts) ({len(counts)})"
                        )
                    summary_proto = histogram_raw(
                        name,
                        min=float(value["min"]),
                        max=float(value["max"]),
                        num=int(value["num"]),
                        sum=float(value["sum"]),
                        sum_squares=float(value["sum_squares"]),
                        bucket_limits=bucket_limits,
                        bucket_counts=counts,
                    )
                    events.append(event_pb2.Event(wall_time=wall_time, step=step_int, summary=summary_proto))
                except Exception as e:
                    print(f"Warning: Failed to log histogram '{name}' to TensorBoard: {e}")
                continue

            scalar_val = self._coerce_to_scalar(value)
            if scalar_val is None:
                print(
                    f"Warning: Skipping metric '{name}' for TensorBoard logging "
                    f"(unsupported type: {type(value).__name__})"
                )
                continue

            try:
                summary_proto = scalar(name, scalar_val)
                events.append(event_pb2.Event(wall_time=wall_time, step=step_int, summary=summary_proto))
            except Exception as e:
                print(f"Warning: Failed to log metric '{name}' to TensorBoard: {e}")
                continue

        if events:
            self._writer.write_events(events)
        elif step_finished:
            self._writer.flush()

    def log_histogram(self, histogram: list[Any], step: int, name: str) -> None:
        """Log histogram metrics to Tensorboard."""
        return

    @staticmethod
    def _sanitize_hparam_value(value: Any) -> int | float | bool | str | None:
        """Coerce flattened config leaf values into types accepted by TensorBoard HParams."""
        if value is None or isinstance(value, (bool, int, float, str)):
            return value
        if isinstance(value, (np.floating, np.integer, np.bool_)):
            return value.item()
        if isinstance(value, torch.Tensor) and value.numel() == 1 and not value.is_complex():
            return value.detach().cpu().reshape(()).item()
        return str(value)

    def log_hyperparams(self, params: Mapping[str, Any]) -> None:
        """Log hyperparameters to Tensorboard.

        Args:
            params: Dictionary of hyperparameters to log
        """
        try:
            flattened = {k: self._sanitize_hparam_value(v) for k, v in flatten_dict(params).items()}
            exp, ssi, sei = hparams(flattened, {})
            wall_time = time.time()
            hp_events = [
                event_pb2.Event(wall_time=wall_time, summary=exp),
                event_pb2.Event(wall_time=wall_time, summary=ssi),
                event_pb2.Event(wall_time=wall_time, summary=sei),
            ]
            hp_dir = os.path.join(self._writer.active_log_dir, str(wall_time))
            hp_writer = _ResilientEventFileWriter(hp_dir, register_atexit=False)
            try:
                hp_writer.write_events(hp_events)
            finally:
                hp_writer.close()
        except Exception as e:
            print(f"Warning: Failed to log hyperparameters to TensorBoard: {e}")

    def log_plot(self, figure: plt.Figure, step: int, name: str) -> None:
        """Log a plot to Tensorboard.

        Args:
            figure: Matplotlib figure to log
            step: Global step value
            name: Metric tag name for the figure
        """
        try:
            img_array = figure_to_image(figure, close=True)
            summary_proto = image(name, img_array, dataformats="CHW")
            event = event_pb2.Event(wall_time=time.time(), step=int(step), summary=summary_proto)
            self._writer.write_events([event])
        except Exception as e:
            print(f"Warning: Failed to log plot '{name}' to TensorBoard: {e}")

    def flush(self) -> None:
        """Flush buffered TensorBoard events."""
        self._writer.flush()

    def close(self) -> None:
        """Flush and close the TensorBoard event writer."""
        self._writer.close()

    def __del__(self) -> None:
        """Ensure writer resources are released on garbage collection."""
        try:
            self.close()
        except Exception:
            pass


class WandbLogger(LoggerInterface):
    """Weights & Biases logger backend."""

    def __init__(self, cfg: WandbConfig, log_dir: Optional[str] = None):
        self.run = wandb.init(**cfg, dir=log_dir)

        if os.environ.get("RAY_BACKEND_LOG_LEVEL", "").lower() == "debug":
            print(
                "Uploading raylet.out and raylet.err files to W&B since environment variable RAY_BACKEND_LOG_LEVEL=debug"
            )
            wandb.save("/tmp/ray/session_latest/logs/raylet.out", policy="live")
            wandb.save("/tmp/ray/session_latest/logs/raylet.err", policy="live")

        self._log_code()
        self._log_diffs()
        print(f"Initialized WandbLogger for project {cfg.get('project')}, run {cfg.get('name')} at {log_dir}")

    def _log_diffs(self):
        """Log git diffs to wandb.

        This function captures and logs two types of diffs:
        1. Uncommitted changes (working tree diff against HEAD)
        2. All changes (including uncommitted) against the main branch

        Each diff is saved as a text file in a wandb artifact.
        """
        try:
            branch_result = subprocess.run(
                ["git", "rev-parse", "--abbrev-ref", "HEAD"], capture_output=True, text=True, check=True
            )
            current_branch = branch_result.stdout.strip()

            diff_artifact = wandb.Artifact(name=f"git-diffs-{self.run.project}-{self.run.id}", type="git-diffs")

            # 1. Log uncommitted changes (working tree diff)
            uncommitted_result = subprocess.run(["git", "diff", "HEAD"], capture_output=True, text=True, check=True)
            uncommitted_diff = uncommitted_result.stdout

            if uncommitted_diff:
                diff_path = os.path.join(wandb.run.dir if wandb.run else ".", "uncommitted_changes_diff.txt")
                with open(diff_path, "w") as f:
                    f.write(uncommitted_diff)

                # Add file to artifact
                diff_artifact.add_file(diff_path, name="uncommitted_changes_diff.txt")
                print("Logged uncommitted changes diff to wandb")
            else:
                print("No uncommitted changes found")

            # 2. Log diff against main branch (if current branch is not main)
            if current_branch != "main":
                # Log diff between main and working tree (includes uncommitted changes)
                working_diff_result = subprocess.run(
                    ["git", "diff", "main"], capture_output=True, text=True, check=True
                )
                working_diff = working_diff_result.stdout

                if working_diff:
                    # Save diff to a temporary file
                    diff_path = os.path.join(wandb.run.dir if wandb.run else ".", "main_diff.txt")
                    with open(diff_path, "w") as f:
                        f.write(working_diff)

                    # Add file to artifact
                    diff_artifact.add_file(diff_path, name="main_diff.txt")
                    print("Logged diff against main branch")
                else:
                    print("No differences found between main and working tree")

            self.run.log_artifact(diff_artifact)

        except subprocess.CalledProcessError as e:
            print(f"Error during git operations: {e}")
        except Exception as e:
            print(f"Unexpected error during git diff logging: {e}")

    def _log_code(self):
        """Log code that is tracked by git to wandb.

        This function gets a list of all files tracked by git in the project root and manually uploads them to the
        current wandb run as an artifact.
        """
        try:
            result = subprocess.run(["git", "ls-files"], capture_output=True, text=True, check=True)

            tracked_files = result.stdout.strip().split("\n")

            if not tracked_files:
                print("Warning: No git repository found. Wandb logs will not track code changes for reproducibility.")
                return

            code_artifact = wandb.Artifact(name=f"source-code-{self.run.project}", type="code")

            for file_path in tracked_files:
                if os.path.isfile(file_path):
                    try:
                        code_artifact.add_file(file_path, name=file_path)
                    except Exception as e:
                        print(f"Error adding file {file_path}: {e}")

            self.run.log_artifact(code_artifact)
            print(f"Logged {len(tracked_files)} git-tracked files to wandb")

        except subprocess.CalledProcessError as e:
            print(f"Error getting git-tracked files: {e}")
        except Exception as e:
            print(f"Unexpected error during git code logging: {e}")

    def define_metric(self, name: str, step_metric: Optional[str] = None) -> None:
        """Define a metric with custom step metric.

        Args:
            name: Name of the metric or pattern (e.g. 'ray/*')
            step_metric: Optional name of the step metric to use
        """
        self.run.define_metric(name, step_metric=step_metric)

    def log_metrics(
        self,
        metrics: dict[str, Any],
        step: int,
        prefix: Optional[str] = "",
        step_metric: Optional[str] = None,
        step_finished: bool = False,
    ) -> None:
        """Log metrics to wandb.

        Args:
            metrics: Dict of metrics to log
            step: Global step value
            prefix: Optional prefix for metric names
            step_metric: Optional name of a field in metrics to use as step instead of the provided step value
        """
        if prefix:
            metrics = {f"{prefix}/{k}" if k != step_metric else k: v for k, v in metrics.items()}

        # If step_metric is provided, use the corresponding value from metrics as step
        if step_metric and step_metric in metrics:
            # commit=False so the step does not get incremented
            self.run.log(metrics, commit=False)
        elif step_finished:
            # Commit param defaults to None. By default if step is set, then commit defaults to False
            # Here, we have an explicit fork for commit in case W&B ever decides to change their default logic.
            self.run.log(metrics, step=step, commit=True)
        else:
            self.run.log(metrics, step=step)

    def log_hyperparams(self, params: Mapping[str, Any]) -> None:
        """Log hyperparameters to wandb.

        Args:
            params: Dict of hyperparameters to log
        """
        self.run.config.update(params)

    def log_plot(self, figure: plt.Figure, step: int, name: str) -> None:
        """Log a plot to wandb.

        Args:
            figure: Matplotlib figure to log
            step: Global step value
        """
        self.run.log({name: figure}, step=step)

    def log_histogram(self, histogram: list[Any], step: int, name: str) -> None:
        """Log histogram metrics to wandb.

        Args:
            histogram: List of histogram values
            step: Global step value
            name: Name of the metric
        """
        self.run.log({name: wandb.Histogram(histogram)}, step=step)


class SwanlabLogger(LoggerInterface):
    """SwanLab logger backend."""

    def __init__(self, cfg: SwanlabConfig, log_dir: Optional[str] = None):
        """Initialize the SwanlabLogger by starting a Swanlab run and storing the resulting run on self.run.

        Parameters:
            cfg (SwanlabConfig): Configuration for the Swanlab run (e.g., project and name).
            log_dir (Optional[str]): Optional offline log directory passed to Swanlab's init.
        """
        self.run = swanlab.init(**cfg, logdir=log_dir)
        print(
            f"Initialized SwanlabLogger for project {cfg.get('project')}, run {cfg.get('name')} (with offline logdir={log_dir})"
        )

    def log_metrics(
        self,
        metrics: dict[str, Any],
        step: int,
        prefix: Optional[str] = "",
        step_metric: Optional[str] = None,
        step_finished: bool = False,
    ) -> None:
        """Log metrics to the associated Swanlab run.

        Parameters:
            metrics (dict[str, Any]): Mapping of metric names to metric values.
            step (int): Global step value to associate with all logged metrics.
            prefix (Optional[str]): Optional prefix applied to metric names; metric names equal to `step_metric` are not
                prefixed.
            step_metric (Optional[str]): Name of a metric that should be excluded from prefixing.
        """
        if prefix:
            metrics = {f"{prefix}/{k}" if k != step_metric else k: v for k, v in metrics.items()}

        self.run.log(metrics, step=step)

    def log_hyperparams(self, params: Mapping[str, Any]) -> None:
        """Update the Swanlab run configuration with the provided hyperparameters.

        Parameters:
            params (Mapping[str, Any]): Mapping of hyperparameter names to values to store in the run configuration.
        """
        self.run.config.update(params)

    def log_plot(self, figure: plt.Figure, step: int, name: str) -> None:
        """Log a plot to swanlab.

        Args:
            figure: Matplotlib figure to log
            step: Global step value
        """
        self.run.log({name: swanlab.Image(figure)}, step=step)

    def log_histogram(self, histogram: list[Any], step: int, name: str) -> None:
        """Log histogram metrics to swanlab."""
        return


class GpuMetricSnapshot(TypedDict):
    step: int
    metrics: dict[str, Any]


class RayGpuMonitorLogger:
    """Monitor GPU utilization across a Ray cluster and log metrics to a parent logger."""

    def __init__(
        self,
        collection_interval: int | float,
        flush_interval: int | float,
        metric_prefix: str,
        step_metric: str,
        parent_logger: Optional["Logger"] = None,
    ):
        """Initialize the GPU monitor.

        Args:
            collection_interval: Interval in seconds to collect GPU metrics
            flush_interval: Interval in seconds to flush metrics to parent logger
            step_metric: Name of the field to use as the step metric
            parent_logger: Logger to receive the collected metrics
        """
        self.collection_interval = collection_interval
        self.flush_interval = flush_interval
        self.metric_prefix = metric_prefix
        self.step_metric = step_metric
        self.parent_logger = parent_logger
        self.metrics_buffer: list[GpuMetricSnapshot] = []  # Store metrics with timestamps
        self.last_flush_time = time.time()
        self.is_running = False
        self.collection_thread: Optional[threading.Thread] = None
        self.lock = threading.Lock()
        self.start_time: float = float("-inf")

    def start(self) -> None:
        """Start the GPU monitoring thread."""
        if not ray.is_initialized():
            raise ValueError(
                "Ray must be initialized with nemo_rl.distributed.virtual_cluster.init_ray() before the GPU logging can begin."
            )

        if self.is_running:
            return

        self.start_time = time.time()
        self.is_running = True
        self.collection_thread = threading.Thread(
            target=self._collection_loop,
            daemon=True,  # Make this a daemon thread so it doesn't block program exit
        )
        self.collection_thread.start()
        print(
            f"GPU monitoring started with collection interval={self.collection_interval}s, flush interval={self.flush_interval}s"
        )

    def stop(self) -> None:
        """Stop the GPU monitoring thread."""
        self.is_running = False
        if self.collection_thread:
            self.collection_thread.join(timeout=self.collection_interval * 2)

        # Final flush
        self.flush()
        print("GPU monitoring stopped")

    def _collection_loop(self) -> None:
        """Main collection loop that runs in a separate thread."""
        while self.is_running:
            try:
                collection_time = time.time()
                relative_time = collection_time - self.start_time

                # Collect metrics with timing information
                metrics = self._collect_metrics()
                if metrics:
                    with self.lock:
                        self.metrics_buffer.append(
                            {
                                "step": int(relative_time),  # Store the relative time as step
                                "metrics": metrics,
                            }
                        )

                # Check if it's time to flush
                current_time = time.time()
                if current_time - self.last_flush_time >= self.flush_interval:
                    self.flush()
                    self.last_flush_time = current_time

                time.sleep(self.collection_interval)
            except Exception as e:
                print(f"Error in GPU monitoring collection loop or stopped abruptly: {e}")
                time.sleep(self.collection_interval)  # Continue despite errors

    def _parse_metric(self, sample: Sample, node_idx: int) -> dict[str, Any]:
        """Parse a metric sample into a standardized format.

        Args:
            sample: Prometheus metric sample
            node_idx: Index of the node

        Returns:
            Dictionary with metric name and value
        """
        metric_name = sample.name
        labels = sample.labels
        value = sample.value

        if metric_name == "ray_node_gpus_utilization":
            index = labels["GpuIndex"]
            metric_name = f"node.{node_idx}.gpu.{index}.util"
        elif metric_name == "ray_node_gram_used":
            index = labels["GpuIndex"]
            metric_name = f"node.{node_idx}.gpu.{index}.mem_gb"
            # NOTE: It appears their docs say bytes, but it appears to be MB
            value /= 1024
        elif metric_name == "ray_node_mem_used":
            metric_name = f"node.{node_idx}.mem_gb"
            value /= 1024 * 1024 * 1024
        elif metric_name == "ray_node_mem_total":
            metric_name = f"node.{node_idx}.mem_total_gb"
            value /= 1024 * 1024 * 1024
        else:
            # Skip unexpected metrics
            return {}

        return {metric_name: value}

    def _parse_gpu_sku(self, sample: Sample, node_idx: int) -> dict[str, str]:
        """Parse a GPU metric sample into a standardized format.

        Args:
            sample: Prometheus metric sample
            node_idx: Index of the node

        Returns:
            Dictionary with metric name and value
        """
        # TODO: Consider plumbing {'GpuDeviceName': 'NVIDIA H100 80GB HBM3'}
        # Expected labels for GPU metrics
        expected_labels = ["GpuIndex", "GpuDeviceName"]
        for label in expected_labels:
            if label not in sample.labels:
                # This is probably a CPU node
                return {}

        metric_name = sample.name
        # Only return SKU if the metric is one of these which publish these metrics
        if metric_name != "ray_node_gpus_utilization" and metric_name != "ray_node_gram_used":
            # Skip unexpected metrics
            return {}

        labels = sample.labels
        index = labels["GpuIndex"]
        value = labels["GpuDeviceName"]

        metric_name = f"node.{node_idx}.gpu.{index}.type"
        return {metric_name: value}

    def _collect_gpu_sku(self) -> dict[str, str]:
        """Collect GPU SKU from all Ray nodes.

        Note: This is an internal API and users are not expected to call this.

        Returns:
            Dictionary of SKU types on all Ray nodes
        """
        # TODO: We can re-use the same path for metrics because even though both utilization and memory metrics duplicate
        #       the GPU metadata information; since the metadata is the same for each node, we can overwrite it and expect them to
        #       be the same
        return self._collect(sku=True)

    def _collect_metrics(self) -> dict[str, Any]:
        """Collect GPU metrics from all Ray nodes.

        Returns:
            Dictionary of collected metrics
        """
        return self._collect(metrics=True)

    def _collect(self, metrics: bool = False, sku: bool = False) -> dict[str, Any]:
        """Collect GPU metrics from all Ray nodes.

        Returns:
            Dictionary of collected metrics
        """
        assert metrics ^ sku, f"Must collect either metrics or sku, not both: {metrics=}, {sku=}"
        parser_fn = self._parse_metric if metrics else self._parse_gpu_sku

        if not ray.is_initialized():
            print("Ray is not initialized. Cannot collect GPU metrics.")
            return {}

        try:
            nodes = ray.nodes()
            if not nodes:
                print("No Ray nodes found.")
                return {}

            # Use a dictionary to keep unique metric endpoints and maintain order
            unique_metric_addresses = {}
            for node in nodes:
                node_ip = node["NodeManagerAddress"]
                metrics_port = node.get("MetricsExportPort")
                if not metrics_port:
                    continue
                metrics_address = f"{node_ip}:{metrics_port}"
                unique_metric_addresses[metrics_address] = True

            # Process each node's metrics
            collected_metrics: dict[str, Any] = {}
            for node_idx, metric_address in enumerate(unique_metric_addresses):
                metrics = self._fetch_and_parse_metrics(node_idx, metric_address, parser_fn)
                collected_metrics.update(metrics)

            return collected_metrics

        except Exception as e:
            print(f"Error collecting GPU metrics: {e}")
            return {}

    def _fetch_and_parse_metrics(self, node_idx: int, metric_address: str, parser_fn: Callable):
        """Fetch metrics from a node and parse GPU metrics.

        Args:
            node_idx: Index of the node
            metric_address: Address of the metrics endpoint

        Returns:
            Dictionary of GPU metrics
        """
        url = f"http://{metric_address}/metrics"

        try:
            response = requests.get(url, timeout=5.0)
            if response.status_code != 200:
                print(f"Error: Status code {response.status_code}")
                return {}

            metrics_text = response.text
            gpu_metrics = {}

            # Parse the Prometheus format
            for family in text_string_to_metric_families(metrics_text):
                for sample in family.samples:
                    metrics = parser_fn(sample, node_idx)
                    gpu_metrics.update(metrics)

            return gpu_metrics

        except Exception as e:
            print(f"Error fetching metrics from {metric_address}: {e}")
            return {}

    def flush(self) -> None:
        """Flush collected metrics to the parent logger."""
        with self.lock:
            if not self.metrics_buffer:
                return

            if self.parent_logger:
                # Log each set of metrics with its original step
                for entry in self.metrics_buffer:
                    step = entry["step"]
                    metrics = entry["metrics"]

                    # Add the step metric directly to metrics for use as step_metric
                    metrics[self.step_metric] = step

                    # Pass step_metric as the step_metric to use it as the step value in wandb
                    self.parent_logger.log_metrics(
                        metrics, step=step, prefix=self.metric_prefix, step_metric=self.step_metric
                    )

            # Clear buffer after logging
            self.metrics_buffer = []


class MLflowLogger(LoggerInterface):
    """MLflow logger backend."""

    def __init__(self, cfg: MLflowConfig, log_dir: Optional[str] = None):
        """Initialize MLflow logger.

        Args:
            cfg: MLflow configuration
            log_dir: Optional log directory (used as fallback if artifact_location not in cfg)
        """
        tracking_uri = cfg.get("tracking_uri") or os.getenv("MLFLOW_TRACKING_URI")
        if tracking_uri and not mlflow.is_tracking_uri_set():
            mlflow.set_tracking_uri(tracking_uri)

        run_id = cfg.get("run_id") or os.getenv("MLFLOW_RUN_ID")
        experiment_name = cfg.get("experiment_name") or os.getenv("MLFLOW_EXPERIMENT_NAME")
        run_name = cfg.get("run_name") or os.getenv("MLFLOW_RUN_NAME")

        run = mlflow.active_run()

        # If run_id is provided, try to use it directly
        if run_id:
            # If there is an active run but it's not the one we want, end it
            if run and run.info.run_id != run_id:
                mlflow.end_run()
                run = None

            # Start/resume the specified run
            if run is None:
                run = mlflow.start_run(run_id=run_id)

        # If no run_id provided, fall back to experiment name logic
        else:
            # End any existing active run to start fresh or ensure correct context
            if run:
                mlflow.end_run()

            if experiment_name is not None:
                experiment = mlflow.get_experiment_by_name(experiment_name)
                # if name is set but experiment is not found, create it
                if experiment is None:
                    mlflow.create_experiment(
                        name=experiment_name, artifact_location=cfg.get("artifact_location") or log_dir
                    )
                # set the experiment context manager
                mlflow.set_experiment(experiment_name)
            # Start a new run
            run = mlflow.start_run(run_name=run_name)

        self.run = run
        self.run_id = run.info.run_id
        print(f"Initialized MLflowLogger for experiment {experiment_name}, run {run_name}")

    def log_metrics(
        self,
        metrics: dict[str, Any],
        step: int,
        prefix: Optional[str] = "",
        step_metric: Optional[str] = None,
        step_finished: bool = False,
    ) -> None:
        """Log metrics to MLflow.

        Args:
            metrics: Dict of metrics to log
            step: Global step value
            prefix: Optional prefix for metric names
            step_metric: Optional step metric name (ignored in MLflow)
        """
        metrics_to_log = {}
        flattened_metrics = flatten_dict(metrics)
        for name, value in flattened_metrics.items():
            if prefix:
                name = f"{prefix}/{name}"
            metrics_to_log[name] = value

        mlflow.log_metrics(metrics_to_log, step=step, run_id=self.run_id)

    def log_hyperparams(self, params: Mapping[str, Any]) -> None:
        """Log hyperparameters to MLflow.

        Args:
            params: Dictionary of hyperparameters to log
        """
        # MLflow does not support nested dicts
        mlflow.log_params(flatten_dict(params), run_id=self.run_id)

    def log_plot(self, figure: plt.Figure, step: int, name: str) -> None:
        """Log a plot to MLflow.

        Args:
            figure: Matplotlib figure to log
            step: Global step value
            name: Name of the plot
        """
        # Use bbox_inches="tight" to remove extra whitespace/padding around the plot
        mlflow.log_figure(figure, f"plots/{name}.png", save_kwargs={"bbox_inches": "tight"})

    def log_histogram(self, histogram: list[Any], step: int, name: str) -> None:
        """Log histogram metrics to MLflow."""
        return

    def close(self) -> None:
        """End the active MLflow run."""
        try:
            mlflow.end_run()
        except Exception:
            pass

    def __del__(self) -> None:
        """Clean up resources when the logger is destroyed."""
        self.close()


class Logger(LoggerInterface):
    """Main logger class that delegates to multiple backend loggers."""

    def __init__(self, cfg: LoggerConfig):
        """Create and configure enabled logging backends and optionally start GPU monitoring.

        Parameters:
            cfg (LoggerConfig): Configuration mapping. Expected keys include:
                - "log_dir": base directory for backend logs.
                - "wandb_enabled", "swanlab_enabled", "tensorboard_enabled", "mlflow_enabled": booleans to enable
                  backends.
                - "wandb", "swanlab", "tensorboard", "mlflow": per-backend configuration dicts.
                - "monitor_gpus": boolean to enable Ray GPU monitoring.
                - "gpu_monitoring": dict with "collection_interval" and "flush_interval" when GPU monitoring is enabled.
        """
        self.loggers: list[LoggerInterface] = []
        self.wandb_logger = None
        self.swanlab_logger = None
        self._closed = False

        self.base_log_dir = cfg["log_dir"]
        os.makedirs(self.base_log_dir, exist_ok=True)

        if cfg["wandb_enabled"]:
            wandb_log_dir = os.path.join(self.base_log_dir, "wandb")
            os.makedirs(wandb_log_dir, exist_ok=True)
            self.wandb_logger = WandbLogger(cfg["wandb"], log_dir=wandb_log_dir)
            self.loggers.append(self.wandb_logger)

        if cfg["swanlab_enabled"]:
            swanlab_log_dir = os.path.join(self.base_log_dir, "swanlab")
            os.makedirs(swanlab_log_dir, exist_ok=True)
            self.swanlab_logger = SwanlabLogger(cfg["swanlab"], log_dir=swanlab_log_dir)
            self.loggers.append(self.swanlab_logger)

        if cfg["tensorboard_enabled"]:
            tensorboard_log_dir = os.path.join(self.base_log_dir, "tensorboard")
            os.makedirs(tensorboard_log_dir, exist_ok=True)
            tensorboard_logger = TensorboardLogger(cfg["tensorboard"], log_dir=tensorboard_log_dir)
            self.loggers.append(tensorboard_logger)

        if cfg["mlflow_enabled"]:
            mlflow_log_dir = self.base_log_dir
            if mlflow_log_dir:
                mlflow_log_dir = os.path.join(mlflow_log_dir, "mlflow")
                os.makedirs(mlflow_log_dir, exist_ok=True)
            mlflow_logger = MLflowLogger(cfg["mlflow"], log_dir=mlflow_log_dir)
            self.loggers.append(mlflow_logger)

        # Initialize GPU monitoring if requested
        self.gpu_monitor = None
        if cfg["monitor_gpus"]:
            metric_prefix = "ray"
            step_metric = f"{metric_prefix}/ray_step"
            if cfg["wandb_enabled"] and self.wandb_logger:
                self.wandb_logger.define_metric(f"{metric_prefix}/*", step_metric=step_metric)

            self.gpu_monitor = RayGpuMonitorLogger(
                collection_interval=cfg["gpu_monitoring"]["collection_interval"],
                flush_interval=cfg["gpu_monitoring"]["flush_interval"],
                metric_prefix=metric_prefix,
                step_metric=step_metric,
                parent_logger=self,
            )
            self.gpu_monitor.start()

        if not self.loggers:
            print("No loggers initialized")

    def log_metrics(
        self,
        metrics: dict[str, Any],
        step: int,
        prefix: Optional[str] = "",
        step_metric: Optional[str] = None,
        step_finished: bool = False,
    ) -> None:
        """Log metrics to all enabled backends.

        Args:
            metrics: Dict of metrics to log
            step: Global step value
            prefix: Optional prefix for metric names
            step_metric: Optional name of a field in metrics to use as step instead of the provided step value
                (currently only needed for wandb)
        """
        for logger in self.loggers:
            logger.log_metrics(metrics, step, prefix, step_metric, step_finished)

    def log_hyperparams(self, params: Mapping[str, Any]) -> None:
        """Log hyperparameters to all enabled backends.

        Args:
            params: Dict of hyperparameters to log
        """
        for logger in self.loggers:
            logger.log_hyperparams(params)

    def log_batched_dict_as_jsonl(self, to_log: BatchedDataDict[Any] | dict[str, Any], filename: str) -> None:
        """Log a list of dictionaries to a JSONL file.

        Args:
            to_log: BatchedDataDict to log
            filename: Filename to log to (within the log directory)
        """
        if not isinstance(to_log, BatchedDataDict):
            to_log = BatchedDataDict(to_log)

        # Create full path within log directory
        filepath = os.path.join(self.base_log_dir, filename)
        os.makedirs(os.path.dirname(filepath), exist_ok=True)

        # Write to JSONL file
        with open(filepath, "w") as f:
            for i, sample in enumerate(to_log.make_microbatch_iterator(1)):
                for key, value in sample.items():
                    if isinstance(value, torch.Tensor):
                        sample[key] = value.tolist()
                json.dump({**sample, "idx": i}, f)
                f.write("\n")

        print(f"Logged data to {filepath}")

    def log_string_list_as_jsonl(self, to_log: list[str], filename: str) -> None:
        """Log a list of strings to a JSONL file.

        Args:
            to_log: list of strings to log
            filename: Filename to log to (within the log directory)
        """
        # Create full path within log directory
        filepath = os.path.join(self.base_log_dir, filename)
        os.makedirs(os.path.dirname(filepath), exist_ok=True)

        # Write to JSONL file
        with open(filepath, "a") as f:
            for sample in to_log:
                f.write(sample + "\n")

        print(f"Logged data to {filepath}")

    def log_plot_per_worker_timeline_metrics(
        self, metrics: dict[int, list[Any]], step: int, prefix: str, name: str, timeline_interval: float
    ) -> None:
        """Log a plot of per-worker timeline metrics.

        Args:
            metrics: Dictionary of metrics to log, where the keys are the worker IDs and the values are the lists of
                metric values
            - metrics: dict[str, list[Any]] = {worker_id: [metric_value_1, metric_value_2, ...]}
            - metric values are time series values over time, the timing gap between the values is the timeline_interval
            step: Global step value
            name: Name of the plot
            timeline_interval: Interval between timeline points (in seconds)
        """
        if not metrics:
            print(f"Skipping {name} per-worker timeline logging because no metrics were provided.")
            return

        if timeline_interval <= 0:
            raise ValueError(f"timeline_interval must be positive; received {timeline_interval}")

        # Plot the per-worker timeline metrics
        x_series: list[list[float]] = []
        y_series: list[list[float]] = []
        series_labels: list[str] = []

        if not any(metrics.values()):
            print(f"Skipping {name} per-worker timeline logging because all series were empty.")
            return

        for worker_id in sorted(metrics.keys()):
            metric_values = metrics[worker_id]
            if not metric_values:
                continue

            x_series.append([i * timeline_interval for i in range(len(metric_values))])
            y_series.append([float(v) for v in metric_values])
            series_labels.append(f"worker_{worker_id}")

        fig, ax = plt.subplots()
        for label, xs, ys in zip(series_labels, x_series, y_series):
            ax.plot(xs, ys, label=label)

        ax.set_xlabel("Time (s)")
        ax.set_ylabel(f"{name} (per worker)")
        ax.set_title(name)
        ax.grid(True, alpha=0.2)
        fig.tight_layout()

        self.log_plot(fig, step, f"{prefix}/per_worker_{name}")
        plt.close(fig)

        # Plot the average of the metrics
        min_length = min(len(v) for v in metrics.values())
        x_series = [i * timeline_interval for i in range(min_length)]
        truncated_y_serise = [v[:min_length] for v in y_series]

        avg_y_serise = np.mean(truncated_y_serise, axis=0)

        fig, ax = plt.subplots()
        ax.plot(x_series, avg_y_serise, label="average")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel(f"{name} (average)")
        ax.set_title(name)
        ax.grid(True, alpha=0.2)
        fig.tight_layout()
        self.log_plot(fig, step, f"{prefix}/average_{name}")
        plt.close(fig)

    def log_histogram(self, histogram: list[Any], step: int, name: str) -> None:
        """Log histogram metrics to all backends if available.

        Args:
            histogram: List of histogram values
            step: Global step value
            name: Name of the metric
        """
        for logger in self.loggers:
            logger.log_histogram(histogram, step, name)

    def log_plot(self, figure: plt.Figure, step: int, name: str) -> None:
        """Log a matplotlib figure to all backends.

        Args:
            figure: Matplotlib figure to log
            step: Global step value
            name: Name of the plot
        """
        for logger in self.loggers:
            logger.log_plot(figure, step, name)

    def flush(self) -> None:
        """Flush all enabled logger backends."""
        for backend in self.loggers:
            try:
                backend.flush()
            except Exception as e:
                print(f"Warning: Error flushing logger backend {type(backend).__name__}: {e}")

    def close(self) -> None:
        """Stop background monitoring and flush/close all enabled logger backends."""
        if getattr(self, "_closed", False):
            return
        self._closed = True

        if getattr(self, "gpu_monitor", None) is not None:
            try:
                self.gpu_monitor.stop()
            except Exception as e:
                print(f"Warning: Error stopping GPU monitor: {e}")
            self.gpu_monitor = None

        for backend in getattr(self, "loggers", []):
            try:
                backend.close()
            except Exception as e:
                print(f"Warning: Error closing logger backend {type(backend).__name__}: {e}")

    def __del__(self) -> None:
        """Clean up resources when the logger is destroyed."""
        try:
            self.close()
        except Exception:
            pass


def flatten_dict(d: Mapping[str, Any], sep: str = ".") -> dict[str, Any]:
    """Flatten a nested dictionary.

    Handles nested dictionaries and lists by creating keys with separators. For lists, the index is used as part of the
    key.

    Args:
        d: Dictionary to flatten
        sep: Separator to use between nested keys

    Returns:
        Flattened dictionary with compound keys

    Examples:
        ```{doctest}
        >>> from nemo_rl.utils.logger import flatten_dict
        >>> flatten_dict({"a": 1, "b": {"c": 2}})
        {'a': 1, 'b.c': 2}

        >>> flatten_dict({"a": [1, 2], "b": {"c": [3, 4]}})
        {'a.0': 1, 'a.1': 2, 'b.c.0': 3, 'b.c.1': 4}

        >>> flatten_dict({"a": [{"b": 1}, {"c": 2}]})
        {'a.0.b': 1, 'a.1.c': 2}
        ```
    """
    result: dict[str, Any] = {}

    def _flatten(d: Mapping[str, Any], parent_key: str = "") -> None:
        for key, value in d.items():
            new_key = f"{parent_key}{sep}{key}" if parent_key else key

            if isinstance(value, dict):
                _flatten(value, new_key)
            elif isinstance(value, list):
                for i, item in enumerate(value):
                    list_key = f"{new_key}{sep}{i}"
                    if isinstance(item, dict):
                        _flatten(item, list_key)
                    else:
                        result[list_key] = item
            else:
                result[new_key] = value

    _flatten(d)
    return result


"""
Rich Console Logging Functionality
---------------------------------
Functions for setting up rich console logging and visualizing model outputs.
"""


def configure_rich_logging(level: str = "INFO", show_time: bool = True, show_path: bool = True) -> None:
    """Configure rich logging for more visually appealing log output.

    Args:
        level: The logging level to use
        show_time: Whether to show timestamps in logs
        show_path: Whether to show file paths in logs
    """
    global _rich_logging_configured

    # Only configure if not already done
    if not _rich_logging_configured:
        # Configure logging with rich handler
        logging.basicConfig(
            level=level.upper(),
            format="%(message)s",
            datefmt="[%X]",
            handlers=[RichHandler(rich_tracebacks=True, show_time=show_time, show_path=show_path, markup=True)],
        )
        _rich_logging_configured = True


def print_message_log_samples(
    message_logs: list[LLMMessageLogType], rewards: list[float], num_samples: int = 5, step: int = 0
) -> None:
    """Visualization for message logs and rewards using a more visual approach with emoji indicators and horizontal layout.

    Args:
        message_logs: List of message logs to sample from
        rewards: List of rewards corresponding to each message log
        num_samples: Number of samples to display (default: 5)
        step: Current training step (for display purposes)
    """
    # Make sure rich logging is configured before printing
    configure_rich_logging(level="INFO")

    if not message_logs or not rewards:
        print("⚠️  No message logs or rewards to display")
        return

    if num_samples <= 0:
        return

    if not message_logs:
        print("⚠️ No valid message logs to display")
        return

    assert len(message_logs) == len(rewards), "Message logs and rewards must have the same length"

    # Sample up to num_samples (or all if less)
    num_to_show = min(num_samples, len(message_logs))
    indices = list(range(len(message_logs)))

    # If we have more samples than needed, prioritize showing a mix of high and low rewards
    if len(indices) > num_to_show:
        # Sort indices by reward
        sorted_indices = sorted(indices, key=lambda i: rewards[i], reverse=True)
        # Take some from the top and some from the bottom
        half = num_to_show // 2
        indices = sorted_indices[:half] + sorted_indices[-half:]
        # If num_to_show is odd, add a middle sample
        if num_to_show % 2 == 1:
            middle_idx = len(sorted_indices) // 2
            indices.append(sorted_indices[middle_idx])
        indices = indices[:num_to_show]

    console = Console()

    # Header with step information
    console.rule(f"[bold bright_white on purple4]TRAINING STEP {step}")

    # Count the unique reward values
    all_rewards = rewards.copy()
    unique_rewards = sorted(set(all_rewards))
    reward_counts = {r: all_rewards.count(r) for r in unique_rewards}

    # Create a bar chart for discrete reward levels
    max_count = max(reward_counts.values()) if reward_counts else 1

    # Create discrete reward level visualization
    discrete_lines = []
    discrete_lines.append("[bold bright_white]Discrete Reward Levels:[/]")

    # Get emoji for each reward level
    def get_reward_emoji(reward: float) -> str:
        if reward >= 0.7:
            return "🔥"  # Excellent
        elif reward >= 0.3:
            return "✨"  # Good
        elif reward >= -0.5:
            return "🟠"  # Poor
        else:
            return "🔴"  # Very poor

    # Create a bar for each discrete reward level
    for reward in unique_rewards:
        count = reward_counts[reward]
        emoji = get_reward_emoji(reward)
        bar_len = int((count / max_count) * 20)

        # Choose different bar characters and colors
        if reward > 0.5:
            bar_char = "█"
            color = "bright_green"
        elif reward > 0:
            bar_char = "█"
            color = "green"
        elif reward == 0:
            bar_char = "▒"
            color = "bright_white"
        elif reward > -0.5:
            bar_char = "▓"
            color = "orange3"
        else:
            bar_char = "█"
            color = "red"

        bar = f"[{color}]{bar_char * bar_len}[/]"
        # Format with color based on reward value
        discrete_lines.append(f"{emoji} Reward [bold {color}]{reward:.4f}[/]: {bar} ({count} samples)")

    # Create a summary panel
    avg_reward = sum(all_rewards) / len(all_rewards) if all_rewards else 0
    stats_text = (
        f"[bold]Batch Summary[/]\n"
        f"Total Samples: [bright_yellow]{len(all_rewards)}[/]\n"
        f"Avg Reward: [bright_blue]{avg_reward:.4f}[/]\n"
        f"Min: [orange3]{min(all_rewards):.4f}[/] | Max: [bright_green]{max(all_rewards):.4f}[/]\n\n"
        + "\n".join(discrete_lines)
    )

    stats_panel = Panel(stats_text, title="[bold purple4]Reward Statistics", border_style="purple4", box=ROUNDED)

    # Display the stats panel
    console.print(stats_panel)

    # Display the samples with horizontal layout
    console.print("\n[bold bright_white]Sample Conversations[/]")

    # Helper function to safely render content that might have problematic markups
    def safe_render(content: str, role_color: str) -> str:
        # Fix common problematic patterns that might break Rich markup
        # Replace any standalone [/ without matching closing bracket
        content = content.replace("[/", "\\[/")
        # Replace any standalone [ that isn't followed by a valid tag with escaped version
        import re

        content = re.sub(r"\[(?![a-z_]+\s|/[a-z_]+\])", "\\[", content)
        return f"[{role_color}]{content}[/]"

    # Extract messages from a message log
    def extract_messages(message_log):
        def format_message(role, content):
            role = role.upper()
            if role == "SYSTEM":
                return f"[bold #8A2BE2]{role}:[/] {safe_render(content, '#8A2BE2')}"
            elif role == "USER":
                return f"[bold #4682B4]{role}:[/] {safe_render(content, '#4682B4')}"
            elif role == "ASSISTANT":
                return f"[bold #2E8B57]{role}:[/] {safe_render(content, '#2E8B57')}"
            else:
                return f"[bold]{role}:[/] {safe_render(content, 'bright_white')}"

        messages = []
        for msg in message_log:
            if isinstance(msg, dict) and "role" in msg and "content" in msg:
                messages.append(format_message(msg["role"], msg["content"]))
        return messages

    for i, idx in enumerate(indices):
        message_log = message_logs[idx]
        reward = rewards[idx]

        # Extract messages from the sample
        message_parts = extract_messages(message_log)

        # Get reward emoji
        emoji = get_reward_emoji(reward)

        # Choose color based on reward
        if reward > 0.5:
            color = "bright_green"
        elif reward > 0:
            color = "green"
        elif reward == 0:
            color = "bright_white"
        elif reward > -0.5:
            color = "orange3"
        else:
            color = "red"

        content = "\n\n".join(message_parts)

        # If we have no content to display, show a placeholder
        if not content.strip():
            content = "[italic]No message content to display[/]"

        panel = Panel(
            content, title=f"[bold]{emoji} Sample {i + 1} | Reward: {reward:.4f}", border_style=color, box=ROUNDED
        )

        console.print(panel)
        console.print("")  # Add some spacing

    console.rule("[bold bright_white on purple4]End of Samples")


def get_next_experiment_dir(base_log_dir: str) -> str:
    """Create a new experiment directory with an incremented ID.

    Args:
        base_log_dir (str): The base log directory path

    Returns:
        str: Path to the new experiment directory with incremented ID
    """
    # Check if the log directory already contains an experiment ID pattern (e.g., /exp_001/)
    pattern = re.compile(r"exp_(\d+)")
    next_exp_id = 1

    # Check for existing experiment directories
    existing_dirs = glob.glob(os.path.join(base_log_dir, "exp_*"))

    if existing_dirs:
        # Extract experiment IDs and find the maximum
        exp_ids = []
        for dir_path in existing_dirs:
            match = pattern.search(dir_path)
            if match:
                exp_ids.append(int(match.group(1)))

        if exp_ids:
            # Increment the highest experiment ID
            next_exp_id = max(exp_ids) + 1

    # Format the new log directory with the incremented experiment ID
    new_log_dir = os.path.join(base_log_dir, f"exp_{next_exp_id:03d}")

    # Create the new log directory
    os.makedirs(new_log_dir, exist_ok=True)

    return new_log_dir


def log_container_init_timing() -> None:
    """Log pre-Python container timing from environment variables.

    Reads epoch timestamps set by the launch script (ray.sub) and prints the Container Init breakdown.  Missing
    variables are silently skipped so this is safe to call in any environment.
    """
    now = time.time()
    slurm_start = os.environ.get("SLURM_JOB_START_TIME")
    job_start = os.environ.get("NRL_JOB_START_EPOCH")
    ray_ready = os.environ.get("NRL_RAY_READY_EPOCH")

    if not job_start:
        logging.warning(
            "Cannot detect container startup time: NRL_JOB_START_EPOCH not set. "
            "Ensure the launch script exports this variable for init timing."
        )
        return

    job_start_f = float(job_start)
    total = now - job_start_f

    print("\n" + "=" * 60)
    print(" " * 14 + "CONTAINER INIT TIMING")

    if slurm_start:
        prologue = job_start_f - float(slurm_start)
        print(f"  slurm_prologue: {prologue:.1f}s")
        total = now - float(slurm_start)

    if ray_ready:
        ray_ready_f = float(ray_ready)
        cluster = ray_ready_f - job_start_f
        driver_startup = now - ray_ready_f
        print(f"  cluster_startup (orchestrator+container+ray): {cluster:.1f}s")
        print(f"  driver_startup (launch+python+imports): {driver_startup:.1f}s")
    print(f"  total: {total:.1f}s")
    print("=" * 60 + "\n", flush=True)


# Helper for percentile logging
def _pct(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    sorted_v = sorted(values)
    idx = min(int(len(sorted_v) * p / 100), len(sorted_v) - 1)
    return float(sorted_v[idx])
