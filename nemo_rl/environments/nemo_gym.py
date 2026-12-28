import asyncio
import dataclasses
import os
import subprocess
import threading
import time
import traceback
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, AsyncGenerator, Dict, List, NotRequired, Optional, Tuple, TypedDict

import ray
import torch
from transformers import PreTrainedTokenizerBase

from nemo_rl.distributed.virtual_cluster import (
    DEFAULT_PORT_RANGE_HIGH,
    DEFAULT_PORT_RANGE_LOW,
    _get_free_port_local,
    _get_node_ip_local,
)
from nemo_rl.environments.interfaces import EnvironmentInterface
from nemo_rl.utils.loop_watchdog import start_loop_watchdog
from nemo_rl.utils.timer import Timer

# Seconds between two /health probes of a vLLM endpoint, and how long one probe may take to connect or to answer
VLLM_ENDPOINT_PROBE_INTERVAL_S = 30.0
VLLM_ENDPOINT_PROBE_TIMEOUT_S = 10.0
# A vLLM endpoint whose probes have all failed for this long is treated as dead
VLLM_ENDPOINT_DEAD_AFTER_S = 300.0
# A rollout batch without a finished rollout for this long prints a stall line, then a full report, then is aborted
ROLLOUT_STALL_REPORT_AFTER_S = 300.0
ROLLOUT_STALL_FULL_REPORT_AFTER_S = 900.0
ROLLOUT_STALL_ABORT_AFTER_S = 3600.0
# How often a rollout batch that finishes nothing is checked for a stall
ROLLOUT_STALL_CHECK_INTERVAL_S = 30.0


@dataclass
class _VllmEndpointHealth:
    """Outcome of the /health probes of one vLLM endpoint.

    Attributes:
        last_answer_time: time.monotonic() of the last answered probe, None if none was answered yet.
        last_answer: Status and body of the last answered probe.
        first_failure_time: When the current run of failed probes started, None if the last probe was answered.
        last_failure_time: When the latest probe of that run failed.
        last_error: Error of the latest failed probe.
        num_failed_probes: Number of probes in the current run of failed probes.
        last_warning_time: When the current run of failed probes was last printed.
    """

    last_answer_time: Optional[float] = None
    last_answer: str = "not probed yet"
    first_failure_time: Optional[float] = None
    last_failure_time: Optional[float] = None
    last_error: str = ""
    num_failed_probes: int = 0
    last_warning_time: float = 0.0

    def seconds_unanswered(self) -> float:
        """Return how long the probes have been failing, measured between the first and the latest failed probe.

        Returns:
            Seconds, 0.0 if the last probe was answered.
        """
        if self.first_failure_time is None or self.last_failure_time is None:
            return 0.0
        return self.last_failure_time - self.first_failure_time

    def describe(self) -> str:
        """Describe the endpoint's health in one line for stall reports.

        Returns:
            The description.
        """
        now = time.monotonic()
        last_answer = self.last_answer
        if self.last_answer_time is not None:
            last_answer = f"{now - self.last_answer_time:.0f}s ago: {last_answer}"
        if self.first_failure_time is None:
            return f"answered {last_answer}"
        return (
            f"NOT ANSWERING for {self.seconds_unanswered():.0f}s ({self.num_failed_probes} failed probes), "
            f"last error: {self.last_error}; last answer {last_answer}"
        )


@dataclass
class _RolloutProgress:
    """Progress of one NemoGym.run_rollouts batch, used to report and abort a stalled batch.

    Attributes:
        num_rollouts: Number of rollouts in the batch.
        start_time: time.monotonic() when the batch started.
        last_finish_time: When a rollout last finished (the start time until one does).
        num_finished: Number of finished rollouts.
        last_report_time: When a stall was last printed for this batch.
        last_full_report_time: When a full stall report was last printed for this batch.
    """

    num_rollouts: int
    start_time: float
    last_finish_time: float
    num_finished: int = 0
    last_report_time: Optional[float] = None
    last_full_report_time: Optional[float] = None


def _probe_vllm_endpoint(session: Any, base_url: str) -> Tuple[bool, str]:
    """Probe the /health route of a vLLM HTTP server.

    Any HTTP answer counts, whatever its status: it proves that the server's event loop runs. That also covers a server
    without the /health route.

    Args:
        session: requests.Session to probe with.
        base_url: OpenAI base URL of the server, ending in /v1.

    Returns:
        Whether the server answered, and its answer or the error.
    """
    try:
        response = session.get(f"{base_url.removesuffix('/v1')}/health", timeout=VLLM_ENDPOINT_PROBE_TIMEOUT_S)
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"
    return True, f"HTTP {response.status_code} {response.text.strip()[:300]}"


def get_nemo_gym_uv_cache_dir() -> Optional[str]:
    """Return the uv cache directory inside a container, or None outside one.

    Inside a container (NRL_CONTAINER=1), returns the uv cache location so Gym stores its caches in the expected shared
    path. Returns None outside a container, meaning the caller should omit this arg and let Gym create the cache locally
    (the default when you may not be able to write to /opt).
    """
    if not os.environ.get("NRL_CONTAINER"):
        return None
    return subprocess.check_output(["uv", "cache", "dir"]).decode().strip()


def get_nemo_gym_venv_dir() -> Optional[str]:
    """Return the NeMo Gym venv directory from NEMO_GYM_VENV_DIR, or None.

    Returns the value of NEMO_GYM_VENV_DIR if set, otherwise None. When None the caller should omit this arg and let Gym
    create venvs locally (the default when a container is not used since you may not be able to write to /opt).
    """
    return os.environ.get("NEMO_GYM_VENV_DIR")


class NemoGymConfig(TypedDict):
    model_name: str
    base_urls: List[str]
    ray_num_gpus_per_node: Optional[int]
    ray_namespace: Optional[str]
    initial_global_config_dict: Dict[str, Any]
    thinking_tags: Optional[List[str]]  # Thinking tags to check for malformed usage (default: ["<think>", "</think>"])
    max_total_sequence_length: NotRequired[int]


@ray.remote(max_restarts=-1, max_task_retries=-1)  # pragma: no cover
class NemoGym(EnvironmentInterface):
    """This environment class isn't really used for training. It's really meant as an integration wrapper around NeMo-Gym that hooks into the existing NeMo RL resource management via ray. So there is still one source of truth for resource management in NeMo RL."""

    def __init__(self, cfg: NemoGymConfig):
        self.cfg = cfg

        # Health of what the rollouts depend on. Written by _monitor_health (a thread), read by run_rollouts.
        self._health_monitor_thread: Optional[threading.Thread] = None
        self._health_monitor_stop = threading.Event()
        self._vllm_endpoint_health: dict[str, _VllmEndpointHealth] = {}
        self._gym_fatal_error: Optional[str] = None

    def _spinup(self) -> None:
        self.node_ip = _get_node_ip_local()
        port_range_low = self.cfg.get("port_range_low", DEFAULT_PORT_RANGE_LOW)
        port_range_high = self.cfg.get("port_range_high", DEFAULT_PORT_RANGE_HIGH)
        self.head_server_port = _get_free_port_local(port_range_low, port_range_high)

        from nemo_gym.cli import GlobalConfigDictParserConfig, RunHelper
        from nemo_gym.rollout_collection import RolloutCollectionHelper
        from nemo_gym.server_utils import HEAD_SERVER_KEY_NAME, BaseServerConfig
        from omegaconf import DictConfig

        RELATIVE_PATH = "nemo_rl/environments/nemo_gym.py"
        assert __file__.endswith(RELATIVE_PATH)

        initial_global_config_dict = self.cfg.get("initial_global_config_dict") or dict()
        # Policy information
        initial_global_config_dict["policy_model_name"] = self.cfg["model_name"]
        initial_global_config_dict["policy_api_key"] = "dummy_key"  # No key necessary for training.
        initial_global_config_dict["policy_base_url"] = self.cfg["base_urls"]

        # Gym servers default to 5000-5999, below the OS ephemeral floor (9000
        # on OCI-HSG).  See ray.sub port layout comment for the full map.
        _gym_port_low = self.cfg.get("port_range_low", 5000)
        _gym_port_high = self.cfg.get("port_range_high", 5999)
        if _gym_port_low < 5000 or _gym_port_high > 5999:
            print(
                f"WARNING: Gym port range [{_gym_port_low}, {_gym_port_high}) is outside "
                f"the expected 5000-5999 band. Check ray.sub port layout for conflicts."
            )
        initial_global_config_dict["port_range_low"] = _gym_port_low
        initial_global_config_dict["port_range_high"] = _gym_port_high

        initial_global_config_dict.setdefault("global_aiohttp_connector_limit_per_host", 16_384)
        initial_global_config_dict.setdefault("global_aiohttp_connector_limit", 65_536)
        print(
            f"""Set global_aiohttp_connector_limit_per_host={initial_global_config_dict["global_aiohttp_connector_limit_per_host"]} and global_aiohttp_connector_limit={initial_global_config_dict["global_aiohttp_connector_limit"]}.
Depending on your data shape, you may want to change these values."""
        )

        # Get Ray head node address if Ray is initialized
        assert ray.is_initialized(), "Ray must be initialized before using NeMo-Gym environment"
        ray_context = ray.get_runtime_context()
        assert ray_context.gcs_address, "Ray must have a GCS address"

        initial_global_config_dict["ray_head_node_address"] = ray_context.gcs_address
        print(f"Ray head node address: {ray_context.gcs_address}")

        ray_namespace = self.cfg.get("ray_namespace", None)
        if ray_namespace is not None:
            initial_global_config_dict["ray_namespace"] = ray_namespace
            print(f"Ray namespace: {ray_namespace}")

        initial_global_config_dict["ray_num_gpus_per_node"] = self.cfg["ray_num_gpus_per_node"]
        print(f"Ray num GPUs per node: {initial_global_config_dict['ray_num_gpus_per_node']}")

        # Head server
        initial_global_config_dict[HEAD_SERVER_KEY_NAME] = {"host": "0.0.0.0", "port": self.head_server_port}

        self.rollout_max_attempts_to_avoid_lp_nan = initial_global_config_dict.pop(
            "rollout_max_attempts_to_avoid_lp_nan", 1
        )

        assert self.rollout_max_attempts_to_avoid_lp_nan >= 1, (
            "`rollout_max_attempts_to_avoid_lp_nan` must be at least 1"
        )

        from logging import Filter as LoggingFilter
        from logging import LogRecord, getLogger

        class No200Filter(LoggingFilter):
            def filter(self, record: LogRecord) -> bool:
                msg = record.getMessage().strip()
                return not msg.endswith("200") and not msg.endswith("200 OK")

        class NoEmptyFilter(LoggingFilter):
            def filter(self, record: LogRecord) -> bool:
                return bool(record.getMessage().strip())

        uvicorn_access_logger = getLogger("uvicorn.access")
        uvicorn_access_logger.addFilter(No200Filter())
        uvicorn_access_logger.addFilter(NoEmptyFilter())

        self.rh = RunHelper()
        self.rh.start(
            global_config_dict_parser_config=GlobalConfigDictParserConfig(
                dotenv_path=Path(__file__.removesuffix(RELATIVE_PATH)).absolute() / "nemo_gym_env.yaml",
                initial_global_config_dict=DictConfig(initial_global_config_dict),
                skip_load_from_cli=True,
            )
        )

        # Setup for rollout collection
        self.head_server_config = BaseServerConfig(host=self.node_ip, port=self.head_server_port)
        self.rch = RolloutCollectionHelper()

    async def run_rollouts(
        self,
        nemo_gym_examples: list[dict],
        tokenizer: PreTrainedTokenizerBase,
        timer_prefix: str,
        step: Optional[int] = None,
    ) -> AsyncGenerator[Tuple[dict, dict, Optional[dict]], None]:
        import sys
        from nemo_rl.utils.fastokens import maybe_patch_fastokens
        from collections import Counter
        from tqdm import tqdm

        maybe_patch_fastokens()

        # A batch that cannot finish must fail instead of waiting forever: watch what the rollouts depend on, and do not
        # start a batch while a dependency is known to be dead
        self._start_health_monitoring()
        self._raise_if_unhealthy()

        timer = Timer(context={"worker": "nemo_gym"})

        counts_left = Counter(r["agent_ref"]["name"] for r in nemo_gym_examples)

        timer.start("_run_rollouts_total")
        # One task per rollout rather than RolloutCollectionHelper.run_examples, so that waiting for the next finished
        # rollout can time out, and the rollouts still pending can be cancelled
        rollout_tasks = self.rch.start_examples(examples=nemo_gym_examples, head_server_config=self.head_server_config)
        finished_tasks: asyncio.Queue = asyncio.Queue()
        for rollout_task in rollout_tasks:
            rollout_task.add_done_callback(finished_tasks.put_nowait)
        # Same progress bar as run_examples
        progress_bar = tqdm(
            total=len(nemo_gym_examples),
            desc=f"Collecting rollouts of step {step}" if step is not None else "Collecting rollouts",
            miniters=10,
            maxinterval=60,
        )
        batch_start_time = time.monotonic()
        progress = _RolloutProgress(
            num_rollouts=len(nemo_gym_examples), start_time=batch_start_time, last_finish_time=batch_start_time
        )

        async def next_finished_task() -> asyncio.Task:
            # Wake up regularly while no rollout finishes, to report a stalled batch and abort it when it is hopeless
            finished_task = None
            while finished_task is None:
                try:
                    finished_task = await asyncio.wait_for(finished_tasks.get(), timeout=ROLLOUT_STALL_CHECK_INTERVAL_S)
                except asyncio.TimeoutError:
                    await self._check_rollout_stall(progress, counts_left)
            return finished_task

        num_results = 0
        try:
            for _ in range(len(nemo_gym_examples)):
                with timer.time(label=f"{timer_prefix}/await_results", should_log=False):
                    try:
                        task = await next_finished_task()
                        nemo_gym_row, nemo_gym_result = await task
                    except Exception as e:
                        # This response content comes from https://github.com/NVIDIA-NeMo/Gym/blob/30f498b1e994679cebcfacfa4ac630190d0e171f/nemo_gym/server_utils.py#L233
                        if hasattr(e, "response_content"):
                            print("EXCEPTION RESULT", e.response_content, file=sys.stderr)
                        raise e
                progress.num_finished += 1
                progress.last_finish_time = time.monotonic()
                progress_bar.update(1)

                with timer.time(label=f"{timer_prefix}/postprocess_results", should_log=False):
                    nemo_rl_result = self._postprocess_nemo_gym_to_nemo_rl_result(nemo_gym_result, tokenizer)
                    for message in nemo_rl_result["message_log"]:
                        if "generation_logprobs" in message and message["generation_logprobs"] is not None:
                            if torch.isnan(message["generation_logprobs"]).any():
                                message["generation_logprobs"] = torch.nan_to_num(
                                    message["generation_logprobs"], nan=0.0, posinf=0.0, neginf=0.0
                                )
                                full_result = nemo_rl_result.get("full_result")
                                if full_result is not None:
                                    full_result.setdefault("instance_config", {})["mask_sample"] = True
                                print(
                                    "⚠ Generation logprobs contain NaN! Zeroed out and marked sample for masking.",
                                    flush=True,
                                )

                num_results += 1
                timing_metrics = None
                if num_results == len(nemo_gym_examples):
                    timer.stop("_run_rollouts_total")
                    timing_metrics = timer.get_timing_metrics("sum")
                    total_time = timing_metrics.pop("_run_rollouts_total")
                    timing_metrics[f"{timer_prefix}/postprocess_results_pct"] = (
                        100 * timing_metrics[f"{timer_prefix}/postprocess_results"] / total_time
                    )

                yield nemo_gym_row["_rowidx"], nemo_rl_result, timing_metrics

                counts_left[nemo_gym_row["agent_ref"]["name"]] -= 1
                if counts_left[nemo_gym_row["agent_ref"]["name"]] <= 0:
                    counts_left.pop(nemo_gym_row["agent_ref"]["name"])
                # Print every 25 rollouts
                if num_results % 25 == 0:
                    # Only print top 5
                    top_left = counts_left.most_common(5)
                    top_left_str = "\n".join(f"\t{i + 1}. {k}: {v}" for i, (k, v) in enumerate(top_left))
                    batch_label = f"step {step}'s rollout batch" if step is not None else "this rollout batch"
                    print(
                        f'\tTop {len(top_left)}/{len(counts_left)} NeMo Gym "agent_ref"s left in {batch_label}: [BEGIN]\n{top_left_str}\n\tTop {len(top_left)} NeMo Gym "agent_ref"s [END]',
                        file=sys.stderr,
                    )
        finally:
            # Also reached when the batch is aborted, a rollout failed or the caller stopped iterating. The rollouts
            # still pending would otherwise keep running with nobody waiting for them.
            for rollout_task in rollout_tasks:
                rollout_task.cancel()
            progress_bar.close()

    def _start_health_monitoring(self) -> None:
        """Start this actor's event loop watchdog and its health monitor thread. Does nothing after the first call."""
        if self._health_monitor_thread is not None:
            return

        try:
            start_loop_watchdog("NemoGym actor")
        except Exception as e:
            print(f"⚠️ Could not start the event loop watchdog of the NemoGym actor: {e!r}", flush=True)

        self._health_monitor_thread = threading.Thread(
            target=self._monitor_health, name="nemo-gym-health-monitor", daemon=True
        )
        self._health_monitor_thread.start()

    def _monitor_health(self) -> None:
        """Probe the vLLM endpoints and the NeMo-Gym server processes until shutdown.

        Runs in a thread of its own, so the outcome does not depend on this actor's event loop being responsive. Each
        endpoint that stops answering is printed once, then again every VLLM_ENDPOINT_DEAD_AFTER_S, and once more when
        it answers again. Nothing else polls the NeMo-Gym server processes after spin-up, so a server that dies during
        training is only noticed here.
        """
        import requests

        session = requests.Session()
        # Probe the endpoints directly, like the aiohttp client that the NeMo-Gym servers call them with
        session.trust_env = False

        while True:
            try:
                for base_url in self.cfg["base_urls"]:
                    health = self._vllm_endpoint_health.get(base_url) or _VllmEndpointHealth()
                    answered, detail = _probe_vllm_endpoint(session, base_url)
                    now = time.monotonic()
                    if answered:
                        if health.first_failure_time is not None:
                            print(
                                f"✅ vLLM endpoint {base_url} answers /health again, "
                                f"after {now - health.first_failure_time:.0f}s: {detail}",
                                flush=True,
                            )
                        health = _VllmEndpointHealth(last_answer_time=now, last_answer=detail)
                    else:
                        health = dataclasses.replace(
                            health,
                            first_failure_time=health.first_failure_time or now,
                            last_failure_time=now,
                            last_error=detail,
                            num_failed_probes=health.num_failed_probes + 1,
                        )
                        if (
                            health.num_failed_probes == 1
                            or now - health.last_warning_time >= VLLM_ENDPOINT_DEAD_AFTER_S
                        ):
                            health.last_warning_time = now
                            print(
                                f"⚠️ vLLM endpoint {base_url} is not answering /health: {health.describe()}", flush=True
                            )
                    # Replaced as a whole, so that run_rollouts never reads a half-updated state
                    self._vllm_endpoint_health[base_url] = health

                if self._gym_fatal_error is None:
                    try:
                        self.rh.poll()
                    except Exception as e:
                        if not self._health_monitor_stop.is_set():
                            self._gym_fatal_error = str(e)
                            print(f"❌ NeMo-Gym server failure, rollouts will be aborted: {e}", flush=True)
            except Exception:
                print(f"⚠️ NemoGym health monitor error (it keeps running):\n{traceback.format_exc()}", flush=True)

            if self._health_monitor_stop.wait(VLLM_ENDPOINT_PROBE_INTERVAL_S):
                return

    def _dead_vllm_endpoints(self) -> list[str]:
        """Return the vLLM endpoints whose probes have all failed for VLLM_ENDPOINT_DEAD_AFTER_S or longer.

        Returns:
            Base URLs of the dead endpoints.
        """
        return [
            base_url
            for base_url, health in self._vllm_endpoint_health.items()
            if health.seconds_unanswered() >= VLLM_ENDPOINT_DEAD_AFTER_S
        ]

    def _describe_vllm_endpoints(self) -> str:
        """Describe the health of every vLLM endpoint, one line each.

        Returns:
            The description, or a note that no endpoint was probed yet.
        """
        if not self._vllm_endpoint_health:
            return "     (no vLLM endpoint probed yet)"
        return "\n".join(
            f"     {base_url}: {health.describe()}" for base_url, health in self._vllm_endpoint_health.items()
        )

    def _raise_if_unhealthy(self) -> None:
        """Raise if a rollout batch started now could not finish.

        Raises:
            RuntimeError: If a NeMo-Gym server process exited, or a vLLM endpoint is dead.
        """
        if self._gym_fatal_error is not None:
            raise RuntimeError(
                f"NeMo-Gym rollouts not started: a NeMo-Gym server process exited.\n{self._gym_fatal_error}"
            )
        dead_endpoints = self._dead_vllm_endpoints()
        if dead_endpoints:
            raise RuntimeError(
                f"NeMo-Gym rollouts not started: vLLM endpoint(s) {dead_endpoints} have not answered /health for over "
                f"{VLLM_ENDPOINT_DEAD_AFTER_S:.0f}s, so the rollouts routed to them would never finish.\n"
                f"   vLLM endpoints:\n{self._describe_vllm_endpoints()}"
            )

    async def _check_rollout_stall(self, progress: _RolloutProgress, counts_left: Counter) -> None:
        """Report a rollout batch that stopped finishing rollouts, and abort it when waiting longer is pointless.

        A stall is printed every ROLLOUT_STALL_REPORT_AFTER_S, with the liveness of the NeMo-Gym servers added every
        ROLLOUT_STALL_FULL_REPORT_AFTER_S. Long gaps between two finished rollouts are normal at the end of a batch
        (one long generation), so a stall alone only aborts the batch after ROLLOUT_STALL_ABORT_AFTER_S.

        Args:
            progress: Progress of the batch.
            counts_left: Number of pending rollouts per agent.

        Raises:
            RuntimeError: If a NeMo-Gym server process exited, if a vLLM endpoint is dead while no rollout finishes, or
                if no rollout finished for ROLLOUT_STALL_ABORT_AFTER_S. The message carries the full stall report.
        """
        now = time.monotonic()
        stalled_s = now - progress.last_finish_time

        abort_reason = None
        dead_endpoints = self._dead_vllm_endpoints()
        if self._gym_fatal_error is not None:
            abort_reason = f"a NeMo-Gym server process exited: {self._gym_fatal_error}"
        elif dead_endpoints and stalled_s >= VLLM_ENDPOINT_DEAD_AFTER_S:
            abort_reason = (
                f"vLLM endpoint(s) {dead_endpoints} have not answered /health for over "
                f"{VLLM_ENDPOINT_DEAD_AFTER_S:.0f}s and no rollout finished for {stalled_s:.0f}s"
            )
        elif stalled_s >= ROLLOUT_STALL_ABORT_AFTER_S:
            abort_reason = f"no rollout finished for {stalled_s:.0f}s"

        is_report_due = stalled_s >= ROLLOUT_STALL_REPORT_AFTER_S and (
            progress.last_report_time is None or now - progress.last_report_time >= ROLLOUT_STALL_REPORT_AFTER_S
        )
        if abort_reason is None and not is_report_due:
            return
        is_full_report = abort_reason is not None or (
            stalled_s >= ROLLOUT_STALL_FULL_REPORT_AFTER_S
            and (
                progress.last_full_report_time is None
                or now - progress.last_full_report_time >= ROLLOUT_STALL_FULL_REPORT_AFTER_S
            )
        )
        progress.last_report_time = now
        if is_full_report:
            progress.last_full_report_time = now

        pending_by_agent = ", ".join(f"{agent_name}={count}" for agent_name, count in counts_left.most_common())
        report = (
            f"🩺 NeMo-Gym rollout stall: no rollout finished for {stalled_s:.0f}s "
            f"({progress.num_finished}/{progress.num_rollouts} finished, "
            f"batch running for {now - progress.start_time:.0f}s)\n"
            f"   pending by agent: {pending_by_agent}\n"
            f"   vLLM endpoints:\n{self._describe_vllm_endpoints()}"
        )
        if is_full_report:
            # Queried in a thread: every server gets a few seconds to answer
            server_reports = await asyncio.to_thread(self.rh.get_server_liveness_reports)
            report += "\n   NeMo-Gym servers (liveness route: longest event loop block, outbound requests in flight):\n"
            report += "\n".join(
                f"     {server_name}: {server_report[:500]}" for server_name, server_report in server_reports
            )
        print(report, flush=True)

        if abort_reason is not None:
            raise RuntimeError(f"NeMo-Gym rollouts aborted: {abort_reason}.\n{report}")

    def _postprocess_nemo_gym_to_nemo_rl_result(
        self, nemo_gym_result: dict, tokenizer: PreTrainedTokenizerBase
    ) -> dict:
        assert isinstance(nemo_gym_result, dict), (
            f"Hit a non-successful response when querying NeMo Gym for rollouts: {nemo_gym_result}"
        )

        nemo_rl_message_log = []
        seen_token_ids = torch.tensor([], dtype=torch.int64)

        batch_decode_items = []  # Collect (output_item_dict, prompt_token_ids, generation_token_ids) for batch decode
        for output_item_dict in nemo_gym_result["response"]["output"]:
            # Nemo RL really only has two types of messages: assistant and not assistant since that is all that it is concerned with (i.e. to train or not to train)
            # Here we map all the trainable messages to assistant and all the non-trainable messages to user.
            # Eventually we can maybe be smarter about this, but this is functional for now.

            if "generation_token_ids" not in output_item_dict:
                continue

            prompt_token_ids_tensor = torch.tensor(output_item_dict["prompt_token_ids"], dtype=torch.int64)
            n_seen = len(seen_token_ids)
            if n_seen > 0:
                assert torch.equal(
                    seen_token_ids, prompt_token_ids_tensor[:n_seen]
                ), f"""Non-contiguous messages found! This may be a tokenization issue where certain tokens are combined when messages are concatenated, or it may be due to part of the chat history being truncated (like if super long history is truncated or if reasoning is stripped out).
Seen token IDs: {seen_token_ids.tolist()}
Output prompt token IDs: {output_item_dict["prompt_token_ids"]}
"""
            # Create tensors for new tokens
            new_prompt_token_ids = torch.tensor(output_item_dict["prompt_token_ids"][n_seen:], dtype=torch.int64)
            generation_token_ids = torch.tensor(output_item_dict["generation_token_ids"], dtype=torch.int64)
            generation_logprobs = torch.tensor(output_item_dict["generation_log_probs"], dtype=torch.float32)

            nemo_rl_message_log.append(
                {
                    "role": "user",
                    "content": tokenizer.decode(new_prompt_token_ids.tolist()),
                    "token_ids": new_prompt_token_ids,
                }
            )
            # NeMo-Gym only attaches generation_token_ids to the last output item of a
            # model call (see vllm_model/app.py postprocess_chat_response). So this item
            # is guaranteed to be the final thing the model produced for this turn.
            # The generation_str attached to it below is what the penalty detectors use to
            # map output items back to assistant turns.

            nemo_rl_message_log.append(
                {
                    "role": "assistant",
                    "content": tokenizer.decode(generation_token_ids.tolist()),
                    "token_ids": generation_token_ids,
                    "generation_logprobs": generation_logprobs,
                }
            )

            seen_token_ids = torch.cat([seen_token_ids, new_prompt_token_ids, generation_token_ids])

            # We pop to remove larger tensors from logging.
            prompt_token_ids_for_decode = output_item_dict.pop("prompt_token_ids")
            generation_token_ids_for_decode = output_item_dict.pop("generation_token_ids")

            output_item_dict.pop("generation_log_probs")

            batch_decode_items.append((output_item_dict, prompt_token_ids_for_decode, generation_token_ids_for_decode))

        if batch_decode_items:
            prompt_token_ids_batch = [item[1] for item in batch_decode_items]
            generation_token_ids_batch = [item[2] for item in batch_decode_items]

            prompt_strs = tokenizer.batch_decode(prompt_token_ids_batch)
            generation_strs = tokenizer.batch_decode(generation_token_ids_batch)

            for (output_item_dict, _, _), prompt_str, generation_str in zip(
                batch_decode_items, prompt_strs, generation_strs
            ):
                output_item_dict["prompt_str"] = prompt_str
                output_item_dict["generation_str"] = generation_str

        overlong_prompt = False
        try:
            input_messages = nemo_gym_result["responses_create_params"]["input"]
            prompt_token_ids = tokenizer.apply_chat_template(input_messages, tokenize=True)
            prompt_len_str = f"{len(prompt_token_ids)} tokens"
            overlong_prompt = len(prompt_token_ids) >= self.cfg.get("max_total_sequence_length", 6767676767676)
        except Exception as e:
            prompt_len_str = f"<unknown — apply_chat_template failed: {type(e).__name__}: {e}>"

        if not nemo_rl_message_log or overlong_prompt:
            # Return a maskable dummy result so training can continue.
            # This covers legitimate cases (prompt exceeds vLLM max_model_len)
            # as well as bugged/malformed samples whose rollout was skipped.
            output_item_types = [o.get("type") for o in nemo_gym_result["response"]["output"]]
            if overlong_prompt:
                print(
                    f"NeMo Gym's prompt already exceeds the vLLM max_model_len, so vLLM rejected the request before any tokens could be generated.\n"
                    f"  Prompt length: {prompt_len_str}.\n"
                    f"  response.output item types ({len(output_item_types)} items): {output_item_types}.\n"
                    f"This sample will be MASKED (loss_multiplier=0)."
                )
            if not nemo_rl_message_log:
                print(
                    f"NeMo Gym returned a result with no generation data. "
                    f"Possible causes: (1) the prompt for the first turn already exceeds the vLLM max_model_len, "
                    f"so vLLM rejected the request before any tokens could be generated; "
                    f"(2) all response output items were reasoning/tool-call items with no assistant generation.\n"
                    f"  Prompt length: {prompt_len_str}.\n"
                    f"  response.output item types ({len(output_item_types)} items): {output_item_types}.\n"
                    f"  → If (1): increase `policy.max_total_sequence_length` and `policy.generation.vllm_cfg.max_model_len` "
                    f"above the prompt length above.\n"
                    f"  → If (2): inspect why no assistant content was produced for this rollout.\n"
                    f"This sample will be MASKED (loss_multiplier=0)."
                )
            nemo_rl_message_log = [
                {
                    "role": "user",
                    "content": tokenizer.decode([tokenizer.pad_token_id]),
                    "token_ids": torch.tensor([tokenizer.pad_token_id], dtype=torch.long),
                }
            ]

        return {
            "message_log": nemo_rl_message_log,
            "input_message_log": nemo_rl_message_log[:1],
            "full_result": nemo_gym_result,
        }

    def shutdown(self) -> None:
        # Stop the health monitor first, so that it does not report the servers that are shut down here
        self._health_monitor_stop.set()
        self.rh.shutdown()

    def step(self, message_log_batch, metadata):
        # This is not used since NeMo-Gym will handle the rollouts entirely.
        raise NotImplementedError

    def global_post_process_and_metrics(self, batch):
        # Similar to the step function, this is not used.
        raise NotImplementedError


########################################
# Global config utils
########################################


def setup_nemo_gym_config(config, tokenizer) -> None:
    generation_config = config["policy"]["generation"]

    # Enable the http server. Requires both async engine and the expose_http_server flag
    generation_config["vllm_cfg"]["async_engine"] = True
    generation_config["vllm_cfg"]["expose_http_server"] = True

    # Stop strings or token ids are not supported
    generation_config["stop_strings"] = None
    generation_config["stop_token_ids"] = None
