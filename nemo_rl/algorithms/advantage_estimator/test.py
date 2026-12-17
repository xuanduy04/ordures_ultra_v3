from __future__ import annotations

import math
from collections import Counter
from typing import Any, Mapping

import torch
from scipy.special import stdtrit

from nemo_rl.algorithms.advantage_estimator.base import BaseAdvantageEstimator

EPSILON = 1e-6


class TestAdvantageEstimator(BaseAdvantageEstimator):
    name = "TEST"
    """Test advantage estimator:
    """

    def __init__(self, estimator_config: dict, loss_config: dict):
        super().__init__(estimator_config, loss_config)
        self.state: dict[str, Any] = {}
        self.last_metrics: dict[str, float] = {}
        # Baseline usage
        self._ignore_non_default(
            "use_leave_one_out_baseline", True, "Test without leave-one-out baseline is not defined."
        )
        self._ignore_non_default("minus_baseline", True, "Test without baseline is just 'REINFORCE (plain)'.")
        self._ignore_non_default(
            "batch_level_baseline", False, "Test already shrinks toward an environment-level target."
        )

        # Normalization
        self._ignore_non_default("normalize_rewards", False, "Test does not normalize rewards.")

        # Per-environment
        self._ignore_non_default("per_environment", True, "Test is innately per-environment.")

    def state_dict(self) -> dict[str, Any]:
        return {"test_state": self.state}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.state = state.get("test_state", self.state)

    def compute_advantage(self, prompt_ids, rewards, mask, agent_refs=None, **kwargs):
        """Compute Test advantages.

        Args:
            prompt_ids: Tensor of shape [batch_size, ...] identifying which prompt each sample belongs to.
            rewards: Tensor of shape [batch_size] containing reward for each sample.
            mask: Response token mask of shape [batch_size, seq_len], 1 for valid response tokens, 0 for padding. Used
                only for expanding advantages to token-level shape.
            agent_refs: List of batch_size NeMo-Gym agent references.
            **kwargs: Additional arguments (unused).

        Returns:
            Advantages tensor of shape [batch_size, seq_len].
        """
        if agent_refs is None:
            raise ValueError("Test requires `agent_refs`")

        dtype, device = rewards.dtype, rewards.device
        rewards = rewards.detach().to("cpu", torch.float64)

        # 1. Batch statistics: per environment m_e, R̂_e, and with the i-th prompt left out m^(-i), R̂^(-i), v̄, s̄
        group_ids = torch.unique(prompt_ids, dim=0, return_inverse=True)[1].cpu()
        zeros_per_prompt = rewards.new_zeros(int(group_ids.max()) + 1)
        rollouts = zeros_per_prompt.index_add(0, group_ids, torch.ones_like(rewards))
        total = zeros_per_prompt.index_add(0, group_ids, rewards)
        prompt_mean = total / rollouts
        squares = zeros_per_prompt.index_add(0, group_ids, rewards.square())
        variance_of_prompt_mean = (squares - total * prompt_mean) / (rollouts - 1) / rollouts

        first_sample = torch.full(rollouts.shape, len(rewards))
        first_sample = first_sample.scatter_reduce(0, group_ids, torch.arange(len(rewards)), "amin").tolist()
        prompt_env = [agent_refs[j]["name"] for j in first_sample]
        if not self.state:
            envs = sorted(set(prompt_env))
            E = len(envs)
            self.state.update(envs=envs, N=0, x=[0.0] * E, g=[0.0] * E, B=0.0, account=[0.0] * E, account_steps=0)
            self.state.update(tests=[[] for _ in envs], sum_yy=[[0.0] * E for _ in envs], sum_h=0.0)
        state, envs = self.state, self.state["envs"]
        E = len(envs)

        batch_order = sorted(range(len(first_sample)), key=first_sample.__getitem__)
        prompts = [[prompt for prompt in batch_order if prompt_env[prompt] == env] for env in envs]
        counts = Counter(prompt_env)
        if sorted(counts) != envs or len(set(counts.values())) > 1 or min(counts.values()) < 4:
            raise ValueError(
                f"Test needs the same number (at least 4) of prompts of each of {envs} in every batch, got {counts}"
            )

        # Vector i leaves out prompt i of every environment e
        prompts = torch.tensor(prompts).T
        means, n = prompt_mean[prompts], len(prompts)
        m, R_hat = means.mean(0), means.var(0) / n
        others = 1 - torch.eye(n, dtype=torch.float64)
        m_loo = others @ means / (n - 1)
        squared_deviations_loo = (others[:, :, None] * (means - m_loo[:, None]).square()).sum(1)
        R_loo = squared_deviations_loo / (n - 2) / (n - 1)
        s_bar = squared_deviations_loo / (n - 1)
        v_bar = others @ variance_of_prompt_mean[prompts] / (n - 1)

        # 2. Known before the batch: the forecast p (5), the coupling A (6)-(7), the cap c (4) and the accounts a_e
        N, B = state["N"], state["B"]
        h_tilde = N * (N - 1) / ((N + 1) * (N + 2))
        g = torch.tensor(state["g"], dtype=torch.float64)
        p = torch.tensor(state["x"], dtype=torch.float64) + g

        eigval, eigvec = torch.linalg.eigh(torch.tensor(state["sum_yy"], dtype=torch.float64))
        Q_hat_eigval = eigval.clamp(min=0) / state["sum_h"] if state["sum_h"] > 0 else torch.zeros_like(eigval)
        I_minus_A_hat_eigval = h_tilde * Q_hat_eigval / (1 + h_tilde * Q_hat_eigval)
        d_hat = I_minus_A_hat_eigval.sum().item()
        omega = min(1.0, min(B, E - 2) / d_hat) if d_hat > 0 else 1.0
        A = torch.eye(E, dtype=torch.float64) - omega * eigvec @ torch.diag(I_minus_A_hat_eigval) @ eigvec.T

        test_lengths = [
            sorted({2**i for i in range(k.bit_length())} | {k}) for k in (len(tests) + 1 for tests in state["tests"])
        ]
        kappa = 1 + 6 / (n - 2)
        level = 1 / (N * (N + 1)) / (2 * E) if N >= 2 else 0.0
        if N >= 2:
            q_N = [float(stdtrit(n - 1, level / len(J))) ** 2 for J in test_lengths]
            c = max(0.0, min((E - 2 - omega * d_hat + B) / kappa, sum(q_N)))
        else:
            c = 0.0
        a = torch.tensor(state["account"], dtype=torch.float64) / max(state["account_steps"], 1)

        # 3a. Targets: T^(-i) (3) and the unbiased error change u^(-i) (8) for every vector of left-out prompts
        # A vector with a zero R̂^(-i) uses h = 0 and books nothing (Section 2.6)
        valid = (R_loo > 0).all(1)
        z = torch.where(valid[:, None], (m_loo - p) / R_loo.sqrt(), 0.0)
        F = z.square().sum(1)
        capped = h_tilde * F > c
        h = (torch.where(capped, c / F, h_tilde) * valid)[:, None]
        h_prime = torch.where(capped, -c / F.square(), 0.0)[:, None]
        w = z @ A
        T = m_loo - R_loo.sqrt() * h * w

        A_ee, nu = A.diagonal(), n - 2
        u = (
            h**2 * w**2
            - 2 * h * A_ee
            - 4 * h_prime * z * w
            - 2 / nu * (h**2 * A_ee * z * w + 2 * h * h_prime * z**2 * w**2)
        )

        # 3b. Level 1: λ_{e,i} and the baseline b_{e,i,j} (2)
        lam_arm = v_bar / (v_bar + s_bar + EPSILON)
        lam = v_bar / (v_bar + s_bar + R_loo * a.clamp(min=-1) + EPSILON)
        lam_of_prompt, target = zeros_per_prompt.clone(), zeros_per_prompt.clone()
        lam_of_prompt[prompts], target[prompts] = lam, T
        rollout_loo_mean = (total[group_ids] - rewards) / (rollouts[group_ids] - 1)
        baseline = (1 - lam_of_prompt[group_ids]) * rollout_loo_mean + lam_of_prompt[group_ids] * target[group_ids]

        # 4. Book: ū_e into the bank and into the environment's account
        u_bar = u.mean(0)
        state["B"] -= u_bar.sum().item()
        if N >= 2:
            state["account"] = (torch.tensor(state["account"], dtype=torch.float64) + u_bar).tolist()
            state["account_steps"] += 1

        # 5. History, with full-batch statistics: the restart tests (Section 2.4), the sums of (6), the line (5)
        rho = math.sqrt(h_tilde) * (m - p)
        y = rho / R_hat.sqrt()
        restart_j = [0] * E
        if N >= 2:
            for e, (tests, J) in enumerate(zip(state["tests"], test_lengths)):
                if R_hat[e] <= 0:
                    continue
                tests.append([rho[e].item(), R_hat[e].item()])
                for j in J:
                    rho_sum, R_sum = torch.tensor(tests[-j:], dtype=torch.float64).sum(0).tolist()
                    if abs(rho_sum) / math.sqrt(R_sum) > -stdtrit(j * (n - 1), level / len(J)):
                        restart_j[e] = j
                        break
            if (R_hat > 0).all():
                y_standardized = y / math.sqrt((n - 1) / (n - 3))
                sum_yy = torch.tensor(state["sum_yy"], dtype=torch.float64) + y_standardized.outer(y_standardized)
                state["sum_yy"] = (sum_yy - torch.eye(E, dtype=torch.float64)).tolist()
                state["sum_h"] += h_tilde

        if any(restart_j):
            state.update(N=0, B=0.0, account=[0.0] * E, account_steps=0, tests=[[] for _ in range(E)])
        elif N == 0:
            state.update(N=1, x=m.tolist(), g=[0.0] * E)
        else:
            state.update(
                N=N + 1, x=(p + (1 - h_tilde) * (m - p)).tolist(), g=(g + 6 / ((N + 1) * (N + 2)) * (m - p)).tolist()
            )

        # Logs (Section 6): what decides the target, what the bank and the tests did, and how far Test moved from JSPO
        Q_hat = eigvec @ torch.diag(Q_hat_eigval) @ eigvec.T
        self.last_metrics = {
            "test/N": float(N),
            "test/h_tilde": h_tilde,
            "test/h_mean": h.mean().item(),
            "test/cap_bound_fraction": capped.double().mean().item(),
            "test/B": B,
            "test/omega": omega,
            "test/d_hat": d_hat,
            # Proposition 1: D_t <= h̃ c
            "test/D": (h**2 * w**2).sum(1).mean().item(),
        }
        for e, env in enumerate(envs):
            self.last_metrics |= {
                f"test/{env}/m": m[e].item(),
                f"test/{env}/R_hat": R_hat[e].item(),
                f"test/{env}/y": y[e].item() if N >= 2 and R_hat[e] > 0 else 0.0,
                f"test/{env}/restart_j": float(restart_j[e]),
                f"test/{env}/u_bar": u_bar[e].item(),
                f"test/{env}/lambda_minus_arm_mean": (lam - lam_arm)[:, e].mean().item(),
            }
            for other in range(e, E):
                self.last_metrics[f"test/Q_hat/{env}/{envs[other]}"] = Q_hat[e, other].item()

        return (rewards - baseline).to(device, dtype).unsqueeze(-1).expand(mask.shape)
