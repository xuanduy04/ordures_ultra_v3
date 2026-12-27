from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import Tensor

from nemo_rl.algorithms.advantage_estimator.base import BaseAdvantageEstimator

_EPS_NUM: float = 1e-8
_EM_TOL: float = 1e-6
_EM_MAX_PASSES: int = 50


def _solve_psd(mat: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """Solve symmetric positive-(semi)definite linear systems ``mat @ x = rhs`` with singular fallback."""
    try:
        return np.linalg.solve(mat, rhs)
    except np.linalg.LinAlgError:
        if mat.ndim == 2:
            return np.linalg.lstsq(mat, rhs, rcond=None)[0]
        out = np.empty_like(rhs)
        for idx in range(mat.shape[0]):
            try:
                out[idx] = np.linalg.solve(mat[idx], rhs[idx])
            except np.linalg.LinAlgError:
                out[idx] = np.linalg.lstsq(mat[idx], rhs[idx], rcond=None)[0]
        return out


def _solve_sym(mat: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """Solve symmetric positive-(semi)definite linear systems ``mat @ x = rhs`` with Jacobi equilibration."""
    diag = np.diagonal(mat, axis1=-2, axis2=-1)
    if bool(np.all(diag > 0.0)):
        s = np.sqrt(diag)
        mat_scaled = mat / (s[..., :, None] * s[..., None, :])
        if rhs.ndim == mat.ndim - 1:
            return _solve_psd(mat_scaled, rhs / s) / s
        return _solve_psd(mat_scaled, rhs / s[..., :, None]) / s[..., :, None]
    return _solve_psd(mat, rhs)


def _loo_group_moments(
    values: Tensor,
    group_ids: Tensor,
    num_groups: int,
    min_count: int,
    level_name: str,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Compute exact vectorized full-group and leave-one-out moments in O(N) arithmetic (Section 3.1).

    Args:
        values: 1D float64 tensor of length N.
        group_ids: 1D int64 tensor of length N with entries in ``0 .. num_groups - 1``.
        num_groups: Number of distinct groups K.
        min_count: Minimum required items per group (>= 3 for unbiased LOO variance).
        level_name: Human-readable level name for error reporting.

    Returns:
        counts: Group sizes of shape [K].
        means: Full-group sample means of shape [K].
        sample_var: Full-group unbiased sample variances (divisor count - 1) of shape [K].
        loo_mean: Leave-one-out group means of shape [N].
        loo_sample_var: Leave-one-out unbiased sample variances (divisor count - 2) of shape [N].
        loo_mean_var: Leave-one-out mean-estimation variances ``loo_sample_var / (count - 1)`` of shape [N].
    """
    ones = torch.ones_like(values)
    zeros_group = values.new_zeros(num_groups)
    counts = zeros_group.index_add(0, group_ids, ones)
    if bool((counts < min_count).any()):
        min_seen = int(counts.min().item()) if counts.numel() > 0 else 0
        raise ValueError(f"Test requires at least {min_count} {level_name}, got minimum count {min_seen}.")

    group_min = torch.empty(num_groups, dtype=values.dtype, device=values.device).scatter_reduce(
        0, group_ids, values, reduce="amin", include_self=False
    )
    group_max = torch.empty(num_groups, dtype=values.dtype, device=values.device).scatter_reduce(
        0, group_ids, values, reduce="amax", include_self=False
    )
    group_const = group_min == group_max

    sums = zeros_group.index_add(0, group_ids, values)
    means = torch.where(group_const, group_min, sums / counts)
    devs = values - means[group_ids]
    ss = torch.where(group_const, zeros_group, zeros_group.index_add(0, group_ids, devs.square()))
    sample_var = ss / (counts - 1.0)

    # Identify exact constant leave-one-out comparison sets (min_{l != j} == max_{l != j}) in O(N) without loops
    # so saturated groups and constant LOO sets evaluate to exact 0 variance without IEEE cancellation noise.
    is_min = values == group_min[group_ids]
    is_max = values == group_max[group_ids]
    min_counts = zeros_group.index_add(0, group_ids, is_min.to(values.dtype))
    max_counts = zeros_group.index_add(0, group_ids, is_max.to(values.dtype))

    pos_inf = torch.full_like(values, torch.inf)
    neg_inf = torch.full_like(values, -torch.inf)
    second_min = torch.full((num_groups,), torch.inf, dtype=values.dtype, device=values.device).scatter_reduce(
        0, group_ids, torch.where(is_min, pos_inf, values), reduce="amin", include_self=True
    )
    second_max = torch.full((num_groups,), -torch.inf, dtype=values.dtype, device=values.device).scatter_reduce(
        0, group_ids, torch.where(is_max, neg_inf, values), reduce="amax", include_self=True
    )

    loo_min = torch.where(is_min & (min_counts[group_ids] == 1.0), second_min[group_ids], group_min[group_ids])
    loo_max = torch.where(is_max & (max_counts[group_ids] == 1.0), second_max[group_ids], group_max[group_ids])
    loo_const = loo_min == loo_max

    c_item = counts[group_ids]
    loo_mean = torch.where(loo_const, loo_min, (sums[group_ids] - values) / (c_item - 1.0))
    loo_ss = (ss[group_ids] - (c_item / (c_item - 1.0)) * devs.square()).clamp(min=0.0)
    loo_sample_var = torch.where(loo_const, torch.zeros_like(values), loo_ss / (c_item - 2.0))
    loo_mean_var = loo_sample_var / (c_item - 1.0)

    return counts, means, sample_var, loo_mean, loo_sample_var, loo_mean_var


def _forward_diffuse_kalman(
    y_hist: np.ndarray,
    r_diag_hist: np.ndarray,
    Q: np.ndarray,
    I_2E: np.ndarray,
    diag_idx: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run the 2E-state forward Kalman pass from exact two-step Koopman-Durbin diffuse initialization (Section 3.3).

    Arrays use 1-based step indexing ``tau = 2 .. m`` so indices match Section 3.3 equations verbatim, exploiting
    the sparse block structure of ``F = [[I, I], [0, I]]``, ``G = [I; 0]``, ``H = [I, 0]``, and diagonal ``R_tau``.
    """
    m, E = y_hist.shape
    two_E = 2 * E

    z_filt = np.zeros((m + 1, two_E), dtype=np.float64)
    z_pred = np.zeros((m + 1, two_E), dtype=np.float64)
    Sigma_filt = np.zeros((m + 1, two_E, two_E), dtype=np.float64)
    Sigma_pred = np.zeros((m + 1, two_E, two_E), dtype=np.float64)
    A_prior = np.zeros((m + 1, two_E, two_E), dtype=np.float64)

    y1, y2 = y_hist[0], y_hist[1]
    r1, r2 = r_diag_hist[0], r_diag_hist[1]

    # Exact two-step diffuse posterior at tau = 2
    z_filt[2, :E] = y2
    z_filt[2, E:] = y2 - y1
    Sigma_filt[2, diag_idx, diag_idx] = r2
    Sigma_filt[2, diag_idx, E + diag_idx] = r2
    Sigma_filt[2, E + diag_idx, diag_idx] = r2
    Sigma_filt[2, E:, E:] = Q
    Sigma_filt[2, E + diag_idx, E + diag_idx] += r1 + r2
    Sigma_filt[2] = 0.5 * (Sigma_filt[2] + Sigma_filt[2].T)

    I_KH = np.empty((two_E, two_E), dtype=np.float64)
    I_KH[:, E:] = I_2E[:, E:]

    # Forward Kalman filter for tau = 3 .. m
    for tau in range(3, m + 1):
        y_tau = y_hist[tau - 1]
        r_tau = r_diag_hist[tau - 1]
        z_prev = z_filt[tau - 1]
        S_prev = Sigma_filt[tau - 1]

        # z_p = F @ z_prev
        z_p = z_pred[tau]
        z_p[:E] = z_prev[:E] + z_prev[E:]
        z_p[E:] = z_prev[E:]

        # A_tau = F @ S_prev @ F.T
        A_tau = A_prior[tau]
        S01_plus_S11 = S_prev[:E, E:] + S_prev[E:, E:]
        A00 = S_prev[:E, :E] + S_prev[E:, :E] + S01_plus_S11
        A_tau[:E, :E] = 0.5 * (A00 + A00.T)
        A_tau[:E, E:] = S01_plus_S11
        A_tau[E:, :E] = S01_plus_S11.T
        A_tau[E:, E:] = S_prev[E:, E:]

        # S_p = A_tau + G @ Q @ G.T
        S_p = Sigma_pred[tau]
        S_p[:, :] = A_tau
        S_p[:E, :E] += Q

        S_innov = S_p[:E, :E].copy()
        S_innov[diag_idx, diag_idx] += r_tau
        K_tau = _solve_psd(S_innov, S_p[:E, :]).T

        z_filt[tau] = z_p + K_tau @ (y_tau - z_p[:E])
        I_KH[:, :E] = I_2E[:, :E] - K_tau
        S_f = I_KH @ S_p @ I_KH.T + (K_tau * r_tau) @ K_tau.T
        Sigma_filt[tau] = 0.5 * (S_f + S_f.T)

    return z_filt, z_pred, Sigma_filt, Sigma_pred, A_prior


def _forward_diffuse_kalman_nodrift(
    y_hist: np.ndarray,
    r_diag_hist: np.ndarray,
    Q: np.ndarray,
    I_E: np.ndarray,
    diag_idx: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run the E-state driftless (d == 0) forward Kalman pass from exact diffuse initialization at tau = 1."""
    m, E = y_hist.shape

    theta_filt = np.zeros((m + 1, E), dtype=np.float64)
    theta_pred = np.zeros((m + 1, E), dtype=np.float64)
    P_filt = np.zeros((m + 1, E, E), dtype=np.float64)
    P_pred = np.zeros((m + 1, E, E), dtype=np.float64)
    A_prior = np.zeros((m + 1, E, E), dtype=np.float64)

    # Exact one-step diffuse posterior at tau = 1: theta_1 | y_1 ~ N(y_1, R_1)
    theta_filt[1] = y_hist[0]
    P_filt[1, diag_idx, diag_idx] = r_diag_hist[0]

    # Forward Kalman filter for tau = 2 .. m
    for tau in range(2, m + 1):
        y_tau = y_hist[tau - 1]
        r_tau = r_diag_hist[tau - 1]
        t_prev = theta_filt[tau - 1]
        P_prev = P_filt[tau - 1]

        theta_pred[tau] = t_prev
        A_prior[tau] = P_prev
        P_p = P_prev + Q
        P_pred[tau] = 0.5 * (P_p + P_p.T)

        S_innov = P_pred[tau].copy()
        S_innov[diag_idx, diag_idx] += r_tau
        K_tau = _solve_psd(S_innov, P_pred[tau]).T

        theta_filt[tau] = t_prev + K_tau @ (y_tau - t_prev)
        I_K = I_E - K_tau
        P_f = I_K @ P_pred[tau] @ I_K.T + (K_tau * r_tau) @ K_tau.T
        P_filt[tau] = 0.5 * (P_f + P_f.T)

    return theta_filt, theta_pred, P_filt, P_pred, A_prior


def _fit_kalman_rts_em_nodrift(
    y_hist: np.ndarray,
    r_diag_hist: np.ndarray,
    prev_Q_hat: np.ndarray | None,
    use_cross_environment: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Estimate Q_hat_m and 1-step-ahead forecast (theta_{m+1|m}, P_{m+1|m}) for A4 (d == 0, m >= 2)."""
    m, E = y_hist.shape
    diag_idx = np.arange(E)

    # Exact per-environment affine equilibration: y_norm = (y - y_1) / scale, R_norm = R / scale^2
    y_origin = y_hist[0]
    mean_r_diag = np.mean(r_diag_hist, axis=0)
    scale = np.where(mean_r_diag > 0.0, np.sqrt(np.where(mean_r_diag > 0.0, mean_r_diag, 1.0)), 1.0)
    inv_scale = 1.0 / scale

    y_norm = (y_hist - y_origin) * inv_scale
    r_norm = r_diag_hist * (inv_scale * inv_scale)
    R_bar_norm = np.diag(np.mean(r_norm, axis=0))

    I_E = np.eye(E, dtype=np.float64)

    if m == 2 or prev_Q_hat is None:
        Q = R_bar_norm / float(m)
    else:
        prev_Q_norm = (inv_scale[:, None] * (0.5 * (prev_Q_hat + prev_Q_hat.T))) * inv_scale[None, :]
        Q = prev_Q_norm + _EPS_NUM * R_bar_norm
    if not use_cross_environment:
        Q = np.diag(np.diag(Q))

    # Driftless diffuse model consumes 1 degree of freedom per env (theta_1), so df = m - 1 >= 1 for m >= 2
    rho_m = (float(m - 1) / float(m - 1 + E + 1)) if use_cross_environment else 0.0

    theta_smooth = np.zeros((m + 1, E), dtype=np.float64)
    P_smooth = np.zeros((m + 1, E, E), dtype=np.float64)
    J_tilde = np.zeros((m, E, E), dtype=np.float64)

    num_passes = 0
    for em_pass in range(1, _EM_MAX_PASSES + 1):
        num_passes = em_pass
        theta_filt, theta_pred, P_filt, P_pred, A_prior = _forward_diffuse_kalman_nodrift(
            y_norm, r_norm, Q, I_E, diag_idx
        )

        # Backward RTS smoother pass for tau = m - 1 .. 1
        theta_smooth[m] = theta_filt[m]
        P_smooth[m] = P_filt[m]
        for tau in range(m - 1, 0, -1):
            P_f_tau = P_filt[tau]
            J_tau = _solve_psd(P_pred[tau + 1], P_f_tau).T
            theta_smooth[tau] = theta_filt[tau] + J_tau @ (theta_smooth[tau + 1] - theta_pred[tau + 1])
            P_s = P_f_tau + J_tau @ (P_smooth[tau + 1] - P_pred[tau + 1]) @ J_tau.T
            P_smooth[tau] = 0.5 * (P_s + P_s.T)
            J_tilde[tau] = J_tau

        # Batched complete-data PSD process second moments for tau = 2 .. m
        w_hat_2m = theta_smooth[2:] - theta_smooth[1:m]
        D_2m = I_E[None, :, :] - J_tilde[1:m]
        Omega_smooth_sum = np.sum(D_2m @ P_smooth[2:] @ D_2m.transpose(0, 2, 1), axis=0)

        Q_batch = np.broadcast_to(Q, (m - 1, E, E)).copy()
        W_2m = _solve_psd(P_pred[2:], Q_batch)
        I_minus_W = I_E[None, :, :] - W_2m
        Omega_prior_sum = np.sum(
            W_2m.transpose(0, 2, 1) @ A_prior[2:] @ W_2m + I_minus_W.transpose(0, 2, 1) @ Q[None, :, :] @ I_minus_W,
            axis=0,
        )

        total_second_moment = (w_hat_2m.T @ w_hat_2m) + Omega_smooth_sum + Omega_prior_sum
        S_m = total_second_moment / float(m - 1)
        S_m = 0.5 * (S_m + S_m.T)

        # Barnard-McCulloch-Meng uniform-correlation Wishart shrinkage (or diagonal when cross-env is disabled)
        if use_cross_environment:
            Q_new = rho_m * S_m + (1.0 - rho_m) * np.diag(np.diag(S_m))
            Q_new = 0.5 * (Q_new + Q_new.T)
        else:
            Q_new = np.diag(np.diag(S_m))

        diag_Q = np.diag(Q)
        diff = Q_new - Q
        pos = diag_Q > 0.0
        if bool(np.all(pos)):
            inv_sqrt = 1.0 / np.sqrt(diag_Q)
            whitened_diff = (inv_sqrt[:, None] * diff) * inv_sqrt[None, :]
            whitened_norm = float(np.linalg.norm(whitened_diff, ord="fro"))
        else:
            safe_diag = np.where(pos, diag_Q, 1.0)
            inv_sqrt = np.where(pos, 1.0 / np.sqrt(safe_diag), 0.0)
            zero_mask = (~pos[:, None]) | (~pos[None, :])
            if bool(np.any(np.abs(diff[zero_mask]) > 0.0)):
                whitened_norm = float("inf")
            else:
                whitened_diff = (inv_sqrt[:, None] * diff) * inv_sqrt[None, :]
                whitened_norm = float(np.linalg.norm(whitened_diff, ord="fro"))

        Q = Q_new
        if whitened_norm <= _EM_TOL:
            break

    # Terminal forward state at converged Q_hat_m and 1-step-ahead forecast for step m + 1
    theta_filt_final, _, P_filt_final, _, _ = _forward_diffuse_kalman_nodrift(y_norm, r_norm, Q, I_E, diag_idx)
    theta_m = theta_filt_final[m]
    P_m = P_filt_final[m]

    theta_next_norm = theta_m
    P_next_norm = 0.5 * ((P_m + Q) + (P_m + Q).T)

    Q_native = (scale[:, None] * Q) * scale[None, :]
    Q_native = 0.5 * (Q_native + Q_native.T)
    if not use_cross_environment:
        Q_native = np.diag(np.diag(Q_native))
    theta_next = scale * theta_next_norm + y_origin
    P_next = (scale[:, None] * P_next_norm) * scale[None, :]
    P_next = 0.5 * (P_next + P_next.T)
    if not use_cross_environment:
        P_next = np.diag(np.diag(P_next))
    drift_m = np.zeros(E, dtype=np.float64)

    return Q_native, theta_next, P_next, drift_m, num_passes


def _fit_kalman_rts_em(
    y_hist: np.ndarray,
    r_diag_hist: np.ndarray,
    prev_Q_hat: np.ndarray | None,
    use_cross_environment: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Estimate Q_hat_m and 1-step-ahead forecast (theta_{m+1|m}, P_{m+1|m}) via RTS-EM + Wishart shrinkage (Sec. 3.3).

    Uses Theorem 2's exact per-environment affine equivariance to equilibrate each environment to zero initial offset
    and unit mean observation variance once per call, conditioning all 2E x 2E linear systems to O(1).
    """
    m, E = y_hist.shape
    two_E = 2 * E
    diag_idx = np.arange(E)

    # Exact per-environment affine equilibration (Theorem 2): y_norm = (y - y_1) / scale, R_norm = R / scale^2
    y_origin = y_hist[0]
    mean_r_diag = np.mean(r_diag_hist, axis=0)
    scale = np.where(mean_r_diag > 0.0, np.sqrt(np.where(mean_r_diag > 0.0, mean_r_diag, 1.0)), 1.0)
    inv_scale = 1.0 / scale

    y_norm = (y_hist - y_origin) * inv_scale
    r_norm = r_diag_hist * (inv_scale * inv_scale)
    R_bar_norm = np.diag(np.mean(r_norm, axis=0))

    I_E = np.eye(E, dtype=np.float64)
    I_2E = np.eye(two_E, dtype=np.float64)
    F = np.block([[I_E, I_E], [np.zeros((E, E), dtype=np.float64), I_E]])
    G = np.vstack([I_E, np.zeros((E, E), dtype=np.float64)])
    C2 = np.hstack([I_E, -I_E])

    if m == 3 or prev_Q_hat is None:
        Q = R_bar_norm / float(m)
    else:
        prev_Q_norm = (inv_scale[:, None] * (0.5 * (prev_Q_hat + prev_Q_hat.T))) * inv_scale[None, :]
        Q = prev_Q_norm + _EPS_NUM * R_bar_norm
    if not use_cross_environment:
        Q = np.diag(np.diag(Q))

    r1_norm = r_norm[0]
    R1_norm = np.diag(r1_norm)
    rho_m = (float(m - 2) / float(m - 2 + E + 1)) if use_cross_environment else 0.0

    z_smooth = np.zeros((m + 1, two_E), dtype=np.float64)
    Sigma_smooth = np.zeros((m + 1, two_E, two_E), dtype=np.float64)
    J_tilde = np.zeros((m, two_E, two_E), dtype=np.float64)
    F_Sigma_f = np.empty((two_E, two_E), dtype=np.float64)

    num_passes = 0
    for em_pass in range(1, _EM_MAX_PASSES + 1):
        num_passes = em_pass
        z_filt, z_pred, Sigma_filt, Sigma_pred, A_prior = _forward_diffuse_kalman(
            y_norm, r_norm, Q, I_2E, diag_idx
        )

        # Backward RTS smoother pass for tau = m - 1 .. 2
        z_smooth[m] = z_filt[m]
        Sigma_smooth[m] = Sigma_filt[m]
        for tau in range(m - 1, 1, -1):
            S_f_tau = Sigma_filt[tau]
            F_Sigma_f[:E, :] = S_f_tau[:E, :] + S_f_tau[E:, :]
            F_Sigma_f[E:, :] = S_f_tau[E:, :]
            J_tau = _solve_psd(Sigma_pred[tau + 1], F_Sigma_f).T
            z_smooth[tau] = z_filt[tau] + J_tau @ (z_smooth[tau + 1] - z_pred[tau + 1])
            S_s = S_f_tau + J_tau @ (Sigma_smooth[tau + 1] - Sigma_pred[tau + 1]) @ J_tau.T
            Sigma_smooth[tau] = 0.5 * (S_s + S_s.T)
            J_tilde[tau] = J_tau

        # Complete-data process second moment at diffuse boundary tau = 2 (y1_norm == 0)
        R1_plus_Q = Q.copy()
        R1_plus_Q[diag_idx, diag_idx] += r1_norm
        L2 = _solve_psd(R1_plus_Q, Q).T
        w_hat_2 = L2 @ (z_smooth[2, :E] - z_smooth[2, E:])
        I_minus_L2 = I_E - L2
        C2_Sigma2_C2T = C2 @ Sigma_smooth[2] @ C2.T
        Omega_2 = L2 @ (C2_Sigma2_C2T + R1_norm) @ L2.T + I_minus_L2 @ Q @ I_minus_L2.T

        # Batched complete-data process second moments for tau = 3 .. m
        w_hat_3m = z_smooth[3:, :E] - (z_smooth[2:m, :E] + z_smooth[2:m, E:])
        D_3m = G.T[None, :, :] - (J_tilde[2:m, :E, :] + J_tilde[2:m, E:, :])
        Omega_smooth_sum = np.sum(D_3m @ Sigma_smooth[3:] @ D_3m.transpose(0, 2, 1), axis=0)

        GQ = np.zeros((m - 2, two_E, E), dtype=np.float64)
        GQ[:, :E, :] = Q
        W_3m = _solve_psd(Sigma_pred[3:], GQ)
        I_minus_GT_W = I_E[None, :, :] - W_3m[:, :E, :]
        Omega_prior_sum = np.sum(
            W_3m.transpose(0, 2, 1) @ A_prior[3:] @ W_3m + I_minus_GT_W.transpose(0, 2, 1) @ Q[None, :, :] @ I_minus_GT_W,
            axis=0,
        )

        total_second_moment = (
            np.outer(w_hat_2, w_hat_2) + Omega_2 + (w_hat_3m.T @ w_hat_3m) + Omega_smooth_sum + Omega_prior_sum
        )
        S_m = total_second_moment / float(m - 1)
        S_m = 0.5 * (S_m + S_m.T)

        # Barnard-McCulloch-Meng uniform-correlation Wishart shrinkage (nu_0 = E + 1)
        if use_cross_environment:
            Q_new = rho_m * S_m + (1.0 - rho_m) * np.diag(np.diag(S_m))
            Q_new = 0.5 * (Q_new + Q_new.T)
        else:
            Q_new = np.diag(np.diag(S_m))

        # Scale-invariant whitened Frobenius stopping criterion ||D_Q^{-1/2} (Q_new - Q) D_Q^{-1/2}||_F <= 1e-6
        diag_Q = np.diag(Q)
        diff = Q_new - Q
        pos = diag_Q > 0.0
        if bool(np.all(pos)):
            inv_sqrt = 1.0 / np.sqrt(diag_Q)
            whitened_diff = (inv_sqrt[:, None] * diff) * inv_sqrt[None, :]
            whitened_norm = float(np.linalg.norm(whitened_diff, ord="fro"))
        else:
            safe_diag = np.where(pos, diag_Q, 1.0)
            inv_sqrt = np.where(pos, 1.0 / np.sqrt(safe_diag), 0.0)
            zero_mask = (~pos[:, None]) | (~pos[None, :])
            if bool(np.any(np.abs(diff[zero_mask]) > 0.0)):
                whitened_norm = float("inf")
            else:
                whitened_diff = (inv_sqrt[:, None] * diff) * inv_sqrt[None, :]
                whitened_norm = float(np.linalg.norm(whitened_diff, ord="fro"))

        Q = Q_new
        if whitened_norm <= _EM_TOL:
            break

    # Terminal forward state at converged Q_hat_m and 1-step-ahead forecast for step m + 1
    z_filt_final, _, Sigma_filt_final, _, _ = _forward_diffuse_kalman(y_norm, r_norm, Q, I_2E, diag_idx)
    z_m = z_filt_final[m]
    Sigma_m = Sigma_filt_final[m]

    z_next = F @ z_m
    Sigma_next = F @ Sigma_m @ F.T + G @ Q @ G.T
    Sigma_next = 0.5 * (Sigma_next + Sigma_next.T)

    # Map back to native reward units of each environment (exact inverse of Theorem 2 equilibration)
    Q_native = (scale[:, None] * Q) * scale[None, :]
    Q_native = 0.5 * (Q_native + Q_native.T)
    if not use_cross_environment:
        Q_native = np.diag(np.diag(Q_native))
    theta_next = scale * z_next[:E] + y_origin
    P_next = (scale[:, None] * Sigma_next[:E, :E]) * scale[None, :]
    P_next = 0.5 * (P_next + P_next.T)
    if not use_cross_environment:
        P_next = np.diag(np.diag(P_next))
    drift_m = scale * z_m[E:]

    return Q_native, theta_next, P_next, drift_m, num_passes


class TestAdvantageEstimator(BaseAdvantageEstimator):
    """Test."""

    name = "Test"

    @property
    def is_group_normalization(self) -> bool:
        return False

    def __init__(self, estimator_config: dict | None = None, loss_config: dict | None = None):
        cfg = dict(estimator_config) if estimator_config is not None else {}
        super().__init__(cfg, loss_config)
        self.last_metrics: dict[str, float] = {}

        self._ignore_non_default("minus_baseline", True, "Test without baseline is just 'REINFORCE (plain)'.")
        self._ignore_non_default(
            "use_leave_one_out_baseline", True, "Test innately uses leave-one-out baselines at all levels."
        )
        self._ignore_non_default(
            "batch_level_baseline",
            None,
            "Test already performs multi-level shrinkage across prompt, batch, history, and cross-environment priors.",
        )
        self._ignore_non_default(
            "normalize_rewards",
            False,
            "Test preserves unnormalized advantages A = r - b in each environment's native reward units.",
        )
        self._ignore_non_default("per_environment", True, "Test is innately multi-environment.")

        # Progressive ablation flags (Section 5.3: A2..A5)
        self.use_history = bool(cfg.get("use_history", True))
        self.use_cross_environment = bool(cfg.get("use_cross_environment", True))
        self.use_drift = bool(cfg.get("use_drift", True))

        if not self.use_history:
            if "use_cross_environment" in cfg and bool(cfg["use_cross_environment"]):
                print("[WARNING] Ignoring use_cross_environment=True when use_history=False (A2: single-step per-env).")
            if "use_drift" in cfg and bool(cfg["use_drift"]):
                print("[WARNING] Ignoring use_drift=True when use_history=False (A2: single-step per-env).")
            self.use_cross_environment = False
            self.use_drift = False
            self.name = "Test (A2: Test-Step)"
        elif not self.use_cross_environment and self.use_drift:
            self.name = "Test (A3: Test-Diag)"
        elif self.use_cross_environment and not self.use_drift:
            self.name = "Test (A4: Test-NoDrift)"
        elif not self.use_cross_environment and not self.use_drift:
            self.name = "Test (Test-Diag-NoDrift)"

        # Persistent historical state (pure Python types for direct JSON checkpoint serialization)
        self._env_names: list[str] | None = None
        self._history_y: list[list[float]] = []
        self._history_R_diag: list[list[float]] = []
        self._Q_hat: list[list[float]] | None = None
        self._theta_pred: list[float] | None = None
        self._P_pred: list[list[float]] | None = None

    def state_dict(self) -> dict[str, Any]:
        return {
            "hira_state": {
                "env_names": list(self._env_names) if self._env_names is not None else None,
                "history_y": [list(row) for row in self._history_y],
                "history_R_diag": [list(row) for row in self._history_R_diag],
                "Q_hat": [list(row) for row in self._Q_hat] if self._Q_hat is not None else None,
                "theta_pred": list(self._theta_pred) if self._theta_pred is not None else None,
                "P_pred": [list(row) for row in self._P_pred] if self._P_pred is not None else None,
            }
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        hira_state = state.get("hira_state")
        if hira_state is None:
            return
        env_names = hira_state.get("env_names")
        self._env_names = [str(name) for name in env_names] if env_names is not None else None
        self._history_y = [[float(x) for x in row] for row in hira_state.get("history_y", [])]
        self._history_R_diag = [[float(x) for x in row] for row in hira_state.get("history_R_diag", [])]
        q_hat = hira_state.get("Q_hat")
        self._Q_hat = [[float(x) for x in row] for row in q_hat] if q_hat is not None else None
        theta_pred = hira_state.get("theta_pred")
        self._theta_pred = [float(x) for x in theta_pred] if theta_pred is not None else None
        p_pred = hira_state.get("P_pred")
        self._P_pred = [[float(x) for x in row] for row in p_pred] if p_pred is not None else None

    def _resolve_environment_ids(self, agent_refs: Sequence[Any] | None, batch_size: int, device: torch.device) -> Tensor:
        if agent_refs is None:
            raise ValueError(f"{self.name} requires `agent_refs`.")
        if len(agent_refs) != batch_size:
            raise ValueError(f"`agent_refs` length ({len(agent_refs)}) must match rewards length ({batch_size}).")

        raw_names = [ref["name"] if isinstance(ref, Mapping) else str(ref) for ref in agent_refs]
        unique_batch_names = sorted(set(raw_names))
        if not unique_batch_names:
            raise ValueError(f"{self.name} received an empty batch.")

        if self._env_names is None:
            self._env_names = unique_batch_names
        elif unique_batch_names != self._env_names:
            raise ValueError(
                f"Batch environments {unique_batch_names} do not match initialized environments {self._env_names}."
            )

        env_to_idx = {name: idx for idx, name in enumerate(self._env_names)}
        return torch.tensor([env_to_idx[name] for name in raw_names], dtype=torch.long, device=device)

    def compute_advantage(
        self,
        prompt_ids: Tensor,
        rewards: Tensor,
        mask: Tensor,
        agent_refs: Sequence[Any] | None = None,
        **kwargs: Any,
    ) -> Tensor:
        """Compute Test multi-level leave-one-out advantages (Algorithm 1).

        Args:
            prompt_ids: Tensor of shape [batch_size, ...] identifying which prompt each rollout belongs to.
            rewards: Tensor of shape [batch_size] containing scalar reward for each rollout.
            mask: Response token mask of shape [batch_size, seq_len], used only to expand rollout advantages to
                token-level shape.
            agent_refs: Sequence of batch_size NeMo-Gym agent references identifying each sample's environment.
            **kwargs: Additional unused keyword arguments passed by the trainer.

        Returns:
            Token-expanded advantages tensor of shape [batch_size, seq_len] in ``rewards.dtype``.
        """
        if rewards.ndim != 1:
            raise ValueError(f"`rewards` must be 1D of shape [batch_size], got shape {tuple(rewards.shape)}.")
        batch_size = rewards.shape[0]
        device = rewards.device

        env_ids = self._resolve_environment_ids(agent_refs, batch_size, device)
        assert self._env_names is not None
        E = len(self._env_names)

        # Group rollouts by (environment_id, prompt_id) so prompt indices i = 1..n_e live strictly within environment e
        flat_prompts = prompt_ids.to(device=device).reshape(batch_size, -1)
        env_prompt_keys = torch.cat([env_ids.to(dtype=flat_prompts.dtype).unsqueeze(-1), flat_prompts], dim=1)
        unique_keys, group_ids = torch.unique(env_prompt_keys, dim=0, return_inverse=True)
        num_prompts = unique_keys.shape[0]
        prompt_env = group_ids.new_zeros(num_prompts).scatter(0, group_ids, env_ids)

        # Step 1: Exact O(B*G) vectorized leave-one-out sufficient statistics in float64 (Section 3.1)
        r = rewards.to(dtype=torch.float64)
        G_prompt, r_bar_prompt, s2_prompt, r_bar_rollout_loo, s2_rollout_loo, v_hat_loo = _loo_group_moments(
            values=r,
            group_ids=group_ids,
            num_groups=num_prompts,
            min_count=3,
            level_name="rollouts per prompt (G >= 3)",
        )

        n_e, y_env, S2_env, r_bar_env_loo, S2_env_loo, R_env_loo = _loo_group_moments(
            values=r_bar_prompt,
            group_ids=prompt_env,
            num_groups=E,
            min_count=3,
            level_name="prompts per environment (n_e >= 3)",
        )
        # Ensure all E environments are present with n_e >= 3
        if int((n_e >= 3).sum().item()) != E:
            raise ValueError(f"Every environment requires at least 3 prompts per step, got counts {n_e.tolist()}.")

        zeros_env = r.new_zeros(E)
        if bool((G_prompt == G_prompt[0]).all()):
            sum_s2_env = zeros_env.index_add(0, prompt_env, s2_prompt)
            sigma_bar2_loo = ((sum_s2_env[prompt_env] - s2_prompt) / (n_e[prompt_env] - 1.0)).clamp(min=0.0)
            within_prompt_mean_var_loo = sigma_bar2_loo / G_prompt
        else:
            s2_over_G = s2_prompt / G_prompt
            sum_s2_over_G_env = zeros_env.index_add(0, prompt_env, s2_over_G)
            within_prompt_mean_var_loo = ((sum_s2_over_G_env[prompt_env] - s2_over_G) / (n_e[prompt_env] - 1.0)).clamp(
                min=0.0
            )
        tau2_loo = (S2_env_loo - within_prompt_mean_var_loo).clamp(min=0.0)

        t = len(self._history_y) + 1
        y_t = y_env.detach().cpu().numpy().astype(np.float64, copy=False)
        R_hat_raw = (S2_env / n_e).detach().cpu().numpy().astype(np.float64, copy=False)
        if t == 1:
            mean_R_le_t = R_hat_raw
        else:
            prev_R_sum = np.sum(np.asarray(self._history_R_diag, dtype=np.float64), axis=0)
            mean_R_le_t = (prev_R_sum + R_hat_raw) / float(t)
        R_hat_t = np.maximum(R_hat_raw, _EPS_NUM * mean_R_le_t)

        # Step 2: Three-stage closed-form multi-level baseline synthesis (Section 3.2)
        min_hist_step_for_prior = 3 if self.use_drift else 2
        theta_prior_used_np: np.ndarray | None = None
        P_pred_diag_np: np.ndarray | None = None
        P_cross_np: np.ndarray | None = None
        gamma_mat_np: np.ndarray | None = None
        if (
            not self.use_history
            or t < min_hist_step_for_prior
            or self._theta_pred is None
            or self._P_pred is None
        ):
            kappa_prompt = torch.ones_like(R_env_loo)
            theta_anchor_prompt = r_bar_env_loo
            P_anchor_prompt = R_env_loo
        else:
            theta_pred_np = np.asarray(self._theta_pred, dtype=np.float64)
            P_pred_np = np.asarray(self._P_pred, dtype=np.float64)
            theta_prior_used_np = theta_pred_np.copy()
            P_pred_diag_np = np.maximum(0.0, np.diag(P_pred_np))
            theta_cross_np = np.empty(E, dtype=np.float64)
            P_cross_np = np.empty(E, dtype=np.float64)
            gamma_mat_np = np.zeros((E, E), dtype=np.float64)

            # Stage 1: Cross-environment historical prior fusion (or per-env prior when cross-env coupling is disabled)
            if not self.use_cross_environment or E == 1:
                theta_cross_np[:] = theta_pred_np
                P_cross_np[:] = P_pred_diag_np
            else:
                for e in range(E):
                    other = [idx for idx in range(E) if idx != e]
                    M_other = P_pred_np[np.ix_(other, other)] + np.diag(R_hat_t[other])
                    M_other = 0.5 * (M_other + M_other.T)
                    p_cross = P_pred_np[other, e]
                    gamma = _solve_sym(M_other, p_cross)
                    gamma_mat_np[e, other] = gamma
                    theta_cross_np[e] = theta_pred_np[e] + float(np.dot(gamma, y_t[other] - theta_pred_np[other]))
                    P_cross_np[e] = max(0.0, float(P_pred_np[e, e] - np.dot(p_cross, gamma)))

            theta_cross_t = torch.as_tensor(theta_cross_np, dtype=torch.float64, device=device)
            P_cross_t = torch.as_tensor(P_cross_np, dtype=torch.float64, device=device)

            # Stage 2: Scalar within-environment LOO Kalman update
            theta_cross_p = theta_cross_t[prompt_env]
            P_cross_p = P_cross_t[prompt_env]
            r_loo_is_zero = R_env_loo == 0.0
            safe_stage2_denom = torch.where(r_loo_is_zero, torch.ones_like(R_env_loo), P_cross_p + R_env_loo)
            kappa_prompt = torch.where(r_loo_is_zero, torch.ones_like(R_env_loo), P_cross_p / safe_stage2_denom)
            theta_anchor_prompt = (1.0 - kappa_prompt) * theta_cross_p + kappa_prompt * r_bar_env_loo
            P_anchor_prompt = (1.0 - kappa_prompt) * P_cross_p

        # Stage 3: Heteroscedastic LOO prompt shrinkage
        tau2_sample = tau2_loo[group_ids]
        P_anchor_sample = P_anchor_prompt[group_ids]
        theta_anchor_sample = theta_anchor_prompt[group_ids]

        active_frontier = v_hat_loo > 0.0
        safe_stage3_denom = torch.where(
            active_frontier, v_hat_loo + tau2_sample + P_anchor_sample, torch.ones_like(v_hat_loo)
        )
        lam = torch.where(active_frontier, v_hat_loo / safe_stage3_denom, torch.zeros_like(v_hat_loo))
        baseline = (1.0 - lam) * r_bar_rollout_loo + lam * theta_anchor_sample
        advantages_1d = (r - baseline).to(dtype=rewards.dtype)

        # Step 3: Historical state & cross-environment covariance update for step t + 1 (Section 3.3)
        self._history_y.append([float(val) for val in y_t])
        self._history_R_diag.append([float(val) for val in R_hat_t])
        m = len(self._history_y)

        em_passes = 0
        drift_np: np.ndarray | None = None
        Q_hat_np: np.ndarray | None = None
        if self.use_history:
            if self.use_drift:
                if m == 2:
                    y1_np = np.asarray(self._history_y[0], dtype=np.float64)
                    y2_np = np.asarray(self._history_y[1], dtype=np.float64)
                    r1_np = np.asarray(self._history_R_diag[0], dtype=np.float64)
                    r2_np = np.asarray(self._history_R_diag[1], dtype=np.float64)

                    Q_hat_np = np.zeros((E, E), dtype=np.float64)
                    theta_3_2 = 2.0 * y2_np - y1_np
                    P_3_2 = np.diag(4.0 * r2_np + r1_np)
                    drift_np = y2_np - y1_np

                    self._Q_hat = [[float(x) for x in row] for row in Q_hat_np]
                    self._theta_pred = [float(x) for x in theta_3_2]
                    self._P_pred = [[float(x) for x in row] for row in P_3_2]
                elif m >= 3:
                    y_hist_np = np.asarray(self._history_y, dtype=np.float64)
                    r_hist_np = np.asarray(self._history_R_diag, dtype=np.float64)
                    prev_Q = np.asarray(self._Q_hat, dtype=np.float64) if (m > 3 and self._Q_hat is not None) else None

                    Q_hat_np, theta_next_np, P_next_np, drift_np, em_passes = _fit_kalman_rts_em(
                        y_hist_np, r_hist_np, prev_Q, use_cross_environment=self.use_cross_environment
                    )
                    self._Q_hat = [[float(x) for x in row] for row in Q_hat_np]
                    self._theta_pred = [float(x) for x in theta_next_np]
                    self._P_pred = [[float(x) for x in row] for row in P_next_np]
            else:
                if m == 1:
                    y1_np = np.asarray(self._history_y[0], dtype=np.float64)
                    r1_np = np.asarray(self._history_R_diag[0], dtype=np.float64)

                    Q_hat_np = np.zeros((E, E), dtype=np.float64)
                    theta_2_1 = y1_np.copy()
                    P_2_1 = np.diag(r1_np)
                    drift_np = np.zeros(E, dtype=np.float64)

                    self._Q_hat = [[float(x) for x in row] for row in Q_hat_np]
                    self._theta_pred = [float(x) for x in theta_2_1]
                    self._P_pred = [[float(x) for x in row] for row in P_2_1]
                elif m >= 2:
                    y_hist_np = np.asarray(self._history_y, dtype=np.float64)
                    r_hist_np = np.asarray(self._history_R_diag, dtype=np.float64)
                    prev_Q = np.asarray(self._Q_hat, dtype=np.float64) if (m > 2 and self._Q_hat is not None) else None

                    Q_hat_np, theta_next_np, P_next_np, drift_np, em_passes = _fit_kalman_rts_em_nodrift(
                        y_hist_np, r_hist_np, prev_Q, use_cross_environment=self.use_cross_environment
                    )
                    self._Q_hat = [[float(x) for x in row] for row in Q_hat_np]
                    self._theta_pred = [float(x) for x in theta_next_np]
                    self._P_pred = [[float(x) for x in row] for row in P_next_np]

        # Record diagnostic telemetry (Section 5.3a-c)
        metrics: dict[str, float] = {
            "hira/step": float(m),
            "hira/em_passes": float(em_passes),
        }
        for e, env_name in enumerate(self._env_names):
            in_env_sample = env_ids == e
            in_env_prompt = prompt_env == e
            lam_env = lam[in_env_sample]
            frontier_env = active_frontier[in_env_sample]
            unanimous_env = ~frontier_env

            metrics[f"hira/lambda_mean/{env_name}"] = float(lam_env.mean().item())
            metrics[f"hira/lambda_frontier_mean/{env_name}"] = (
                float(lam_env[frontier_env].mean().item()) if bool(frontier_env.any()) else 0.0
            )
            metrics[f"hira/lambda_unanimous_mean/{env_name}"] = (
                float(lam_env[unanimous_env].mean().item()) if bool(unanimous_env.any()) else 0.0
            )
            metrics[f"hira/saturated_frac/{env_name}"] = float(unanimous_env.to(torch.float64).mean().item())
            metrics[f"hira/v_hat_mean/{env_name}"] = float(v_hat_loo[in_env_sample].mean().item())
            metrics[f"hira/tau2_mean/{env_name}"] = float(tau2_loo[in_env_prompt].mean().item())
            metrics[f"hira/R_hat/{env_name}"] = float(R_hat_t[e])
            metrics[f"hira/R_loo_mean/{env_name}"] = float(R_env_loo[in_env_prompt].mean().item())
            metrics[f"hira/kappa_mean/{env_name}"] = float(kappa_prompt[in_env_prompt].mean().item())
            metrics[f"hira/P_anchor_mean/{env_name}"] = float(P_anchor_prompt[in_env_prompt].mean().item())
            if P_pred_diag_np is not None:
                metrics[f"hira/P_pred_diag/{env_name}"] = float(P_pred_diag_np[e])
            if P_cross_np is not None:
                metrics[f"hira/P_cross/{env_name}"] = float(P_cross_np[e])
            if theta_prior_used_np is not None:
                metrics[f"hira/theta_prior/{env_name}"] = float(theta_prior_used_np[e])
            if self._theta_pred is not None:
                metrics[f"hira/theta_pred/{env_name}"] = float(self._theta_pred[e])
            if drift_np is not None:
                metrics[f"hira/drift/{env_name}"] = float(drift_np[e])
            if Q_hat_np is not None:
                metrics[f"hira/Q_diag/{env_name}"] = float(Q_hat_np[e, e])

        if gamma_mat_np is not None and E >= 2:
            for e_target in range(E):
                for e_source in range(E):
                    if e_target != e_source:
                        metrics[
                            f"hira/gamma/{self._env_names[e_target]}__from__{self._env_names[e_source]}"
                        ] = float(gamma_mat_np[e_target, e_source])

        if Q_hat_np is not None and E >= 2:
            for e1 in range(E):
                for e2 in range(e1 + 1, E):
                    denom = Q_hat_np[e1, e1] * Q_hat_np[e2, e2]
                    corr = float(Q_hat_np[e1, e2] / np.sqrt(denom)) if denom > 0.0 else 0.0
                    metrics[f"hira/Q_corr/{self._env_names[e1]}__{self._env_names[e2]}"] = corr

        self.last_metrics = metrics
        return advantages_1d.unsqueeze(-1).expand(mask.shape)
