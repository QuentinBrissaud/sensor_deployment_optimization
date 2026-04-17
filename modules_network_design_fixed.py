"""
Fixed sensor-network design helpers.

This companion module keeps the public API of `modules_network_design` while
fixing the migrated-stack indexing and supporting both:

- per-source synthetic traces: `p.shape == (Nph, Ns, Nsta, Nt)`
- observed single-event traces: `p.shape == (Nph, Nsta, Nt)`
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import gridspec

import modules_network_design as _base


Array = np.ndarray
PhaseSpec = _base.PhaseSpec


def finite_difference_time_second_derivative(p: Array, dt: float) -> Array:
    """Second derivative along the last axis with central differences."""
    p = np.asarray(p, dtype=np.float64)
    Nt = p.shape[-1]
    if Nt < 4:
        return np.gradient(np.gradient(p, dt, axis=-1), dt, axis=-1)

    d2 = np.empty_like(p, dtype=np.float64)
    d2[..., 1:-1] = (p[..., 2:] - 2.0 * p[..., 1:-1] + p[..., :-2]) / (dt * dt)
    d2[..., 0] = (2.0 * p[..., 0] - 5.0 * p[..., 1] + 4.0 * p[..., 2] - p[..., 3]) / (dt * dt)
    d2[..., -1] = (
        2.0 * p[..., -1] - 5.0 * p[..., -2] + 4.0 * p[..., -3] - p[..., -4]
    ) / (dt * dt)
    return d2


def _parameter_weight_matrix(
    d: int,
    param_weights: Optional[Sequence[float]] = None,
) -> Array:
    """
    Build the diagonal weighting matrix W used to reweight the objective:

        I_weighted = W I W

    For vector sensitivities this is equivalent to weighting columns:

        g_weighted = g W
    """
    if param_weights is None:
        return np.eye(d, dtype=np.float64)

    w = np.asarray(param_weights, dtype=np.float64)
    if w.shape != (d,):
        raise ValueError(f"param_weights must have shape ({d},); got {w.shape}.")
    if np.any(w <= 0):
        raise ValueError("param_weights must be strictly positive.")
    return np.diag(np.sqrt(w))


def weight_sensitivity_vectors(
    v: Array,                          # (..., d)
    param_weights: Optional[Sequence[float]] = None,
) -> Array:
    """Apply parameter weights to vector sensitivities."""
    v = np.asarray(v, dtype=np.float64)
    d = v.shape[-1]
    W = _parameter_weight_matrix(d, param_weights)
    return v @ W


def weight_information_matrices(
    I: Array,                          # (..., d, d)
    param_weights: Optional[Sequence[float]] = None,
) -> Array:
    """Apply parameter weights to information matrices via W I W."""
    I = np.asarray(I, dtype=np.float64)
    d = I.shape[-1]
    if I.shape[-2] != d:
        raise ValueError(f"Expected square matrices on the last two axes; got {I.shape}.")
    W = _parameter_weight_matrix(d, param_weights)
    return np.einsum("ab,...bc,cd->...ad", W, I, W)


class MultiPhaseDesign(_base.MultiPhaseDesign):
    """Drop-in replacement with robust migrated-stack handling."""

    def _waveform_rank(self) -> int:
        if self.p.ndim not in (3, 4):
            raise ValueError(
                "Expected waveform array `p` to have 3 or 4 dimensions; "
                f"got shape {self.p.shape}."
            )
        return self.p.ndim

    def _require_matching_dpdt(self) -> None:
        if self.dpdt.shape != self.p.shape:
            raise ValueError(
                "`dpdt` must have the same shape as `p`; "
                f"got p={self.p.shape}, dpdt={self.dpdt.shape}."
            )

    def _get_d2pdt2(self) -> Array:
        d2 = getattr(self, "d2pdt2", None)
        if d2 is None or d2.shape != self.p.shape:
            d2 = finite_difference_time_second_derivative(self.p, dt=self.dt)
            self.d2pdt2 = d2
        return d2

    def _compute_derivative_samples(
        self,
        array4: Array,
        k: int,
        idx: Array,                  # (Ns, Nsta)
        order: int,
        waveform_rank: int,
        xg: Array,
        sg: Array,
        sg_full: Array,
    ) -> Array:
        """
        Evaluate first or second time derivatives only at the requested indices,
        without allocating the full derivative array over time.
        """
        Nt = array4.shape[-1]
        idx = np.asarray(idx, dtype=np.int64)

        if order == 1:
            im1 = np.clip(idx - 1, 0, Nt - 1)
            ip1 = np.clip(idx + 1, 0, Nt - 1)
            if waveform_rank == 4:
                left = array4[k, xg, sg, im1]
                right = array4[k, xg, sg, ip1]
            else:
                left = array4[k][sg_full, im1]
                right = array4[k][sg_full, ip1]
            return (right - left) / (2.0 * self.dt)

        if order == 2:
            im1 = np.clip(idx - 1, 0, Nt - 1)
            ip1 = np.clip(idx + 1, 0, Nt - 1)
            if waveform_rank == 4:
                center = array4[k, xg, sg, idx]
                left = array4[k, xg, sg, im1]
                right = array4[k, xg, sg, ip1]
            else:
                center = array4[k][sg_full, idx]
                left = array4[k][sg_full, im1]
                right = array4[k][sg_full, ip1]
            return (right - 2.0 * center + left) / (self.dt * self.dt)

        raise ValueError("order must be 1 or 2.")

    def generate_gaussian_detections_all_sources(
        self,
        t0: float,
        noise_std: float = 0.0,
        amplitude_decay: bool = True,
        clip_nonnegative: bool = True,
        rng: Optional[np.random.Generator] = None,
        dtype: np.dtype = np.float32,
        store_dpdt: bool = False,
    ) -> None:
        """
        Fixed-module override with optional float32 storage to reduce memory.
        """
        if rng is None:
            rng = np.random.default_rng()

        dtype = np.dtype(dtype)
        Nph, Ns, Nsta, Nt = self.Nph, self.Ns, self.Nsta, self.Nt
        t = self.t_axis.astype(dtype, copy=False)

        p = np.zeros((Nph, Ns, Nsta, Nt), dtype=dtype)

        for k, ph in enumerate(self.phases):
            sig = dtype.type(float(ph.sigma_t))
            tau = (t0 + self.T[k]).astype(dtype, copy=False)

            if amplitude_decay:
                A = (1.0 / (1.0 + np.maximum(self.T[k], 1e-6))).astype(dtype, copy=False)
            else:
                A = np.ones((Ns, Nsta), dtype=dtype)

            tt = t[None, None, :]
            gauss = A[:, :, None] * np.exp(
                -0.5 * ((tt - tau[:, :, None]) / sig) ** 2,
                dtype=np.float64,
            ).astype(dtype, copy=False)

            if noise_std > 0:
                gauss = gauss + dtype.type(noise_std) * rng.standard_normal(size=gauss.shape).astype(dtype)

            if clip_nonnegative:
                gauss = np.clip(gauss, dtype.type(0.0), None)

            p[k] = gauss

        self.p = p
        if store_dpdt:
            self.dpdt = _base.finite_difference_time_derivative(self.p, dt=self.dt).astype(dtype, copy=False)
        else:
            self.dpdt = np.zeros_like(self.p, dtype=dtype)

    def generate_gaussian_detections(
        self,
        x_true_idx: int,
        t0_true: float,
        noise_std: float = 0.01,
        amplitude_decay: bool = True,
        clip_nonnegative: bool = True,
        rng: Optional[np.random.Generator] = None,
        dtype: np.dtype = np.float32,
        store_dpdt: bool = False,
    ) -> None:
        """
        Fixed-module override with optional float32 storage to reduce memory.
        """
        if rng is None:
            rng = np.random.default_rng()

        dtype = np.dtype(dtype)
        Nph, Nsta, Nt = self.Nph, self.Nsta, self.Nt
        t = self.t_axis.astype(dtype, copy=False)
        p = np.zeros((Nph, Nsta, Nt), dtype=dtype)

        for k, ph in enumerate(self.phases):
            sig = dtype.type(float(ph.sigma_t))
            for s in range(Nsta):
                tau_true = dtype.type(t0_true + self.T[k, x_true_idx, s])
                if amplitude_decay:
                    r = max(self.T[k, x_true_idx, s], 1e-6)
                    A = dtype.type(1.0 / (1.0 + r))
                else:
                    A = dtype.type(1.0)

                gaussian = A * np.exp(-0.5 * ((t - tau_true) / sig) ** 2, dtype=np.float64).astype(dtype, copy=False)
                if noise_std > 0:
                    gaussian = gaussian + dtype.type(noise_std) * rng.standard_normal(Nt).astype(dtype)
                if clip_nonnegative:
                    gaussian = np.clip(gaussian, dtype.type(0.0), None)
                p[k, s, :] = gaussian

        self.p = p
        if store_dpdt:
            self.dpdt = _base.finite_difference_time_derivative(self.p, dt=self.dt).astype(dtype, copy=False)
        else:
            self.dpdt = np.zeros_like(self.p, dtype=dtype)

    def set_t_star_from_stack(
        self,
        active_station_mask: Array,
        phase_names: List[str],
        t0: float = 0.0,
    ) -> Array:
        """
        Freeze the migrated peak time for each source candidate.

        The migrated stack uses `raw_index = migrated_index + shift`, where
        `shift = round((t0 + T) / dt)`.
        """
        self._require_matching_dpdt()
        waveform_rank = self._waveform_rank()

        active_station_mask = np.asarray(active_station_mask, dtype=bool)
        if active_station_mask.shape != (self.Nsta,):
            raise ValueError(
                f"active_station_mask must have shape ({self.Nsta},); "
                f"got {active_station_mask.shape}."
            )

        active = np.where(active_station_mask)[0]
        if active.size == 0:
            raise ValueError("active_station_mask selects no stations.")

        ph_idx = self.phase_indices(phase_names)
        Ns, Nt = self.Ns, self.Nt

        S = np.zeros((Ns, Nt), dtype=np.float64)
        migrated_index = np.arange(Nt, dtype=np.int64)[None, :]
        x_index = np.arange(Ns, dtype=np.int64)[:, None]

        for k in ph_idx:
            wk = float(self.phases[k].weight)
            for s in active:
                shift = np.rint((t0 + self.T[k, :, s]) / self.dt).astype(np.int64)
                raw_idx = migrated_index + shift[:, None]
                valid = (raw_idx >= 0) & (raw_idx < Nt)
                raw_idx_clip = np.clip(raw_idx, 0, Nt - 1)

                if waveform_rank == 4:
                    ps = self.p[k, x_index, s, raw_idx_clip]
                else:
                    ps = self.p[k, s, raw_idx_clip]

                S += wk * np.where(valid, ps, 0.0)

        self.stack_t_star_idx = S
        self.t_star_idx_stack = np.argmax(S, axis=1).astype(np.int64)
        self.t_star_idx = self.t_star_idx_stack.copy()

        self.build_shift_and_raw_indices(
            phase_names=phase_names,
            active_station_mask=active_station_mask,
            t0=t0,
        )
        return self.t_star_idx

    def build_shift_and_raw_indices(
        self,
        phase_names: List[str],
        active_station_mask: Array,
        t0: float = 0.0,
    ) -> None:
        """Map migrated peak indices back to raw trace sample indices."""
        if self.t_star_idx is None and not hasattr(self, "t_star_idx_stack"):
            raise ValueError("Need frozen migrated peak first (call set_t_star_from_stack).")

        active_station_mask = np.asarray(active_station_mask, dtype=bool)
        if active_station_mask.shape != (self.Nsta,):
            raise ValueError(
                f"active_station_mask must have shape ({self.Nsta},); "
                f"got {active_station_mask.shape}."
            )

        ph_idx = self.phase_indices(phase_names)
        Ns, Nsta, Nt = self.Ns, self.Nsta, self.Nt
        it_star = getattr(self, "t_star_idx_stack", self.t_star_idx)
        it_star = np.asarray(it_star, dtype=np.int64)
        if it_star.shape != (Ns,):
            raise ValueError(f"Expected migrated peak indices of shape ({Ns},); got {it_star.shape}.")

        shift_samp = np.zeros((self.Nph, Ns, Nsta), dtype=np.int64)
        t_star_idx_raw = np.full((self.Nph, Ns, Nsta), -1, dtype=np.int64)

        for k in ph_idx:
            sh = np.rint((t0 + self.T[k]) / self.dt).astype(np.int64)
            shift_samp[k] = sh

            idx = it_star[:, None] + sh
            idx[:, ~active_station_mask] = -1

            valid = (idx >= 0) & (idx < Nt) & active_station_mask[None, :]
            idx = np.where(valid, idx, -1)
            t_star_idx_raw[k] = idx

        self.shift_samp = shift_samp
        self.t_star_idx_raw = t_star_idx_raw

    def precompute_g_at_tstar(
        self,
        phase_names: List[str],
        t0: float = 0.0,
        use_window: int = 2,
        window_mode: str = "mean",
    ) -> Array:
        """
        Evaluate per-(source, station) sensitivities at the frozen migrated peak.
        """
        del t0  # shifts are already frozen in `t_star_idx_raw`

        waveform_rank = self._waveform_rank()

        if self.t_star_idx is None:
            raise ValueError("t_star_idx is None. Call set_t_star_from_stack(...) first.")
        if not hasattr(self, "t_star_idx_raw"):
            raise ValueError("t_star_idx_raw is missing. Call build_shift_and_raw_indices(...) first.")

        ph_idx = self.phase_indices(phase_names)
        Ns, Nsta = self.Ns, self.Nsta
        Nt = self.p.shape[-1]

        g = np.zeros((Ns, Nsta, 4), dtype=np.float64)
        half = int(use_window)

        xg = np.arange(Ns)[:, None]
        sg = np.arange(Nsta)[None, :]
        sg_full = np.broadcast_to(np.arange(Nsta, dtype=np.int64)[None, :], (Ns, Nsta))

        for k in ph_idx:
            wk = float(self.phases[k].weight)
            idx0 = self.t_star_idx_raw[k]
            base_valid = idx0 >= 0

            dp_eval = np.zeros((Ns, Nsta), dtype=np.float64)
            count = np.zeros((Ns, Nsta), dtype=np.float64)

            for off in range(-half, half + 1):
                idx = idx0 + off
                valid = base_valid & (idx >= 0) & (idx < Nt)
                idx_clip = np.clip(idx, 0, Nt - 1)
                use_stored = self.dpdt.shape == self.p.shape and np.any(self.dpdt)
                if use_stored:
                    if waveform_rank == 4:
                        dp = self.dpdt[k, xg, sg, idx_clip]
                    else:
                        dp = self.dpdt[k][sg_full, idx_clip]
                else:
                    dp = self._compute_derivative_samples(
                        self.p, k, idx_clip, order=1,
                        waveform_rank=waveform_rank, xg=xg, sg=sg, sg_full=sg_full
                    )

                dp_eval += np.where(valid, dp, 0.0)
                count += valid.astype(np.float64)

            if window_mode == "mean":
                dp_eval = np.where(count > 0, dp_eval / np.maximum(count, 1.0), 0.0)
            elif window_mode != "sum":
                raise ValueError("window_mode must be 'mean' or 'sum'.")

            scale = -wk * dp_eval
            g[..., 0:3] += scale[..., None] * self.gradT[k]
            g[..., 3] += scale

        return g

    def precompute_curvature_matrices_at_tstar(
        self,
        phase_names: List[str],
        t0: float = 0.0,
        use_window: int = 2,
        window_mode: str = "mean",
    ) -> Array:
        """
        Return per-(source, station) curvature matrices based on the second
        time derivative evaluated near the frozen peak.

        For a shifted trace p(t - tau(theta)), the local peak curvature uses
        -p'' and the outer product of d tau / d theta.
        """
        del t0

        waveform_rank = self._waveform_rank()

        if self.t_star_idx is None:
            raise ValueError("t_star_idx is None. Call set_t_star_from_stack(...) first.")
        if not hasattr(self, "t_star_idx_raw"):
            raise ValueError("t_star_idx_raw is missing. Call build_shift_and_raw_indices(...) first.")

        ph_idx = self.phase_indices(phase_names)
        Ns, Nsta = self.Ns, self.Nsta
        Nt = self.p.shape[-1]

        J = np.zeros((Ns, Nsta, 4, 4), dtype=np.float64)
        half = int(use_window)

        xg = np.arange(Ns)[:, None]
        sg = np.arange(Nsta)[None, :]
        sg_full = np.broadcast_to(np.arange(Nsta, dtype=np.int64)[None, :], (Ns, Nsta))

        for k in ph_idx:
            wk = float(self.phases[k].weight)
            idx0 = self.t_star_idx_raw[k]
            base_valid = idx0 >= 0

            d2_eval = np.zeros((Ns, Nsta), dtype=np.float64)
            count = np.zeros((Ns, Nsta), dtype=np.float64)

            for off in range(-half, half + 1):
                idx = idx0 + off
                valid = base_valid & (idx >= 0) & (idx < Nt)
                idx_clip = np.clip(idx, 0, Nt - 1)
                d2 = self._compute_derivative_samples(
                    self.p, k, idx_clip, order=2,
                    waveform_rank=waveform_rank, xg=xg, sg=sg, sg_full=sg_full
                )

                d2_eval += np.where(valid, d2, 0.0)
                count += valid.astype(np.float64)

            if window_mode == "mean":
                d2_eval = np.where(count > 0, d2_eval / np.maximum(count, 1.0), 0.0)
            elif window_mode != "sum":
                raise ValueError("window_mode must be 'mean' or 'sum'.")

            # At a peak, p'' < 0, so -p'' is the positive curvature scale.
            curvature_scale = -wk * d2_eval
            v = np.concatenate([self.gradT[k], np.ones((Ns, Nsta, 1), dtype=np.float64)], axis=-1)
            J += curvature_scale[..., None, None] * np.einsum("...i,...j->...ij", v, v)

        return J

    def precompute_curvature_vectors_at_tstar(
        self,
        phase_names: List[str],
        t0: float = 0.0,
        use_window: int = 2,
        window_mode: str = "mean",
    ) -> Array:
        """
        Return per-(source, station) curvature vectors based on the second
        time derivative evaluated near the frozen peak.

        These vectors are defined so that
            h[x, s]^T h[x, s]
        reproduces the corresponding positive semidefinite curvature matrix.

        This provides a second-derivative analogue of the original `g` vectors
        and allows the cross-term D-opt criterion to be reused.
        """
        del t0

        waveform_rank = self._waveform_rank()

        if self.t_star_idx is None:
            raise ValueError("t_star_idx is None. Call set_t_star_from_stack(...) first.")
        if not hasattr(self, "t_star_idx_raw"):
            raise ValueError("t_star_idx_raw is missing. Call build_shift_and_raw_indices(...) first.")

        ph_idx = self.phase_indices(phase_names)
        Ns, Nsta = self.Ns, self.Nsta
        Nt = self.p.shape[-1]

        h = np.zeros((Ns, Nsta, 4), dtype=np.float64)
        half = int(use_window)

        xg = np.arange(Ns)[:, None]
        sg = np.arange(Nsta)[None, :]
        sg_full = np.broadcast_to(np.arange(Nsta, dtype=np.int64)[None, :], (Ns, Nsta))

        for k in ph_idx:
            wk = float(self.phases[k].weight)
            idx0 = self.t_star_idx_raw[k]
            base_valid = idx0 >= 0

            d2_eval = np.zeros((Ns, Nsta), dtype=np.float64)
            count = np.zeros((Ns, Nsta), dtype=np.float64)

            for off in range(-half, half + 1):
                idx = idx0 + off
                valid = base_valid & (idx >= 0) & (idx < Nt)
                idx_clip = np.clip(idx, 0, Nt - 1)
                d2 = self._compute_derivative_samples(
                    self.p, k, idx_clip, order=2,
                    waveform_rank=waveform_rank, xg=xg, sg=sg, sg_full=sg_full
                )

                d2_eval += np.where(valid, d2, 0.0)
                count += valid.astype(np.float64)

            if window_mode == "mean":
                d2_eval = np.where(count > 0, d2_eval / np.maximum(count, 1.0), 0.0)
            elif window_mode != "sum":
                raise ValueError("window_mode must be 'mean' or 'sum'.")

            # Keep only positive peak curvature contributions.
            curvature_scale = np.maximum(-wk * d2_eval, 0.0)
            amp = np.sqrt(curvature_scale)
            v = np.concatenate([self.gradT[k], np.ones((Ns, Nsta, 1), dtype=np.float64)], axis=-1)
            h += amp[..., None] * v

        return h


def build_multiphase_design(
    sources_xyz: Array,
    stations_xyz: Array,
    phases: List[PhaseSpec],
    dt: float,
    Nt: int,
    sigma2: float = 1.0,
    t_axis_start: float = 0.0,
) -> MultiPhaseDesign:
    sources_xyz = np.asarray(sources_xyz, dtype=np.float64)
    stations_xyz = np.asarray(stations_xyz, dtype=np.float64)
    t_axis = t_axis_start + dt * np.arange(Nt, dtype=np.float64)

    Nph = len(phases)
    Ns = sources_xyz.shape[0]
    Nsta = stations_xyz.shape[0]

    T = np.zeros((Nph, Ns, Nsta), dtype=np.float64)
    gradT = np.zeros((Nph, Ns, Nsta, 3), dtype=np.float64)

    for k, ph in enumerate(phases):
        Tk, gTk = _base.travel_time_and_gradient_constant_v(
            sources_xyz, stations_xyz, v=float(ph.v)
        )
        T[k] = Tk
        gradT[k] = gTk

    p = np.zeros((Nph, Nsta, Nt), dtype=np.float64)
    dpdt = _base.finite_difference_time_derivative(p, dt=dt)

    return MultiPhaseDesign(
        sources_xyz=sources_xyz,
        stations_xyz=stations_xyz,
        dt=dt,
        t_axis=t_axis,
        phases=phases,
        T=T,
        gradT=gradT,
        p=p,
        dpdt=dpdt,
        sigma2=sigma2,
    )


def greedy_d_opt_with_cross_terms(
    g: Array,
    K_select: int,
    sigma2: float = 1.0,
    prior: float = 1e-6,
    param_weights: Optional[Sequence[float]] = None,
) -> Tuple[List[int], Array]:
    """Greedy cross-term D-opt selection with input validation."""
    g = np.asarray(g, dtype=np.float64)
    if g.ndim != 3 or g.shape[-1] != 4:
        raise ValueError(f"Expected g with shape (Ns, Nsta, 4); got {g.shape}.")

    _, Nsta, _ = g.shape
    if K_select < 0:
        raise ValueError("K_select must be non-negative.")
    if K_select > Nsta:
        raise ValueError(f"K_select={K_select} exceeds the number of stations ({Nsta}).")

    g_weighted = weight_sensitivity_vectors(g, param_weights)
    return _base.greedy_d_opt_with_cross_terms(
        g_weighted, K_select=K_select, sigma2=sigma2, prior=prior
    )


def greedy_select_independent(
    J: Array,
    I0: Array,
    K_select: int,
    objective: str = "dopt",
    eps: float = 1e-12,
) -> Tuple[List[int], Array]:
    """Greedy independent-station selection with input validation."""
    J = np.asarray(J, dtype=np.float64)
    if J.ndim != 3 or J.shape[1] != J.shape[2]:
        raise ValueError(f"Expected J with shape (Nsta, d, d); got {J.shape}.")

    Nsta = J.shape[0]
    if K_select < 0:
        raise ValueError("K_select must be non-negative.")
    if K_select > Nsta:
        raise ValueError(f"K_select={K_select} exceeds the number of stations ({Nsta}).")

    return _base.greedy_select_independent(J, I0, K_select=K_select, objective=objective, eps=eps)


d_opt_score_logdet = _base.d_opt_score_logdet
finite_difference_time_derivative = _base.finite_difference_time_derivative
score_set_independent = _base.score_set_independent
travel_time_and_gradient_constant_v = _base.travel_time_and_gradient_constant_v
uncertainty_from_information = _base.uncertainty_from_information


def info_matrix_for_sensor_set_cross_terms(
    g: Array,                       # (Ns, Nsta, 4)
    sensors: Sequence[int],         # chosen station indices
    sigma2: float = 1.0,
    prior: float = 1e-6,
    source_indices: Optional[Sequence[int]] = None,
    param_weights: Optional[Sequence[float]] = None,
) -> Array:
    g = weight_sensitivity_vectors(np.asarray(g, dtype=np.float64), param_weights)
    return _base.info_matrix_for_sensor_set_cross_terms(
        g=g,
        sensors=sensors,
        sigma2=sigma2,
        prior=prior,
        source_indices=source_indices,
    )


def d_opt_score_for_sensor_set(
    g: Array,
    sensors: Sequence[int],
    sigma2: float = 1.0,
    prior: float = 1e-6,
    source_indices: Optional[Sequence[int]] = None,
    param_weights: Optional[Sequence[float]] = None,
) -> Tuple[float, Array]:
    I = info_matrix_for_sensor_set_cross_terms(
        g=g,
        sensors=sensors,
        sigma2=sigma2,
        prior=prior,
        source_indices=source_indices,
        param_weights=param_weights,
    )
    return d_opt_score_logdet(I), I


def d_opt_gain_add_station(
    g: Array,
    sensors: Sequence[int],
    candidate: int,
    sigma2: float = 1.0,
    prior: float = 1e-6,
    source_indices: Optional[Sequence[int]] = None,
    param_weights: Optional[Sequence[float]] = None,
) -> float:
    score0, _ = d_opt_score_for_sensor_set(
        g=g,
        sensors=sensors,
        sigma2=sigma2,
        prior=prior,
        source_indices=source_indices,
        param_weights=param_weights,
    )
    score1, _ = d_opt_score_for_sensor_set(
        g=g,
        sensors=list(sensors) + [candidate],
        sigma2=sigma2,
        prior=prior,
        source_indices=source_indices,
        param_weights=param_weights,
    )
    return score1 - score0


def precompute_station_info_independent(
    g: Array,
    sigma2: float = 1.0,
    prior: float = 1e-6,
    source_indices: Optional[Sequence[int]] = None,
    per_station_sigma2: Optional[Array] = None,
    param_weights: Optional[Sequence[float]] = None,
) -> Tuple[Array, Array]:
    g_weighted = weight_sensitivity_vectors(np.asarray(g, dtype=np.float64), param_weights)
    return _base.precompute_station_info_independent(
        g=g_weighted,
        sigma2=sigma2,
        prior=prior,
        source_indices=source_indices,
        per_station_sigma2=per_station_sigma2,
    )


def per_source_uncertainty_for_sensor_set(
    sources_xyz: Optional[Array],
    g: Array,                       # (Ns, Nsta, 4)
    sensors: Sequence[int],
    sigma2: float = 1.0,
    prior: float = 1e-6,
    conf: str = "95",
    aggregation: str = "local_cross_terms",
    local_radius: Optional[float] = None,
    local_k: Optional[int] = None,
) -> Dict[str, Array]:
    """
    Compute uncertainty diagnostics independently for each source cell.

    Supported aggregation modes:

    - "independent":
        I_i(A) = (1/sigma2) * sum_{s in A} g[i,s]^T g[i,s] + prior * I

      This is the appropriate source-by-source localization metric because
      each station contributes an independent sensitivity row for source i.

    - "cross_terms":
        I_i(A) = (1/sigma2) * G_i(A)^T G_i(A) + prior * I
        where G_i(A) = sum_{s in A} g[i,s]

      This mirrors the stacked design objective, but for a single source it can
      be nearly rank-1 and therefore produce very large prior-dominated
      uncertainties.

    - "local_cross_terms":
        I_i(A) = (1/sigma2) * sum_{j in N(i)} G_j(A)^T G_j(A) + prior * I
        where N(i) is a local neighborhood in the optimization source grid.

      This uses the source locations from the optimization grid to build a
      local curvature surrogate around each target source i.
    """
    g = np.asarray(g, dtype=np.float64)
    sensors = np.asarray(sensors, dtype=np.int64)

    if g.ndim != 3 or g.shape[-1] != 4:
        raise ValueError(f"Expected g with shape (Ns, Nsta, 4); got {g.shape}.")

    Ns, _, d = g.shape
    if d != 4:
        raise ValueError("The uncertainty helper expects 4 parameters: (x, y, z, t0).")

    G = np.zeros((Ns, d), dtype=np.float64)
    if sensors.size > 0:
        G = g[:, sensors, :].sum(axis=1)

    eye = np.eye(d, dtype=np.float64)
    if aggregation == "independent":
        if sensors.size == 0:
            I_per_source = prior * eye[None, :, :].repeat(Ns, axis=0)
        else:
            gs = g[:, sensors, :]  # (Ns, K, d)
            I_per_source = (1.0 / float(sigma2)) * np.einsum("nkd,nke->nde", gs, gs)
            I_per_source = I_per_source + prior * eye[None, :, :]
    elif aggregation == "cross_terms":
        I_per_source = (1.0 / float(sigma2)) * np.einsum("ni,nj->nij", G, G) + prior * eye[None, :, :]
    elif aggregation == "local_cross_terms":
        if sources_xyz is None:
            raise ValueError("sources_xyz is required when aggregation='local_cross_terms'.")
        sources_xyz = np.asarray(sources_xyz, dtype=np.float64)
        if sources_xyz.shape[0] != Ns or sources_xyz.shape[1] < 2:
            raise ValueError(
                f"sources_xyz must have shape (Ns, >=2) matching g; got {sources_xyz.shape}."
            )

        xy = sources_xyz[:, :2]
        dxy = xy[:, None, :] - xy[None, :, :]
        dist = np.linalg.norm(dxy, axis=-1)

        if local_radius is None and local_k is None:
            finite = dist[np.triu_indices(Ns, k=1)]
            finite = finite[finite > 0]
            if finite.size == 0:
                local_radius = 0.0
            else:
                local_radius = 1.5 * float(np.min(finite))

        I_per_source = np.zeros((Ns, d, d), dtype=np.float64)
        GG = np.einsum("ni,nj->nij", G, G)

        for i in range(Ns):
            if local_radius is not None:
                mask = dist[i] <= float(local_radius)
            else:
                k_use = int(local_k) if local_k is not None else 1
                order = np.argsort(dist[i])
                mask = np.zeros(Ns, dtype=bool)
                mask[order[: max(k_use, 1)]] = True

            if not np.any(mask):
                mask[i] = True

            I_per_source[i] = (1.0 / float(sigma2)) * GG[mask].sum(axis=0) + prior * eye
    else:
        raise ValueError("aggregation must be 'independent', 'cross_terms', or 'local_cross_terms'.")

    horizontal_major = np.full(Ns, np.nan, dtype=np.float64)
    horizontal_minor = np.full(Ns, np.nan, dtype=np.float64)
    horizontal_area = np.full(Ns, np.nan, dtype=np.float64)
    sigma_z = np.full(Ns, np.nan, dtype=np.float64)
    sigma_t0 = np.full(Ns, np.nan, dtype=np.float64)
    logdet = np.full(Ns, -np.inf, dtype=np.float64)

    for i in range(Ns):
        I_i = I_per_source[i]
        sgn, ld = np.linalg.slogdet(I_i + 1e-12 * eye)
        if sgn > 0:
            logdet[i] = float(ld)
        unc = uncertainty_from_information(I_i, conf=conf)
        horizontal_major[i], horizontal_minor[i] = unc["semi_axes_xy"]
        horizontal_area[i] = np.pi * horizontal_major[i] * horizontal_minor[i]
        sigma_z[i] = unc["sigma_z"]
        sigma_t0[i] = unc["sigma_t0"]

    return {
        "I_per_source": I_per_source,
        "horizontal_major": horizontal_major,
        "horizontal_minor": horizontal_minor,
        "horizontal_area": horizontal_area,
        "sigma_z": sigma_z,
        "sigma_t0": sigma_t0,
        "logdet": logdet,
        "conf": np.array([conf] * Ns, dtype=object),
        "aggregation": np.array([aggregation] * Ns, dtype=object),
    }


def precompute_station_info_from_curvature_matrices(
    Jxs: Array,                           # (Ns, Nsta, 4, 4)
    prior: float = 1e-6,
    source_indices: Optional[Sequence[int]] = None,
    param_weights: Optional[Sequence[float]] = None,
) -> Tuple[Array, Array]:
    """
    Collapse per-(source, station) curvature matrices into per-station
    information matrices for greedy independent selection.
    """
    Jxs = np.asarray(Jxs, dtype=np.float64)
    if Jxs.ndim != 4 or Jxs.shape[-1] != Jxs.shape[-2]:
        raise ValueError(f"Expected Jxs with shape (Ns, Nsta, d, d); got {Jxs.shape}.")

    if source_indices is None:
        J = Jxs.sum(axis=0)
    else:
        src = np.asarray(source_indices, dtype=np.int64)
        J = Jxs[src].sum(axis=0)

    J = weight_information_matrices(J, param_weights)
    d = J.shape[-1]
    I0 = prior * np.eye(d, dtype=np.float64)
    return J, I0


def per_source_uncertainty_from_curvature_vectors(
    sources_xyz: Optional[Array],
    h: Array,                        # (Ns, Nsta, 4)
    sensors: Sequence[int],
    sigma2: float = 1.0,
    prior: float = 1e-6,
    conf: str = "95",
    aggregation: str = "local_cross_terms",
    local_radius: Optional[float] = None,
    local_k: Optional[int] = None,
) -> Dict[str, Array]:
    """
    Compute per-source uncertainty from second-derivative curvature vectors.

    Supported aggregation modes:

    - "independent":
        I_i(A) = (1/sigma2) * sum_{s in A} h[i,s]^T h[i,s] + prior * I

    - "cross_terms":
        I_i(A) = (1/sigma2) * H_i(A)^T H_i(A) + prior * I
        where H_i(A) = sum_{s in A} h[i,s]

    - "local_cross_terms":
        I_i(A) = (1/sigma2) * sum_{j in N(i)} H_j(A)^T H_j(A) + prior * I
    """
    return per_source_uncertainty_for_sensor_set(
        sources_xyz=sources_xyz,
        g=h,
        sensors=sensors,
        sigma2=sigma2,
        prior=prior,
        conf=conf,
        aggregation=aggregation,
        local_radius=local_radius,
        local_k=local_k,
    )


def per_source_uncertainty_from_curvature_matrices(
    sources_xyz: Optional[Array],
    Jxs: Array,                      # (Ns, Nsta, 4, 4)
    sensors: Sequence[int],
    prior: float = 1e-6,
    conf: str = "95",
    aggregation: str = "local",
    local_radius: Optional[float] = None,
    local_k: Optional[int] = None,
) -> Dict[str, Array]:
    """
    Compute per-source uncertainty from second-derivative curvature matrices.

    Supported aggregation modes:

    - "point":
        I_i(A) = sum_{s in A} Jxs[i, s] + prior * I

    - "local":
        I_i(A) = sum_{j in N(i)} sum_{s in A} Jxs[j, s] + prior * I

      This uses the optimization source grid to build a local curvature proxy
      around each target source.
    """
    Jxs = np.asarray(Jxs, dtype=np.float64)
    sensors = np.asarray(sensors, dtype=np.int64)

    if Jxs.ndim != 4 or Jxs.shape[-1] != Jxs.shape[-2]:
        raise ValueError(f"Expected Jxs with shape (Ns, Nsta, d, d); got {Jxs.shape}.")

    Ns, _, d, _ = Jxs.shape
    eye = np.eye(d, dtype=np.float64)

    if sensors.size == 0:
        per_source_station_sum = np.zeros((Ns, d, d), dtype=np.float64)
    else:
        per_source_station_sum = Jxs[:, sensors, :, :].sum(axis=1)

    if aggregation == "point":
        I_per_source = per_source_station_sum + prior * eye[None, :, :]
    elif aggregation == "local":
        if sources_xyz is None:
            raise ValueError("sources_xyz is required when aggregation='local'.")
        sources_xyz = np.asarray(sources_xyz, dtype=np.float64)
        if sources_xyz.shape[0] != Ns or sources_xyz.shape[1] < 2:
            raise ValueError(
                f"sources_xyz must have shape (Ns, >=2) matching Jxs; got {sources_xyz.shape}."
            )

        xy = sources_xyz[:, :2]
        dxy = xy[:, None, :] - xy[None, :, :]
        dist = np.linalg.norm(dxy, axis=-1)

        if local_radius is None and local_k is None:
            finite = dist[np.triu_indices(Ns, k=1)]
            finite = finite[finite > 0]
            if finite.size == 0:
                local_radius = 0.0
            else:
                local_radius = 1.5 * float(np.min(finite))

        I_per_source = np.zeros((Ns, d, d), dtype=np.float64)
        for i in range(Ns):
            if local_radius is not None:
                mask = dist[i] <= float(local_radius)
            else:
                k_use = int(local_k) if local_k is not None else 1
                order = np.argsort(dist[i])
                mask = np.zeros(Ns, dtype=bool)
                mask[order[: max(k_use, 1)]] = True

            if not np.any(mask):
                mask[i] = True

            I_per_source[i] = per_source_station_sum[mask].sum(axis=0) + prior * eye
    else:
        raise ValueError("aggregation must be 'point' or 'local'.")

    horizontal_major = np.full(Ns, np.nan, dtype=np.float64)
    horizontal_minor = np.full(Ns, np.nan, dtype=np.float64)
    horizontal_area = np.full(Ns, np.nan, dtype=np.float64)
    sigma_z = np.full(Ns, np.nan, dtype=np.float64)
    sigma_t0 = np.full(Ns, np.nan, dtype=np.float64)
    logdet = np.full(Ns, -np.inf, dtype=np.float64)

    for i in range(Ns):
        I_i = I_per_source[i]
        sgn, ld = np.linalg.slogdet(I_i + 1e-12 * eye)
        if sgn > 0:
            logdet[i] = float(ld)
        unc = uncertainty_from_information(I_i, conf=conf)
        horizontal_major[i], horizontal_minor[i] = unc["semi_axes_xy"]
        horizontal_area[i] = np.pi * horizontal_major[i] * horizontal_minor[i]
        sigma_z[i] = unc["sigma_z"]
        sigma_t0[i] = unc["sigma_t0"]

    return {
        "I_per_source": I_per_source,
        "horizontal_major": horizontal_major,
        "horizontal_minor": horizontal_minor,
        "horizontal_area": horizontal_area,
        "sigma_z": sigma_z,
        "sigma_t0": sigma_t0,
        "logdet": logdet,
        "conf": np.array([conf] * Ns, dtype=object),
        "aggregation": np.array([aggregation] * Ns, dtype=object),
    }


def reshape_source_metric_to_grid(
    sources_xyz: Array,
    values: Array,
    fill_value: float = np.nan,
) -> Tuple[Array, Array, Array]:
    """
    Reshape a per-source quantity onto a rectilinear x-y grid for pcolormesh.

    Returns:
      Xg, Yg, Vg with shape (Ny, Nx)

    Source locations that are not present in the rectilinear grid remain `fill_value`.
    """
    sources_xyz = np.asarray(sources_xyz, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)

    if sources_xyz.ndim != 2 or sources_xyz.shape[1] < 2:
        raise ValueError(f"Expected sources_xyz with shape (Ns, >=2); got {sources_xyz.shape}.")
    if values.shape[0] != sources_xyz.shape[0]:
        raise ValueError("values must have one entry per source.")

    xs = np.unique(sources_xyz[:, 0])
    ys = np.unique(sources_xyz[:, 1])
    Xg, Yg = np.meshgrid(xs, ys)
    Vg = np.full(Xg.shape, fill_value, dtype=np.float64)

    x_to_ix = {float(x): ix for ix, x in enumerate(xs)}
    y_to_iy = {float(y): iy for iy, y in enumerate(ys)}

    for (x, y), val in zip(sources_xyz[:, :2], values):
        Vg[y_to_iy[float(y)], x_to_ix[float(x)]] = val

    return Xg, Yg, Vg


def _build_local_reverse_neighborhoods(
    sources_xyz: Array,
    local_radius: Optional[float] = None,
    local_k: Optional[int] = None,
) -> Tuple[List[Array], Array]:
    """
    Build reverse neighborhoods for local source aggregation.

    Returns:
      reverse_neighbors[j]: target source indices i such that j in N(i)
      dist: pairwise x-y distances
    """
    sources_xyz = np.asarray(sources_xyz, dtype=np.float64)
    Ns = sources_xyz.shape[0]
    xy = sources_xyz[:, :2]
    dxy = xy[:, None, :] - xy[None, :, :]
    dist = np.linalg.norm(dxy, axis=-1)

    if local_radius is None and local_k is None:
        finite = dist[np.triu_indices(Ns, k=1)]
        finite = finite[finite > 0]
        if finite.size == 0:
            local_radius = 0.0
        else:
            local_radius = 1.5 * float(np.min(finite))

    reverse_neighbors: List[List[int]] = [[] for _ in range(Ns)]

    for i in range(Ns):
        if local_radius is not None:
            nbr = np.where(dist[i] <= float(local_radius))[0]
        else:
            k_use = int(local_k) if local_k is not None else 1
            nbr = np.argsort(dist[i])[: max(k_use, 1)]

        if nbr.size == 0:
            nbr = np.array([i], dtype=np.int64)

        for j in nbr:
            reverse_neighbors[int(j)].append(i)

    reverse_neighbors_arr = [
        np.asarray(v, dtype=np.int64) if len(v) > 0 else np.array([], dtype=np.int64)
        for v in reverse_neighbors
    ]
    return reverse_neighbors_arr, dist


def _uncertainty_stats_from_information_stack(
    I_per_source: Array,            # (Ns, 4, 4)
    conf: str = "95",
) -> Dict[str, Array]:
    """
    Vectorized uncertainty summaries from a stack of 4x4 information matrices.
    """
    I_per_source = np.asarray(I_per_source, dtype=np.float64)
    Ns = I_per_source.shape[0]
    eye = np.eye(I_per_source.shape[-1], dtype=np.float64)
    C = np.linalg.inv(I_per_source + 1e-12 * eye[None, :, :])

    std = np.sqrt(np.maximum(np.diagonal(C, axis1=-2, axis2=-1), 0.0))

    Cxy = C[:, :2, :2]
    w, _ = np.linalg.eigh(Cxy)
    w = np.sort(w, axis=-1)

    if conf == "1sigma":
        chi2 = 2.295749
        k_1d = 1.0
    elif conf == "95":
        chi2 = 5.991465
        k_1d = 1.959964
    else:
        raise ValueError("conf must be '1sigma' or '95'")

    horizontal_minor = np.sqrt(np.maximum(chi2 * w[:, 0], 0.0))
    horizontal_major = np.sqrt(np.maximum(chi2 * w[:, 1], 0.0))
    horizontal_area = np.pi * horizontal_major * horizontal_minor
    sigma_z = std[:, 2]
    sigma_t0 = std[:, 3]

    sgn, ld = np.linalg.slogdet(I_per_source + 1e-12 * eye[None, :, :])
    logdet = np.where(sgn > 0, ld, -np.inf)

    return {
        "horizontal_major": horizontal_major,
        "horizontal_minor": horizontal_minor,
        "horizontal_area": horizontal_area,
        "sigma_z": sigma_z,
        "sigma_t0": sigma_t0,
        "logdet": logdet,
        "conf": np.array([conf] * Ns, dtype=object),
        "C": C,
        "z_interval": np.stack([-k_1d * sigma_z, k_1d * sigma_z], axis=-1),
        "t0_interval": np.stack([-k_1d * sigma_t0, k_1d * sigma_t0], axis=-1),
    }


def _reduce_metric(values: Array, reducer: str) -> float:
    values = np.asarray(values, dtype=np.float64)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return np.inf

    reducer = reducer.lower()
    if reducer == "mean":
        return float(np.mean(finite))
    if reducer == "median":
        return float(np.median(finite))
    if reducer == "max":
        return float(np.max(finite))
    if reducer.startswith("p"):
        q = float(reducer[1:])
        return float(np.percentile(finite, q))
    raise ValueError("reducer must be 'mean', 'median', 'max', or like 'p90'.")


def greedy_select_by_uncertainty_from_curvature_vectors(
    sources_xyz: Array,
    h: Array,                        # (Ns, Nsta, 4)
    K_select: int,
    sigma2: float = 1.0,
    prior: float = 1e-6,
    conf: str = "95",
    aggregation: str = "local_cross_terms",
    local_radius: Optional[float] = None,
    local_k: Optional[int] = None,
    spatial_metric: str = "area",    # area | major | minor
    spatial_reducer: str = "mean",   # mean | median | max | p90 ...
    spatial_weight: float = 1.0,
    timing_reducer: str = "mean",
    timing_weight: float = 0.0,
    param_weights: Optional[Sequence[float]] = None,
    verbose: bool = False,
) -> Tuple[List[int], Array, Dict[str, Array]]:
    """
    Greedy selection that directly minimizes uncertainty summaries derived from
    the curvature-vector local uncertainty metric.

    This is designed to align the optimization target with the plotted
    uncertainty statistics.
    """
    h = weight_sensitivity_vectors(np.asarray(h, dtype=np.float64), param_weights)
    Ns, Nsta, d = h.shape
    if d != 4:
        raise ValueError(f"Expected h with shape (Ns, Nsta, 4); got {h.shape}.")
    if K_select < 0 or K_select > Nsta:
        raise ValueError(f"K_select must be in [0, {Nsta}]; got {K_select}.")
    if spatial_metric not in {"area", "major", "minor"}:
        raise ValueError("spatial_metric must be 'area', 'major', or 'minor'.")
    if spatial_weight < 0 or timing_weight < 0:
        raise ValueError("spatial_weight and timing_weight must be non-negative.")
    if spatial_weight == 0 and timing_weight == 0:
        raise ValueError("At least one of spatial_weight or timing_weight must be positive.")

    invsig2 = 1.0 / float(sigma2)
    eye = np.eye(d, dtype=np.float64)

    H = np.zeros((Ns, d), dtype=np.float64)
    I_current = np.repeat((prior * eye)[None, :, :], Ns, axis=0)

    reverse_neighbors: Optional[List[Array]] = None
    if aggregation == "local_cross_terms":
        reverse_neighbors, _ = _build_local_reverse_neighborhoods(
            sources_xyz, local_radius=local_radius, local_k=local_k
        )
    elif aggregation not in {"cross_terms", "independent"}:
        raise ValueError("aggregation must be 'independent', 'cross_terms', or 'local_cross_terms'.")

    chosen: List[int] = []
    remaining = list(range(Nsta))
    score_history: List[float] = []

    def score_from_stats(stats: Dict[str, Array]) -> float:
        score = 0.0
        if spatial_weight > 0:
            score += spatial_weight * _reduce_metric(stats[f"horizontal_{spatial_metric}"], spatial_reducer)
        if timing_weight > 0:
            score += timing_weight * _reduce_metric(stats["sigma_t0"], timing_reducer)
        return float(score)

    current_stats = _uncertainty_stats_from_information_stack(I_current, conf=conf)

    for it in range(K_select):
        best = None
        best_score = np.inf
        best_I = None
        best_stats = None
        best_H = None

        for c in remaining:
            hc = h[:, c, :]  # (Ns,4)

            if aggregation == "independent":
                dI = invsig2 * np.einsum("ni,nj->nij", hc, hc)
                I_candidate = I_current + dI
                H_candidate = H
            else:
                cross = invsig2 * np.einsum("ni,nj->nij", H, hc)
                self_term = invsig2 * np.einsum("ni,nj->nij", hc, hc)
                delta = cross + np.swapaxes(cross, -1, -2) + self_term

                if aggregation == "cross_terms":
                    I_candidate = I_current + delta
                else:
                    I_delta = np.zeros_like(I_current)
                    assert reverse_neighbors is not None
                    for j in range(Ns):
                        targets = reverse_neighbors[j]
                        if targets.size > 0:
                            I_delta[targets] += delta[j]
                    I_candidate = I_current + I_delta

                H_candidate = H + hc

            stats_candidate = _uncertainty_stats_from_information_stack(I_candidate, conf=conf)
            score = score_from_stats(stats_candidate)

            if score < best_score:
                best_score = score
                best = c
                best_I = I_candidate
                best_stats = stats_candidate
                best_H = H_candidate

        if best is None or best_I is None or best_stats is None or best_H is None:
            break

        chosen.append(best)
        remaining.remove(best)
        I_current = best_I
        current_stats = best_stats
        H = best_H
        score_history.append(best_score)

        if verbose:
            print(f"Iter {it+1}: pick station {best}, uncertainty score={best_score:.6f}")

    current_stats["I_per_source"] = I_current
    current_stats["objective_value"] = float(score_from_stats(current_stats))
    current_stats["objective_history"] = np.asarray(score_history, dtype=np.float64)
    return chosen, I_current, current_stats


def plot_uncertainty_maps_for_sensor_set(
    sources_xyz: Array,
    stations_xyz: Array,
    g: Array,                       # (Ns, Nsta, 4)
    sensors: Sequence[int],
    sigma2: float = 1.0,
    prior: float = 1e-6,
    conf: str = "95",
    aggregation: str = "local_cross_terms",
    local_radius: Optional[float] = None,
    local_k: Optional[int] = None,
    horizontal_metric: str = "major",
    cmap_horizontal: str = "viridis",
    cmap_timing: str = "magma",
    bins: int = 24,
    fig: Optional[plt.Figure] = None,
) -> Tuple[plt.Figure, Dict[str, object]]:
    """
    Plot two source-wise uncertainty maps for a chosen sensor set:

    - left: horizontal location uncertainty
    - right: timing uncertainty (sigma_t0)

    Each map also gets a 1D uncertainty histogram above it.
    """
    sensors = np.asarray(sensors, dtype=np.int64)
    stats = per_source_uncertainty_for_sensor_set(
        sources_xyz=sources_xyz,
        g=g,
        sensors=sensors,
        sigma2=sigma2,
        prior=prior,
        conf=conf,
        aggregation=aggregation,
        local_radius=local_radius,
        local_k=local_k,
    )

    metric_map = {
        "major": ("horizontal_major", "semi-axis (m)"),
        "minor": ("horizontal_minor", "semi-axis (m)"),
        "area": ("horizontal_area", "area (m^2)"),
    }
    if horizontal_metric not in metric_map:
        raise ValueError("horizontal_metric must be 'major', 'minor', or 'area'.")

    horizontal_key, horizontal_label = metric_map[horizontal_metric]
    horizontal_values = stats[horizontal_key]
    timing_values = stats["sigma_t0"]

    Xh, Yh, Hgrid = reshape_source_metric_to_grid(sources_xyz, horizontal_values)
    Xt, Yt, Tgrid = reshape_source_metric_to_grid(sources_xyz, timing_values)

    if fig is None:
        fig = plt.figure(figsize=(14, 8))

    gs = gridspec.GridSpec(
        2, 2, figure=fig, height_ratios=[1.0, 4.0], hspace=0.15, wspace=0.22
    )
    ax_hist_h = fig.add_subplot(gs[0, 0])
    ax_map_h = fig.add_subplot(gs[1, 0])
    ax_hist_t = fig.add_subplot(gs[0, 1])
    ax_map_t = fig.add_subplot(gs[1, 1])

    def _plot_hist(ax: plt.Axes, values: Array, title: str, color: str) -> None:
        finite = values[np.isfinite(values)]
        ax.hist(finite, bins=bins, color=color, alpha=0.85, edgecolor="white")
        ax.set_title(title)
        ax.set_ylabel("Count")
        ax.grid(alpha=0.2)

    def _plot_map(ax: plt.Axes, values: Array, cmap: str, title: str) -> object:
        finite = np.isfinite(values)
        mesh = ax.scatter(
            sources_xyz[finite, 0],
            sources_xyz[finite, 1],
            c=values[finite],
            cmap=cmap,
            s=42,
            marker="s",
            linewidths=0,
        )
        ax.scatter(stations_xyz[:, 0], stations_xyz[:, 1], marker="^", s=45, c="0.65", label="Candidates")
        if sensors.size > 0:
            ax.scatter(
                stations_xyz[sensors, 0],
                stations_xyz[sensors, 1],
                marker="^",
                s=70,
                c="tab:cyan",
                edgecolors="black",
                linewidths=0.5,
                label="Chosen",
            )
        ax.set_title(title)
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        ax.grid(alpha=0.2)
        ax.legend(loc="best")
        return mesh

    _plot_hist(
        ax_hist_h,
        horizontal_values,
        f"{conf} horizontal {horizontal_metric} {horizontal_label} ({aggregation})",
        color="tab:green",
    )
    _plot_hist(
        ax_hist_t,
        timing_values,
        f"Origin-time uncertainty ({aggregation})",
        color="tab:orange",
    )

    mesh_h = _plot_map(
        ax_map_h,
        horizontal_values,
        cmap_horizontal,
        f"{conf} horizontal {horizontal_metric} {horizontal_label} ({aggregation})",
    )
    mesh_t = _plot_map(
        ax_map_t,
        timing_values,
        cmap_timing,
        f"Timing uncertainty sigma_t0 (s, {aggregation})",
    )

    cbar_h = fig.colorbar(mesh_h, ax=ax_map_h, shrink=0.88)
    cbar_h.set_label(f"{conf} horizontal {horizontal_metric} {horizontal_label}")
    cbar_t = fig.colorbar(mesh_t, ax=ax_map_t, shrink=0.88)
    cbar_t.set_label("sigma_t0 (s)")

    ax_hist_h.set_xlabel(horizontal_label)
    ax_hist_t.set_xlabel("Uncertainty (s)")

    results = {
        "figure": fig,
        "axes": {
            "hist_horizontal": ax_hist_h,
            "map_horizontal": ax_map_h,
            "hist_timing": ax_hist_t,
            "map_timing": ax_map_t,
        },
        "stats": stats,
        "horizontal_grid": (Xh, Yh, Hgrid),
        "timing_grid": (Xt, Yt, Tgrid),
    }
    return fig, results


def plot_uncertainty_maps_from_curvature(
    sources_xyz: Array,
    stations_xyz: Array,
    Jxs: Array,                      # (Ns, Nsta, 4, 4)
    sensors: Sequence[int],
    prior: float = 1e-6,
    conf: str = "95",
    aggregation: str = "local",
    local_radius: Optional[float] = None,
    local_k: Optional[int] = None,
    horizontal_metric: str = "major",
    cmap_horizontal: str = "viridis",
    cmap_timing: str = "magma",
    bins: int = 24,
    fig: Optional[plt.Figure] = None,
) -> Tuple[plt.Figure, Dict[str, object]]:
    """
    Plot uncertainty maps from second-derivative curvature matrices.
    """
    sensors = np.asarray(sensors, dtype=np.int64)
    stats = per_source_uncertainty_from_curvature_matrices(
        sources_xyz=sources_xyz,
        Jxs=Jxs,
        sensors=sensors,
        prior=prior,
        conf=conf,
        aggregation=aggregation,
        local_radius=local_radius,
        local_k=local_k,
    )

    metric_map = {
        "major": ("horizontal_major", "semi-axis (m)"),
        "minor": ("horizontal_minor", "semi-axis (m)"),
        "area": ("horizontal_area", "area (m^2)"),
    }
    if horizontal_metric not in metric_map:
        raise ValueError("horizontal_metric must be 'major', 'minor', or 'area'.")

    horizontal_key, horizontal_label = metric_map[horizontal_metric]
    horizontal_values = stats[horizontal_key]
    timing_values = stats["sigma_t0"]

    if fig is None:
        fig = plt.figure(figsize=(14, 8))

    gs = gridspec.GridSpec(
        2, 2, figure=fig, height_ratios=[1.0, 4.0], hspace=0.15, wspace=0.22
    )
    ax_hist_h = fig.add_subplot(gs[0, 0])
    ax_map_h = fig.add_subplot(gs[1, 0])
    ax_hist_t = fig.add_subplot(gs[0, 1])
    ax_map_t = fig.add_subplot(gs[1, 1])

    def _plot_hist(ax: plt.Axes, values: Array, title: str, color: str) -> None:
        finite = values[np.isfinite(values)]
        ax.hist(finite, bins=bins, color=color, alpha=0.85, edgecolor="white")
        ax.set_title(title)
        ax.set_ylabel("Count")
        ax.grid(alpha=0.2)

    def _plot_map(ax: plt.Axes, values: Array, cmap: str, title: str) -> object:
        finite = np.isfinite(values)
        mesh = ax.scatter(
            sources_xyz[finite, 0],
            sources_xyz[finite, 1],
            c=values[finite],
            cmap=cmap,
            s=42,
            marker="s",
            linewidths=0,
        )
        ax.scatter(stations_xyz[:, 0], stations_xyz[:, 1], marker="^", s=45, c="0.65", label="Candidates")
        if sensors.size > 0:
            ax.scatter(
                stations_xyz[sensors, 0],
                stations_xyz[sensors, 1],
                marker="^",
                s=70,
                c="tab:cyan",
                edgecolors="black",
                linewidths=0.5,
                label="Chosen",
            )
        ax.set_title(title)
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        ax.grid(alpha=0.2)
        ax.legend(loc="best")
        return mesh

    _plot_hist(
        ax_hist_h,
        horizontal_values,
        f"{conf} horizontal {horizontal_metric} {horizontal_label} (curvature, {aggregation})",
        color="tab:green",
    )
    _plot_hist(
        ax_hist_t,
        timing_values,
        f"Origin-time uncertainty (curvature, {aggregation})",
        color="tab:orange",
    )

    mesh_h = _plot_map(
        ax_map_h,
        horizontal_values,
        cmap_horizontal,
        f"{conf} horizontal {horizontal_metric} {horizontal_label} (curvature/{aggregation})",
    )
    mesh_t = _plot_map(
        ax_map_t,
        timing_values,
        cmap_timing,
        f"Timing uncertainty sigma_t0 (s, curvature/{aggregation})",
    )

    cbar_h = fig.colorbar(mesh_h, ax=ax_map_h, shrink=0.88)
    cbar_h.set_label(f"{conf} horizontal {horizontal_metric} {horizontal_label}")
    cbar_t = fig.colorbar(mesh_t, ax=ax_map_t, shrink=0.88)
    cbar_t.set_label("sigma_t0 (s)")

    ax_hist_h.set_xlabel(horizontal_label)
    ax_hist_t.set_xlabel("Uncertainty (s)")

    results = {
        "figure": fig,
        "axes": {
            "hist_horizontal": ax_hist_h,
            "map_horizontal": ax_map_h,
            "hist_timing": ax_hist_t,
            "map_timing": ax_map_t,
        },
        "stats": stats,
    }
    return fig, results


def plot_uncertainty_maps_from_curvature_vectors(
    sources_xyz: Array,
    stations_xyz: Array,
    h: Array,                        # (Ns, Nsta, 4)
    sensors: Sequence[int],
    sigma2: float = 1.0,
    prior: float = 1e-6,
    conf: str = "95",
    aggregation: str = "local_cross_terms",
    local_radius: Optional[float] = None,
    local_k: Optional[int] = None,
    horizontal_metric: str = "major",
    cmap_horizontal: str = "viridis",
    cmap_timing: str = "magma",
    bins_spatial: int = 24,
    bins_t0: int = 24,
    fig: Optional[plt.Figure] = None,
) -> Tuple[plt.Figure, Dict[str, object]]:
    """
    Plot uncertainty maps from second-derivative curvature vectors, including
    the cross-term aggregation modes.
    """
    sensors = np.asarray(sensors, dtype=np.int64)
    stats = per_source_uncertainty_from_curvature_vectors(
        sources_xyz=sources_xyz,
        h=h,
        sensors=sensors,
        sigma2=sigma2,
        prior=prior,
        conf=conf,
        aggregation=aggregation,
        local_radius=local_radius,
        local_k=local_k,
    )

    metric_map = {
        "major": ("horizontal_major", "semi-axis (m)"),
        "minor": ("horizontal_minor", "semi-axis (m)"),
        "area": ("horizontal_area", "area (m^2)"),
    }
    if horizontal_metric not in metric_map:
        raise ValueError("horizontal_metric must be 'major', 'minor', or 'area'.")

    horizontal_key, horizontal_label = metric_map[horizontal_metric]
    horizontal_values = stats[horizontal_key]
    timing_values = stats["sigma_t0"]

    if fig is None:
        fig = plt.figure(figsize=(14, 8))

    gs = gridspec.GridSpec(
        2, 2, figure=fig, height_ratios=[1.0, 4.0], hspace=0.15, wspace=0.22
    )
    ax_hist_h = fig.add_subplot(gs[0, 0])
    ax_map_h = fig.add_subplot(gs[1, 0])
    ax_hist_t = fig.add_subplot(gs[0, 1])
    ax_map_t = fig.add_subplot(gs[1, 1])

    def _plot_hist(ax: plt.Axes, values: Array, title: str, color: str, bins) -> None:
        finite = values[np.isfinite(values)]
        #print(finite)
        ax.hist(finite, bins=bins, color=color, alpha=0.85, edgecolor="white")
        ax.set_title(title)
        ax.set_ylabel("Count")
        ax.grid(alpha=0.2)

    def _plot_map(ax: plt.Axes, values: Array, cmap: str, title: str) -> object:
        finite = np.isfinite(values)
        mesh = ax.scatter(
            sources_xyz[finite, 0],
            sources_xyz[finite, 1],
            c=values[finite],
            cmap=cmap,
            s=42,
            marker="s",
            linewidths=0,
        )
        ax.scatter(stations_xyz[:, 0], stations_xyz[:, 1], marker="^", s=45, c="0.65", label="Candidates")
        if sensors.size > 0:
            ax.scatter(
                stations_xyz[sensors, 0],
                stations_xyz[sensors, 1],
                marker="^",
                s=70,
                c="tab:cyan",
                edgecolors="black",
                linewidths=0.5,
                label="Chosen",
            )
        ax.set_title(title)
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        ax.grid(alpha=0.2)
        ax.legend(loc="best")
        return mesh

    _plot_hist(
        ax_hist_h,
        horizontal_values,
        f"{conf} horizontal {horizontal_metric} {horizontal_label} (curv vec, {aggregation})",
        color="tab:green", 
        bins=bins_spatial
    )
    _plot_hist(
        ax_hist_t,
        timing_values,
        f"Origin-time uncertainty (curv vec, {aggregation})",
        color="tab:orange", 
        bins=bins_t0
    )

    mesh_h = _plot_map(
        ax_map_h,
        horizontal_values,
        cmap_horizontal,
        f"{conf} horizontal {horizontal_metric} {horizontal_label} (curv vec/{aggregation})",
    )
    mesh_t = _plot_map(
        ax_map_t,
        timing_values,
        cmap_timing,
        f"Timing uncertainty sigma_t0 (s, curv vec/{aggregation})",
    )

    cbar_h = fig.colorbar(mesh_h, ax=ax_map_h, shrink=0.88)
    cbar_h.set_label(f"{conf} horizontal {horizontal_metric} {horizontal_label}")
    cbar_t = fig.colorbar(mesh_t, ax=ax_map_t, shrink=0.88)
    cbar_t.set_label("sigma_t0 (s)")

    ax_hist_h.set_xlabel(horizontal_label)
    ax_hist_t.set_xlabel("Uncertainty (s)")

    results = {
        "figure": fig,
        "axes": {
            "hist_horizontal": ax_hist_h,
            "map_horizontal": ax_map_h,
            "hist_timing": ax_hist_t,
            "map_timing": ax_map_t,
        },
        "stats": stats,
    }
    return fig, results
