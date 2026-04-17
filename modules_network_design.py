"""
Multiphase greedy sensor placement with CROSS TERMS (sum-stacking, frozen peak)

Key points:
- You stack probability time series by SUM over stations and phases (no product).
- You compute a Gauss–Newton / sensitivity "information" matrix for theta=(x,y,z,t0).
- You keep a frozen peak time t*_x per source cell x (computed from a seed station set).
- You precompute per-(source, station) Jacobians g_{x,s} (already summed over phases).
- CROSS TERMS are included by maintaining G_x = sum_{s in A} g_{x,s} (vector per source).
  Then I(A) = sum_x (1/sigma2) * G_x^T G_x.
  This implicitly includes cross terms between stations.

This script is fully self-contained (synthetic Gaussian detections per phase).
Replace design.p[k, s, :] with your real per-phase per-station probability traces if desired.
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple
import numpy as np


Array = np.ndarray


# -----------------------------
# Helpers
# -----------------------------

def finite_difference_time_derivative(p: Array, dt: float) -> Array:
    """Central difference derivative along last axis. p shape (..., Nt)."""
    dp = np.empty_like(p, dtype=np.float64)
    dp[..., 0] = (p[..., 1] - p[..., 0]) / dt
    dp[..., -1] = (p[..., -1] - p[..., -2]) / dt
    dp[..., 1:-1] = (p[..., 2:] - p[..., :-2]) / (2.0 * dt)
    return dp


def travel_time_and_gradient_constant_v(
    sources_xyz: Array, stations_xyz: Array, v: float
) -> Tuple[Array, Array]:
    """
    Straight-ray travel time in constant velocity medium.

    sources_xyz: (Ns,3)
    stations_xyz: (Nsta,3)

    Returns:
      T: (Ns,Nsta)
      gradT: (Ns,Nsta,3) with respect to source location
    """
    src = sources_xyz[:, None, :]        # (Ns,1,3)
    sta = stations_xyz[None, :, :]       # (1,Nsta,3)
    d = src - sta                        # (Ns,Nsta,3)
    r = np.linalg.norm(d, axis=-1)       # (Ns,Nsta)
    r_safe = np.maximum(r, 1e-9)

    T = r_safe / v
    gradT = d / (v * r_safe[..., None])
    return T, gradT


# -----------------------------
# Multiphase model
# -----------------------------

@dataclass
class PhaseSpec:
    name: str
    v: float                 # m/s
    weight: float = 1.0      # stack weight
    sigma_t: float = 0.05    # Gaussian detection width used for synthetic traces


@dataclass
class MultiPhaseDesign:
    sources_xyz: Array       # (Ns,3)
    stations_xyz: Array      # (Nsta,3)
    dt: float
    t_axis: Array            # (Nt,)

    phases: List[PhaseSpec]  # length Nph

    T: Array                 # (Nph,Ns,Nsta)
    gradT: Array             # (Nph,Ns,Nsta,3)

    p: Array                 # (Nph,Nsta,Nt)
    dpdt: Array              # (Nph,Nsta,Nt)

    sigma2: float = 1.0
    t_star_idx: Optional[Array] = None  # (Ns,)

    @property
    def Ns(self) -> int:
        return self.sources_xyz.shape[0]

    @property
    def Nsta(self) -> int:
        return self.stations_xyz.shape[0]

    @property
    def Nt(self) -> int:
        return self.t_axis.size

    @property
    def Nph(self) -> int:
        return len(self.phases)

    def phase_indices(self, phase_names: List[str]) -> Array:
        name_to_i = {ph.name: i for i, ph in enumerate(self.phases)}
        missing = [n for n in phase_names if n not in name_to_i]
        if missing:
            raise ValueError(f"Unknown phase(s): {missing}. Available: {[p.name for p in self.phases]}")
        return np.array([name_to_i[n] for n in phase_names], dtype=np.int64)

    # -----------------------------
    # Synthetic detections (Gaussian bumps + noise)
    # -----------------------------
    def generate_gaussian_detections_all_sources(
        self,
        t0: float,
        noise_std: float = 0.0,
        amplitude_decay: bool = True,
        clip_nonnegative: bool = True,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        """
        Fill p[k,x,s,t] with a Gaussian bump centered at tau = t0 + T[k,x,s] for every source x.
        p = A(x,s) * exp(-(t - tau)^2/(2 sigma_t^2)) + noise
        Shapes:
        p:    (Nph,Ns,Nsta,Nt)
        dpdt: (Nph,Ns,Nsta,Nt)
        """
        if rng is None:
            rng = np.random.default_rng()

        Nph, Ns, Nsta, Nt = self.Nph, self.Ns, self.Nsta, self.Nt
        t = self.t_axis

        p = np.zeros((Nph, Ns, Nsta, Nt), dtype=np.float64)

        for k, ph in enumerate(self.phases):
            sig = float(ph.sigma_t)

            # tau[k,x,s] = t0 + T[k,x,s]
            tau = t0 + self.T[k]  # (Ns,Nsta)

            # optional amplitude decay with travel time
            if amplitude_decay:
                A = 1.0 / (1.0 + np.maximum(self.T[k], 1e-6))  # (Ns,Nsta)
            else:
                A = np.ones((Ns, Nsta), dtype=np.float64)

            # Vectorized Gaussian:
            # p[k,x,s,t] = A[x,s] * exp(-0.5*((t - tau[x,s])/sig)^2)
            tt = t[None, None, :]  # (1,1,Nt)
            gauss = A[:, :, None] * np.exp(-0.5 * ((tt - tau[:, :, None]) / sig) ** 2)  # (Ns,Nsta,Nt)

            if noise_std > 0:
                gauss = gauss + noise_std * rng.standard_normal(size=gauss.shape)

            if clip_nonnegative:
                gauss = np.clip(gauss, 0.0, None)

            p[k] = gauss

        self.p = p
        self.dpdt = finite_difference_time_derivative(self.p, dt=self.dt)  # derivative along last axis

    def generate_gaussian_detections(
        self,
        x_true_idx: int,
        t0_true: float,
        noise_std: float = 0.01,
        amplitude_decay: bool = True,
        clip_nonnegative: bool = True,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        """
        Fill p[k,s,t] with a Gaussian bump at true arrival time for each phase/station:
          p = A * exp(-(t - (t0_true + T_true))^2/(2 sigma_t^2)) + noise
        """
        if rng is None:
            rng = np.random.default_rng()

        Nph, Nsta, Nt = self.Nph, self.Nsta, self.Nt
        t = self.t_axis
        p = np.zeros((Nph, Nsta, Nt), dtype=np.float64)

        for k, ph in enumerate(self.phases):
            sig = float(ph.sigma_t)
            for s in range(Nsta):
                tau_true = t0_true + self.T[k, x_true_idx, s]
                if amplitude_decay:
                    # simple decay with travel time
                    r = max(self.T[k, x_true_idx, s], 1e-6)
                    A = 1.0 / (1.0 + r)
                else:
                    A = 1.0

                gaussian = A * np.exp(-0.5 * ((t - tau_true) / sig) ** 2)
                noise = noise_std * rng.standard_normal(Nt)
                trace = gaussian + noise
                if clip_nonnegative:
                    trace = np.clip(trace, 0.0, None)
                p[k, s, :] = trace

        self.p = p
        self.dpdt = finite_difference_time_derivative(self.p, dt=self.dt)

    # -----------------------------
    # Stack peak (frozen t*)
    # -----------------------------
    def set_t_star_from_stack(
        self,
        active_station_mask: Array,
        phase_names: List[str],
        t0: float = 0.0,
    ) -> Array:
        """
        For each source x, compute t*_x = argmax_t S_x(t) with
        S_x(t) = sum_{s in active} sum_{k in phases} w_k * p[k,x,s, t + shift(k,x,s)]
        where shift(k,x,s) = round((t0 + T[k,x,s]) / dt).
        """
        active_station_mask = np.asarray(active_station_mask, dtype=bool)
        active = np.where(active_station_mask)[0]
        if active.size == 0:
            raise ValueError("active_station_mask selects no stations.")

        ph_idx = self.phase_indices(phase_names)
        Ns, Nt = self.Ns, self.Nt
        t = self.t_axis

        S = np.zeros((Ns, Nt), dtype=np.float64)

        t_index = np.arange(Nt, dtype=np.int64)[None, :]  # (1,Nt)
        x_index = np.arange(Ns, dtype=np.int64)[:, None]  # (Ns,1)

        for k in ph_idx:
            wk = float(self.phases[k].weight)
            for s in active:
                # shift[x] = round((t0 + T[k,x,s])/dt)
                #shift = np.rint((t0 + self.T[k, :, s]) / self.dt).astype(np.int64)  # (Ns,)
                #idx = t_index + shift[:, None]                                       # (Ns,Nt)
                tau = t0 + self.T[k, :, s]  # (Ns,)
                idx = np.rint((t[None, :] - tau[:, None]) / self.dt).astype(np.int64)  # (Ns,Nt)

                #valid = (idx >= 0) & (idx < Nt)
                #idx_clip = np.clip(idx, 0, Nt - 1)
                #ps = self.p[k, x_index, s, idx_clip]   # (Ns,Nt)
                #ps = np.where(valid, ps, 0.0)
                #print('idx', idx.shape)

                # gather p[k,x,s,idx] safely using clipped indices, then zero-out invalid
                ps = np.zeros((Ns, Nt), dtype=np.float64)
                for i_source in range(Ns):
                    idx_0 = np.where(idx[i_source,:]==0)[0][0]
                    p_loc = self.p[k, i_source, s, idx_0:]
                    ps[i_source,:p_loc.size] = p_loc

                S += wk * ps

        self.stack_t_star_idx = S
        self.t_star_idx = np.argmax(S, axis=1).astype(np.int64)

        # Build raw indices used later by precompute_g_at_tstar
        self.build_shift_and_raw_indices(
            phase_names=phase_names,
            active_station_mask=active_station_mask,
            t0=t0
        )

        return self.t_star_idx

    def set_t_star_from_stack_old(
        self,
        active_station_mask: Array,
        phase_names: List[str],
        t0: float = 0.0,
    ) -> Array:
        """
        For each source x, compute t*_x = argmax_t S_x(t) with
          S_x(t) = sum_{s in active} sum_{k in phases} w_k * p_{k,s}(t - (t0 + T_{k,x,s}))
        """
        active_station_mask = np.asarray(active_station_mask, dtype=bool)
        active = np.where(active_station_mask)[0]
        if active.size == 0:
            raise ValueError("active_station_mask selects no stations.")

        ph_idx = self.phase_indices(phase_names)
        Ns, Nt = self.Ns, self.Nt
        t = self.t_axis

        S = np.zeros((Ns, Nt), dtype=np.float64)
        self.S_all = np.zeros((active.size, Ns, Nt), dtype=np.float64)

        #Nt = 400
        for k in ph_idx:
            wk = float(self.phases[k].weight)
            for i_s, s in enumerate(active):
                tau = t0 + self.T[k, :, s]  # (Ns,)
                idx = np.rint((t[None, :] - tau[:, None]) / self.dt).astype(np.int64)  # (Ns,Nt)
                valid = (idx >= 0) & (idx < Nt)
                ps = np.zeros((Ns, Nt), dtype=np.float64)
                for i_source in range(Ns):
                    idx_0 = np.where(idx[i_source,:]==0)[0][0]
                    p_loc = self.p[k, s, idx_0:]
                    ps[i_source,:p_loc.size] = p_loc
                
                S += wk * ps
                self.S_all[i_s, :] = ps

        self.stack_t_star_idx = S
        self.t_star_idx = np.argmax(S, axis=1).astype(np.int64)

        self.build_shift_and_raw_indices(phase_names=phase_names,
                                 active_station_mask=active_station_mask,
                                 t0=t0)

        return self.t_star_idx

    

    # -----------------------------
    # Precompute per-(x,s) Jacobians, summed over phases
    # -----------------------------
    def precompute_g_at_tstar_old(
        self,
        phase_names: List[str],
        t0: float = 0.0,
        use_window: int = 2,
        window_mode: str = "mean",
    ) -> Array:
        """
        Returns g[x,s,:] for theta=(x,y,z,t0) with phases summed:
          g_{x,s} = sum_k ( -w_k * dp/dt_{k,s}(t*_x - (t0+T_{k,x,s})) * [gradT_{k,x,s}; 1] )

        Windowing around the evaluation index helps avoid the exact zero-slope issue.
        """
        if self.t_star_idx is None:
            raise ValueError("t_star_idx is None. Call set_t_star_from_stack(...) first.")

        ph_idx = self.phase_indices(phase_names)
        Ns, Nsta, Nt = self.Ns, self.Nsta, self.Nt
        #t_star_time = self.t_axis[self.t_star_idx]  # (Ns,)

        g = np.zeros((Ns, Nsta, 4), dtype=np.float64)
        half = int(use_window)

        for k in ph_idx:
            wk = float(self.phases[k].weight)
            #idx0 = np.rint((t_star_time[:, None] - (t0 + self.T[k])) / self.dt).astype(np.int64)  # (Ns,Nsta)
            idx0 = self.t_star_idx_raw[k]  # (Ns,Nsta)

            dp_eval = np.zeros((Ns, Nsta), dtype=np.float64)
            count = np.zeros((Ns, Nsta), dtype=np.float64)

            for off in range(-half, half + 1):
                idx = idx0 + off
                valid = (idx >= 0) & (idx < Nt)
                for s in range(Nsta):
                    vmask = valid[:, s]
                    if np.any(vmask):
                        dp_eval[vmask, s] += self.dpdt[k, s, idx[vmask, s]]
                        count[vmask, s] += 1.0

            if window_mode == "mean":
                dp_eval = np.where(count > 0, dp_eval / np.maximum(count, 1.0), 0.0)
            elif window_mode == "sum":
                pass
            else:
                raise ValueError("window_mode must be 'mean' or 'sum'.")

            scale = -wk * dp_eval  # (Ns,Nsta)
            g[..., 0:3] += scale[..., None] * self.gradT[k]
            g[..., 3] += scale

        return g

    def precompute_g_at_tstar(
        self,
        phase_names: List[str],
        t0: float = 0.0,
        use_window: int = 2,
        window_mode: str = "mean",
    ) -> Array:
        """
        Returns g[x,s,:] for theta=(x,y,z,t0) with phases summed:
        g_{x,s} = sum_k ( -w_k * dp/dt_{k,x,s}(t*_x - (t0+T_{k,x,s})) * [gradT_{k,x,s}; 1] )

        Requires:
        self.dpdt shape: (Nph, Ns, Nsta, Nt)
        self.gradT shape: (Nph, Ns, Nsta, 3)
        self.t_star_idx_raw shape: (Nph, Ns, Nsta) with -1 for invalid
        """
        if self.t_star_idx is None:
            raise ValueError("t_star_idx is None. Call set_t_star_from_stack(...) first.")
        if not hasattr(self, "t_star_idx_raw"):
            raise ValueError("t_star_idx_raw is missing. Call build_shift_and_raw_indices(...) first.")

        ph_idx = self.phase_indices(phase_names)

        Ns, Nsta = self.Ns, self.Nsta
        Nt = self.p.shape[-1]   # safer than self.Nt if anything got out of sync

        g = np.zeros((Ns, Nsta, 4), dtype=np.float64)
        half = int(use_window)

        # index grids for vectorized gather
        xg = np.arange(Ns)[:, None]       # (Ns,1)
        sg = np.arange(Nsta)[None, :]     # (1,Nsta)

        for k in ph_idx:
            wk = float(self.phases[k].weight)
            idx0 = self.t_star_idx_raw[k]  # (Ns,Nsta), -1 invalid

            dp_eval = np.zeros((Ns, Nsta), dtype=np.float64)
            count = np.zeros((Ns, Nsta), dtype=np.float64)

            for off in range(-half, half + 1):
                idx = idx0 + off
                valid = (idx >= 0) & (idx < Nt)

                # clip for safe indexing, then mask invalid to 0
                idx_clip = np.clip(idx, 0, Nt - 1)

                # gather dpdt[k, x, s, idx[x,s]]
                dp = self.dpdt[k, xg, sg, idx_clip]   # (Ns,Nsta)
                dp = np.where(valid, dp, 0.0)

                dp_eval += dp
                count += valid.astype(np.float64)

            if window_mode == "mean":
                dp_eval = np.where(count > 0, dp_eval / np.maximum(count, 1.0), 0.0)
            elif window_mode == "sum":
                pass
            else:
                raise ValueError("window_mode must be 'mean' or 'sum'.")

            scale = -wk * dp_eval  # (Ns,Nsta)

            # gradT[k] is (Ns,Nsta,3)
            g[..., 0:3] += scale[..., None] * self.gradT[k]
            g[..., 3] += scale

        return g

    def build_shift_and_raw_indices(
        self,
        phase_names: List[str],
        active_station_mask: Array,
        t0: float = 0.0,
    ) -> None:
        """
        Requires self.t_star_idx_stack already set (migrated peak index per source).
        Builds:
        self.shift_samp[k,x,s]   integer migration shift in samples
        self.t_star_idx_raw[k,x,s] raw index corresponding to migrated peak for that source
        """
        if getattr(self, "t_star_idx_stack", None) is None and self.t_star_idx is None:
            raise ValueError("Need frozen migrated peak first (call set_t_star_from_stack).")

        active_station_mask = np.asarray(active_station_mask, dtype=bool)
        ph_idx = self.phase_indices(phase_names)

        Ns, Nsta, Nt = self.Ns, self.Nsta, self.Nt
        it_star = getattr(self, "t_star_idx_stack", None)
        if it_star is None:
            it_star = self.t_star_idx  # legacy name
        it_star = np.asarray(it_star, dtype=np.int64)  # (Ns,)

        # integer shifts in samples
        shift_samp = np.zeros((self.Nph, Ns, Nsta), dtype=np.int64)
        t_star_idx_raw = np.full((self.Nph, Ns, Nsta), -1, dtype=np.int64)

        for k in ph_idx:
            # round((t0 + T)/dt)
            sh = np.rint((t0 + self.T[k]) / self.dt).astype(np.int64)  # (Ns,Nsta)
            shift_samp[k] = sh

            #print(f'{sh[40,:]} (sh {it_star[40]})')

            idx = it_star[:, None] + sh  # (Ns,Nsta)
            # only keep active stations; others stay -1
            idx[:, ~active_station_mask] = -1

            # validity in raw waveform
            valid = (idx >= 0) & (idx < Nt) & active_station_mask[None, :]
            idx[~valid] = -1
            t_star_idx_raw[k] = idx

        self.shift_samp = shift_samp
        self.t_star_idx_raw = t_star_idx_raw

    # -----------------------------
    # D-opt gain helper
    # -----------------------------
    @staticmethod
    def d_opt_gain_logdet(I: Array, dI: Array, eps: float = 1e-12) -> float:
        """
        Gain: logdet(I + dI) - logdet(I) with tiny jitter.
        """
        I1 = I + dI + eps * np.eye(I.shape[0])
        I0 = I + eps * np.eye(I.shape[0])
        s1, ld1 = np.linalg.slogdet(I1)
        s0, ld0 = np.linalg.slogdet(I0)
        if s1 <= 0 or s0 <= 0:
            return -np.inf
        return float(ld1 - ld0)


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
        Tk, gTk = travel_time_and_gradient_constant_v(sources_xyz, stations_xyz, v=float(ph.v))
        T[k] = Tk
        gradT[k] = gTk

    p = np.zeros((Nph, Nsta, Nt), dtype=np.float64)
    dpdt = finite_difference_time_derivative(p, dt=dt)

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


# -----------------------------
# Cross-term-aware greedy (D-opt)
# -----------------------------

def greedy_d_opt_with_cross_terms(
    g: Array,              # (Ns, Nsta, 4)
    K_select: int,
    sigma2: float = 1.0,
    prior: float = 1e-6,
) -> Tuple[List[int], Array]:
    """
    Cross-term-aware greedy D-opt selection.

    Maintain:
      Gx = sum_{s in A} g[x,s,:]    shape (Ns,4)
      I  = (1/sigma2) * sum_x Gx^T Gx + prior*I

    Candidate c adds gc = g[:,c,:] to Gx:
      dI(c) = (1/sigma2) * sum_x [ (Gx+gc)^T(Gx+gc) - Gx^T Gx ]
            = (1/sigma2) * [ G^T gc + (G^T gc)^T + gc^T gc ]

    Returns chosen station indices and final I.
    """
    Ns, Nsta, d = g.shape
    assert d == 4
    invsig2 = 1.0 / float(sigma2)

    G = np.zeros((Ns, d), dtype=np.float64)
    I = prior * np.eye(d, dtype=np.float64)

    chosen: List[int] = []
    remaining = set(range(Nsta))

    # Precompute self-outer terms gc^T gc for all candidates (fast reuse)
    # self_term[c] = invsig2 * (gc^T gc)  shape (Nsta,4,4)
    self_term = np.zeros((Nsta, d, d), dtype=np.float64)
    for c in range(Nsta):
        gc = g[:, c, :]          # (Ns,4)
        self_term[c] = invsig2 * (gc.T @ gc)

    for it in range(K_select):
        best = None
        best_gain = -np.inf
        best_dI = None

        # Compute cross piece for each candidate:
        # cross = invsig2 * (G^T gc)  -> (4,4)
        # dI = cross + cross.T + self_term[c]
        for c in remaining:
            gc = g[:, c, :]                 # (Ns,4)
            cross = invsig2 * (G.T @ gc)    # (4,4)
            dI = cross + cross.T + self_term[c]
            gain = MultiPhaseDesign.d_opt_gain_logdet(I, dI)
            if gain > best_gain:
                best_gain = gain
                best = c
                best_dI = dI

        assert best is not None and best_dI is not None
        chosen.append(best)

        # Update state
        I = I + best_dI
        G = G + g[:, best, :]
        remaining.remove(best)

        print(f"Iter {it+1}: pick station {best}, gain={best_gain:.3f}")

    return chosen, I


################################

from typing import Iterable, Optional, Sequence, Tuple

def info_matrix_for_sensor_set_cross_terms(
    g: Array,                       # (Ns, Nsta, 4)
    sensors: Sequence[int],         # chosen station indices
    sigma2: float = 1.0,
    prior: float = 1e-6,
    source_indices: Optional[Sequence[int]] = None,  # None => all sources
) -> Array:
    """
    Build I(A) for a given sensor set A with cross terms:
      Gx = sum_{s in A} g[x,s,:]
      I  = (1/sigma2) * sum_x Gx^T Gx + prior*I
    """
    g = np.asarray(g, dtype=np.float64)
    sensors = np.asarray(sensors, dtype=np.int64)

    Ns, Nsta, d = g.shape
    assert d == 4

    if sensors.size == 0:
        # no sensors -> just prior
        return prior * np.eye(d, dtype=np.float64)

    if source_indices is None:
        gx = g[:, sensors, :].sum(axis=1)          # (Ns,4)
    else:
        src = np.asarray(source_indices, dtype=np.int64)
        gx = g[src][:, sensors, :].sum(axis=1)     # (Nsrc,4)

    I = (1.0 / float(sigma2)) * (gx.T @ gx) + prior * np.eye(d, dtype=np.float64)
    return I


def d_opt_score_logdet(
    I: Array,
    eps: float = 1e-12,
) -> float:
    """Return logdet(I) with tiny jitter."""
    I = np.asarray(I, dtype=np.float64)
    Ij = I + eps * np.eye(I.shape[0], dtype=np.float64)
    s, ld = np.linalg.slogdet(Ij)
    if s <= 0:
        return -np.inf
    return float(ld)


def d_opt_score_for_sensor_set(
    g: Array,                       # (Ns, Nsta, 4)
    sensors: Sequence[int],
    sigma2: float = 1.0,
    prior: float = 1e-6,
    source_indices: Optional[Sequence[int]] = None,
) -> Tuple[float, Array]:
    """Convenience: returns (score, I)."""
    I = info_matrix_for_sensor_set_cross_terms(
        g=g, sensors=sensors, sigma2=sigma2, prior=prior, source_indices=source_indices
    )
    return d_opt_score_logdet(I), I


def d_opt_gain_add_station(
    g: Array,                       # (Ns, Nsta, 4)
    sensors: Sequence[int],
    candidate: int,
    sigma2: float = 1.0,
    prior: float = 1e-6,
    source_indices: Optional[Sequence[int]] = None,
) -> float:
    """Gain = logdet(I(A ∪ {c})) - logdet(I(A))."""
    score0, _ = d_opt_score_for_sensor_set(
        g=g, sensors=sensors, sigma2=sigma2, prior=prior, source_indices=source_indices
    )
    score1, _ = d_opt_score_for_sensor_set(
        g=g, sensors=list(sensors) + [candidate],
        sigma2=sigma2, prior=prior, source_indices=source_indices
    )
    return score1 - score0    

##############################################

import numpy as np
from typing import List, Optional, Sequence, Tuple

Array = np.ndarray


def precompute_station_info_independent(
    g: Array,                            # (Ns, Nsta, d)
    sigma2: float = 1.0,
    prior: float = 1e-6,
    source_indices: Optional[Sequence[int]] = None,   # None => all sources
    per_station_sigma2: Optional[Array] = None,       # (Nsta,) overrides sigma2
) -> Tuple[Array, Array]:
    """
    Returns:
      J: (Nsta, d, d)  per-station info matrices
      I0: (d, d)       prior matrix
    where
      J[s] = (1/sigma_s^2) * sum_{x in sources} g[x,s]^T g[x,s]
      I(A) = I0 + sum_{s in A} J[s]
    """
    g = np.asarray(g, dtype=np.float64)
    Ns, Nsta, d = g.shape

    if source_indices is None:
        gs = g  # (Ns,Nsta,d)
    else:
        src = np.asarray(source_indices, dtype=np.int64)
        gs = g[src, :, :]  # (Nsrc,Nsta,d)

    if per_station_sigma2 is None:
        w = np.full(Nsta, 1.0 / float(sigma2), dtype=np.float64)
    else:
        per_station_sigma2 = np.asarray(per_station_sigma2, dtype=np.float64)
        assert per_station_sigma2.shape == (Nsta,)
        w = 1.0 / per_station_sigma2

    J = np.zeros((Nsta, d, d), dtype=np.float64)
    for s in range(Nsta):
        Gs = gs[:, s, :]              # (Nsrc,d)
        J[s] = w[s] * (Gs.T @ Gs)     # (d,d)

    I0 = prior * np.eye(d, dtype=np.float64)
    return J, I0

def score_set_independent(
    J: Array,                      # (Nsta,d,d)
    I0: Array,                     # (d,d)
    sensors: Sequence[int],
    objective: str = "dopt",       # "dopt" | "aopt" | "eopt"
    eps: float = 1e-12,
) -> Tuple[float, Array]:
    sensors = np.asarray(sensors, dtype=np.int64)
    I = I0.copy()
    if sensors.size > 0:
        I += J[sensors].sum(axis=0)

    if objective.lower() == "dopt":
        # maximize logdet(I)
        s, ld = np.linalg.slogdet(I + eps * np.eye(I.shape[0]))
        score = float(ld) if s > 0 else -np.inf
        return score, I

    if objective.lower() == "aopt":
        # minimize trace(inv(I)) -> maximize negative trace(inv(I))
        Ij = I + eps * np.eye(I.shape[0])
        try:
            invI = np.linalg.inv(Ij)
        except np.linalg.LinAlgError:
            return -np.inf, I
        score = -float(np.trace(invI))
        return score, I

    if objective.lower() == "eopt":
        # maximize minimum eigenvalue
        vals = np.linalg.eigvalsh(I)
        score = float(np.min(vals))
        return score, I

    raise ValueError("objective must be 'dopt', 'aopt', or 'eopt'.")

def greedy_select_independent(
    J: Array,                  # (Nsta,d,d)
    I0: Array,                 # (d,d)
    K_select: int,
    objective: str = "dopt",
    eps: float = 1e-12,
) -> Tuple[List[int], Array]:
    """
    Greedy selection for independent-station info:
      I(A) = I0 + sum_{s in A} J[s]
    Returns (chosen, I_final).
    """
    Nsta, d, _ = J.shape
    remaining = list(range(Nsta))
    chosen: List[int] = []
    I = I0.copy()

    def score_I(Icur: Array) -> float:
        if objective.lower() == "dopt":
            s, ld = np.linalg.slogdet(Icur + eps * np.eye(d))
            return float(ld) if s > 0 else -np.inf
        if objective.lower() == "aopt":
            Ij = Icur + eps * np.eye(d)
            try:
                invI = np.linalg.inv(Ij)
            except np.linalg.LinAlgError:
                return -np.inf
            return -float(np.trace(invI))
        if objective.lower() == "eopt":
            return float(np.min(np.linalg.eigvalsh(Icur)))
        raise ValueError

    current = score_I(I)

    for it in range(K_select):
        best = None
        best_gain = -np.inf
        best_I = None

        # deterministic order to avoid tie randomness
        for c in remaining:
            Ic = I + J[c]
            sc = score_I(Ic)
            gain = sc - current
            if gain > best_gain:
                best_gain = gain
                best = c
                best_I = Ic

        if best is None:
            break

        chosen.append(best)
        remaining.remove(best)
        I = best_I
        current = current + best_gain

        print(f"Iter {it+1}: pick station {best}, gain={best_gain:.3f}")

    return chosen, I

import numpy as np
from typing import Dict, Tuple, Optional

Array = np.ndarray


# Common chi-square quantiles (no SciPy needed)
_CHI2 = {
    # df=2 (2D ellipse)
    ("2d", "1sigma"): 2.295749,   # ~68.27%
    ("2d", "95"):     5.991465,   # 95%
    # df=3 (3D ellipsoid)
    ("3d", "1sigma"): 3.531,      # ~68.27%
    ("3d", "95"):     7.814728,   # 95%
}


def _safe_inv_sym(A: Array, eps: float = 0.0) -> Array:
    """Invert symmetric matrix with optional diagonal jitter."""
    A = np.asarray(A, dtype=np.float64)
    if eps > 0:
        A = A + eps * np.eye(A.shape[0])
    # Use solve for stability
    return np.linalg.solve(A, np.eye(A.shape[0], dtype=np.float64))


def uncertainty_from_information(
    I: Array,                       # (4,4) information for (x,y,z,t0)
    conf: str = "1sigma",           # "1sigma" or "95"
    eps_inv: float = 1e-12,         # jitter for inversion if needed
    xy_params: Tuple[int, int] = (0, 1),  # indices for x,y in theta
    z_param: int = 2,
    t0_param: int = 3,
) -> Dict[str, object]:
    """
    Returns uncertainties derived from covariance C = inv(I).

    - Horizontal spatial uncertainty ellipse (x-y):
        center at 0 (it's an uncertainty about an estimate)
        semi-axes lengths a,b (meters if x,y in meters)
        orientation angle (radians) of major axis w.r.t +x
        eigenvectors (columns) and eigenvalues of 2x2 covariance

      Ellipse equation (in x-y):
        (u/a)^2 + (v/b)^2 = 1
      where [u,v] are coordinates in the ellipse principal-axis frame.

    - z uncertainty (std)
    - t0 uncertainty (std)
    - also returns full covariance C and correlation matrix
    """
    I = np.asarray(I, dtype=np.float64)
    if I.shape != (4, 4):
        raise ValueError(f"I must be (4,4); got {I.shape}")

    # Covariance
    C = _safe_inv_sym(I, eps=eps_inv)

    # Correlation (optional but handy for diagnosing t0-range coupling etc.)
    std = np.sqrt(np.maximum(np.diag(C), 0.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        Corr = C / (std[:, None] * std[None, :])
    Corr[~np.isfinite(Corr)] = 0.0

    # 2D horizontal covariance (marginalized over other params automatically via C submatrix)
    ix, iy = xy_params
    Cxy = C[np.ix_([ix, iy], [ix, iy])]  # (2,2)

    # Eigen-decomposition of 2x2 covariance
    # eigvals sorted ascending -> major axis corresponds to largest eigval
    w, V = np.linalg.eigh(Cxy)
    order = np.argsort(w)  # ascending
    w = w[order]
    V = V[:, order]

    # Choose chi2 radius for requested confidence
    chi2 = _CHI2.get(("2d", conf))
    if chi2 is None:
        raise ValueError("conf must be '1sigma' or '95'")

    # Semi-axis lengths (major/minor) for that confidence region
    # axis length = sqrt(chi2 * eigenvalue)
    a_minor = float(np.sqrt(chi2 * w[0]))
    b_major = float(np.sqrt(chi2 * w[1]))

    # Orientation of major axis (eigenvector of largest eigenvalue)
    v_major = V[:, 1]  # (2,)
    angle = float(np.arctan2(v_major[1], v_major[0]))  # radians

    # 1D standard deviations for z and t0 (marginal)
    sigma_z = float(np.sqrt(max(C[z_param, z_param], 0.0)))
    sigma_t0 = float(np.sqrt(max(C[t0_param, t0_param], 0.0)))

    # Also provide 95% (or requested) “radius” in 1D if you want it:
    # For 1D Gaussian, 95% ~ 1.96 sigma. Keep it simple:
    k_1d = 1.0 if conf == "1sigma" else 1.959964
    z_interval = ( -k_1d * sigma_z,  k_1d * sigma_z )
    t0_interval = (-k_1d * sigma_t0, k_1d * sigma_t0)

    return {
        "conf": conf,
        "C": C,
        "Corr": Corr,
        # Horizontal ellipse (x-y)
        "Cxy": Cxy,
        "semi_axes_xy": (b_major, a_minor),  # (major, minor)
        "angle_major_rad": angle,
        "eigvals_xy": w,          # (minor, major) eigenvalues of covariance
        "eigvecs_xy": V,          # columns correspond to eigvals
        # 1D uncertainties
        "sigma_z": sigma_z,
        "sigma_t0": sigma_t0,
        "z_interval": z_interval,
        "t0_interval": t0_interval,
    }

##############################################

