# Sensor Network Design For Source Localization

This folder contains code for greedy placement of `N` sensors to reduce source-location uncertainty over a grid of possible source locations.

There are now several related but distinct workflows implemented in `modules_network_design_fixed.py`:

- the original first-derivative surrogate
- curvature-based second-derivative surrogates
- determinant-based greedy design
- direct uncertainty-based greedy design
- source-wise uncertainty mapping and plotting

The original code is in `modules_network_design.py`. The maintained implementation is in `modules_network_design_fixed.py`.

## Problem Statement

We want to estimate a source parameter vector

$$
\theta = (x, y, z, t_0)^T
$$

where:

- `x, y, z` are source coordinates in meters
- `t0` is origin time in seconds

For each candidate source cell `i`, station `s`, and phase `k`, the code predicts a travel time

$$
T_k(i, s).
$$

In the current examples this is computed in a constant-velocity medium:

$$
T_k(i, s) = \frac{\| \mathbf{r}_i - \mathbf{r}_s \|}{v_k}.
$$

The spatial derivative of travel time is

$$
\nabla_{\mathbf{r}} T_k(i, s)
=
\frac{\mathbf{r}_i - \mathbf{r}_s}{v_k \, \| \mathbf{r}_i - \mathbf{r}_s \|}.
$$

For each phase and station, the code works with a time series `p` that represents a detection-probability-like trace. In the synthetic examples:

$$
p_{k,i,s}(t)
=
A_{k,i,s}
\exp\left(
    -\frac{(t - (t_0 + T_k(i,s)))^2}{2 \sigma_{t,k}^2}
\right)
$$

possibly with added noise.

## Data Layouts

The fixed module supports both waveform layouts:

- synthetic multi-source layout:

$$
p.shape = (N_{\mathrm{ph}}, N_s, N_{\mathrm{sta}}, N_t)
$$

- observed or single-event layout:

$$
p.shape = (N_{\mathrm{ph}}, N_{\mathrm{sta}}, N_t)
$$

The same applies to stored derivatives if present.

## Frozen Migrated Peak

For a chosen seed set of stations and a chosen phase set, the code builds a migrated stack for each source candidate:

$$
S_i(\tau)
=
\sum_{s \in A_{\mathrm{seed}}}
\sum_{k \in \mathcal{K}}
w_k \, p_{k,i,s}(\tau + \Delta_{k,i,s}).
$$

Here:

- `A_seed` is the set of stations used to define the frozen stack
- `w_k` is the phase weight
- `\Delta_{k,i,s}` is the discrete shift corresponding to `t0 + T_k(i,s)`

The code then freezes the peak time:

$$
\tau_i^* = \arg\max_\tau S_i(\tau).
$$

All later sensitivity or curvature surrogates are evaluated around this frozen peak.

## First-Derivative Surrogate

The original code constructs a 4-component sensitivity vector

$$
g_{i,s}
=
\sum_{k \in \mathcal{K}}
\left(
    - w_k \, \dot{p}_{k,i,s}(t_{k,i,s}^*)
\right)
\begin{bmatrix}
\nabla T_k(i,s) \\
1
\end{bmatrix}.
$$

Expanded:

$$
g_{i,s}
=
\sum_{k \in \mathcal{K}}
\begin{bmatrix}
- w_k \, \dot{p}_{k,i,s}(t_{k,i,s}^*) \, \partial_x T_k(i,s) \\
- w_k \, \dot{p}_{k,i,s}(t_{k,i,s}^*) \, \partial_y T_k(i,s) \\
- w_k \, \dot{p}_{k,i,s}(t_{k,i,s}^*) \, \partial_z T_k(i,s) \\
- w_k \, \dot{p}_{k,i,s}(t_{k,i,s}^*)
\end{bmatrix}.
$$

This is what `precompute_g_at_tstar(...)` produces.

This is a local Gauss-Newton-like surrogate, but note the limitation:

$$
\dot{p}(t^*) = 0
$$

at the exact peak of an ideal Gaussian. The implementation therefore averages the derivative in a small time window around the frozen peak instead of using only the exact apex.

## Curvature-Based Second-Derivative Surrogates

Because peak width is controlled by curvature rather than slope, the fixed module also includes second-derivative surrogates.

Define

$$
v_{k,i,s}
=
\begin{bmatrix}
\nabla T_k(i,s) \\
1
\end{bmatrix}.
$$

### Curvature Matrices

For each phase, source, and station, the local curvature contribution is modeled as

$$
J_{k,i,s}
\propto
\left(
    - w_k \, \ddot{p}_{k,i,s}(t_{k,i,s}^*)
\right)
v_{k,i,s} v_{k,i,s}^T.
$$

Summing over phases gives

$$
J_{i,s} = \sum_{k \in \mathcal{K}} J_{k,i,s}.
$$

This is computed by `precompute_curvature_matrices_at_tstar(...)`.

### Curvature Vectors

To preserve the original cross-term vector framework, the fixed module also defines curvature vectors `h_{i,s}`:

$$
h_{i,s}
=
\sum_{k \in \mathcal{K}}
\sqrt{\max\left(- w_k \, \ddot{p}_{k,i,s}(t_{k,i,s}^*), 0\right)}
\,
v_{k,i,s}.
$$

This is computed by `precompute_curvature_vectors_at_tstar(...)`.

This vector form is mainly useful because it lets the code reuse the same cross-term accumulation pattern as the original `g`-based design.

## Information Models

Different parts of the module use different ways of aggregating station information.

### Independent Station Information

With independent station contributions:

$$
I(A)
=
\sum_{s \in A} \sum_i J_{i,s} + \lambda I_4.
$$

This is the natural matrix-level curvature model and can be used with `greedy_select_independent(...)`.

### Cross-Term Information

If vectors are summed before the outer product, station interactions appear explicitly.

For first-derivative vectors:

$$
G_i(A) = \sum_{s \in A} g_{i,s}
$$

and

$$
I(A)
=
\frac{1}{\sigma^2}
\sum_i G_i(A)^T G_i(A)
+ \lambda I_4.
$$

For curvature vectors:

$$
H_i(A) = \sum_{s \in A} h_{i,s}
$$

and

$$
I_{\mathrm{curv}}(A)
=
\frac{1}{\sigma^2}
\sum_i H_i(A)^T H_i(A)
+ \lambda I_4.
$$

These formulas contain cross terms because the sum over stations happens before the outer product:

$$
H_i(A)^T H_i(A)
=
\sum_{s \in A} h_{i,s}^T h_{i,s}
+
\sum_{\substack{s,r \in A \\ s \neq r}}
h_{i,s}^T h_{i,r}.
$$

These cross terms capture constructive or destructive interaction between stations in the stacked observable.

## Determinant-Based Greedy Design

The original greedy design criterion is D-optimality:

$$
\Phi_D(A) = \log \det I(A).
$$

At each step the algorithm tests every remaining station, evaluates the immediate increase in `\log det(I)`, and adds the best one.

This is implemented in:

- `greedy_d_opt_with_cross_terms(...)`
- `greedy_select_independent(...)`

depending on whether the information object is vector-based with cross terms or matrix-based with independent station contributions.

This remains a greedy algorithm, not an exhaustive combinatorial search.

## Direct Uncertainty-Based Greedy Design

The fixed module now also supports direct greedy selection against the same local uncertainty statistics that are later plotted.

The main routine is:

- `greedy_select_by_uncertainty_from_curvature_vectors(...)`

This function:

1. builds per-source information matrices from the chosen station set
2. converts them to covariance matrices
3. extracts per-source uncertainty metrics
4. greedily adds the station that minimizes a scalar summary of those metrics

This is still greedy, but the cost function is no longer `\log det(I)`. Instead, for each candidate station set `A`, it computes a source-wise uncertainty field and then minimizes a reduced statistic of that field.

For example, if `U^{\mathrm{sp}}_i(A)` is the horizontal uncertainty metric at source `i` and `U^{t0}_i(A)` is the origin-time uncertainty, the direct objective can be written as

$$
J(A)
=
\alpha \,
\mathcal{R}_{\mathrm{spatial}}
\left(
    \left\{ U^{\mathrm{sp}}_i(A) \right\}_{i=1}^{N_s}
\right)
+
\beta \,
\mathcal{R}_{t0}
\left(
    \left\{ U^{t0}_i(A) \right\}_{i=1}^{N_s}
\right).
$$

Here:

- `\alpha` is `spatial_weight`
- `\beta` is `timing_weight`
- `\mathcal{R}` is a reducer such as `mean`, `median`, `max`, `p90`, or `p95`

The horizontal uncertainty metric can itself be chosen as:

- horizontal major semi-axis
- horizontal minor semi-axis
- horizontal ellipse area

through `spatial_metric="major"`, `"minor"`, or `"area"`.

So the greedy step is now conceptually

$$
c^*
=
\arg\min_{c \notin A}
J(A \cup \{c\}),
$$

which means the algorithm directly chooses the station that best improves the uncertainty statistic of interest at the current iteration.

Typical examples are:

$$
\mathrm{mean}(\text{horizontal area}),
$$

or

$$
\alpha \, \mathrm{mean}(\text{horizontal area})
+
\beta \, \mathrm{mean}(\sigma_{t0}).
$$

This makes the optimization objective much closer to the source-wise uncertainty maps used for comparison.

### Aggregation Modes In The Direct Uncertainty Greedy Selector

`greedy_select_by_uncertainty_from_curvature_vectors(...)` currently works with curvature vectors `h_{i,s}` and supports the same station-interaction modes used by the uncertainty maps:

- `aggregation="independent"`
- `aggregation="cross_terms"`
- `aggregation="local_cross_terms"`

The local cross-term mode is usually the best match if the design goal is to reduce a local stack-peak-width surrogate around each source.

### Why This Can Be Preferable To D-Optimality

The determinant-based objective optimizes a global aggregate information matrix. The direct uncertainty-based greedy selector instead optimizes the same local uncertainty summary that is later visualized.

In other words:

- D-opt asks for the network that maximizes global information volume
- direct uncertainty greedy asks for the network that minimizes the chosen uncertainty statistic over the source grid

If the final diagnostic is a histogram or map of local horizontal area, major axis, or timing uncertainty, this direct objective is often the more interpretable design criterion.

## Parameter Weights Versus Metric Weights

Two different kinds of weights now exist.

### Parameter Weights

`param_weights` acts inside the information construction. It reweights the parameter axes before uncertainty is computed:

$$
I \rightarrow W I W
$$

with

$$
W = \mathrm{diag}(w_x, w_y, w_z, w_{t0}).
$$

This changes which directions in parameter space the optimization treats as important.

Examples:

- `[1, 1, 1, 1]`: no reweighting
- `[1, 1, 0.1, 0.01]`: strongly downweight `z` and `t0`
- `[1, 1, 0, 0]` is not allowed because weights must stay strictly positive, but very small values play the same practical role

### Metric Weights

`spatial_weight` and `timing_weight` appear only in the direct uncertainty-based greedy selector. They weight the final scalar objective built from the source-wise uncertainty summaries:

$$
J
=
\alpha \, \mathcal{R}_{\mathrm{spatial}}
+
\beta \, \mathcal{R}_{t0}.
$$

Here `\mathcal{R}` can be `mean`, `median`, `max`, `p90`, `p95`, and so on.

So:

- `param_weights` changes the information geometry
- `spatial_weight` and `timing_weight` change the outer optimization objective

## Uncertainty From Information Matrices

Once an information matrix is available, covariance is approximated by

$$
C = I^{-1}.
$$

The code then computes:

- horizontal major semi-axis
- horizontal minor semi-axis
- horizontal ellipse area
- `sigma_z`
- `sigma_t0`

The horizontal block is

$$
C_{xy}
=
\begin{bmatrix}
C_{xx} & C_{xy} \\
C_{yx} & C_{yy}
\end{bmatrix}.
$$

If its eigenvalues are `\lambda_{\min}` and `\lambda_{\max}`, then the ellipse semi-axes are

$$
a = \sqrt{\chi^2 \lambda_{\min}},
\qquad
b = \sqrt{\chi^2 \lambda_{\max}}.
$$

The area is

$$
A = \pi a b.
$$

This conversion is implemented in `uncertainty_from_information(...)` and in the vectorized helper used by the direct uncertainty optimizer.

## Per-Source Uncertainty Functions

The module now contains three per-source uncertainty families.

### 1. First-Derivative `g`-Based Uncertainty

- `per_source_uncertainty_for_sensor_set(...)`
- `plot_uncertainty_maps_for_sensor_set(...)`

Supported aggregation modes:

- `independent`
- `cross_terms`
- `local_cross_terms`

This path is useful mainly for reproducing the original surrogate.

### 2. Curvature-Matrix Uncertainty

- `per_source_uncertainty_from_curvature_matrices(...)`
- `plot_uncertainty_maps_from_curvature(...)`

Supported aggregation modes:

- `point`
- `local`

This is the cleanest second-derivative matrix-level uncertainty path without explicit station cross terms.

### 3. Curvature-Vector Uncertainty

- `per_source_uncertainty_from_curvature_vectors(...)`
- `plot_uncertainty_maps_from_curvature_vectors(...)`

Supported aggregation modes:

- `independent`
- `cross_terms`
- `local_cross_terms`

This is the second-derivative path that keeps the original vector-style cross-term interaction framework.

## Plotting Options

All uncertainty plotting helpers now support:

- left panel: horizontal uncertainty map and histogram
- right panel: timing uncertainty map and histogram

The horizontal metric can be chosen with:

- `horizontal_metric="major"`
- `horizontal_metric="minor"`
- `horizontal_metric="area"`

The maps are plotted as colored scatter plots over source locations, with candidate and selected stations overlaid.

## Memory-Saving Improvements

The fixed module includes several changes aimed at large source grids:

- synthetic traces can be generated as `float32`
- full `d2pdt2` cubes are not allocated for curvature evaluation
- first and second derivatives are sampled only at the time indices actually needed near the frozen peak

These changes are especially important for `precompute_curvature_matrices_at_tstar(...)` and `precompute_curvature_vectors_at_tstar(...)`.

## Recommended Workflows

### Reproduce The Original Slope-Based Cross-Term Design

Use:

- `set_t_star_from_stack(...)`
- `precompute_g_at_tstar(...)`
- `greedy_d_opt_with_cross_terms(...)`

### Use A Curvature-Based Design Without Cross Terms

Use:

- `set_t_star_from_stack(...)`
- `precompute_curvature_matrices_at_tstar(...)`
- `precompute_station_info_from_curvature_matrices(...)`
- `greedy_select_independent(...)`

### Use A Curvature-Based Cross-Term D-Optimal Design

Use:

- `set_t_star_from_stack(...)`
- `precompute_curvature_vectors_at_tstar(...)`
- `greedy_d_opt_with_cross_terms(...)`

### Optimize The Same Local Metric You Plot

Use:

- `set_t_star_from_stack(...)`
- `precompute_curvature_vectors_at_tstar(...)`
- `greedy_select_by_uncertainty_from_curvature_vectors(...)`

This is the best match if the final design goal is to reduce source-wise horizontal uncertainty area, major axis, or timing uncertainty distributions.

## Practical Meaning Of Each Optimization

The determinant-based designs answer a question like:

> Which network makes the aggregate information matrix over the full source ensemble as large and well-conditioned as possible?

The direct uncertainty-based greedy design answers a different question:

> Which network minimizes a chosen summary of local source-wise uncertainty over the source grid?

If the real evaluation metric is the distribution of local peak-width-like uncertainties across the source map, the direct uncertainty-based objective is usually the better match.

## Main Improvements In `modules_network_design_fixed.py`

Compared with the original module, the fixed module includes:

1. corrected migrated-stack indexing
2. safe handling of out-of-window arrivals
3. support for both 3D and 4D waveform layouts
4. validation for impossible `K_select`
5. memory-safe derivative sampling near frozen peaks
6. curvature-matrix and curvature-vector formulations
7. weighted information geometry via `param_weights`
8. source-wise uncertainty maps and scatter-plot visualizations
9. direct greedy optimization of local uncertainty metrics

## Quick Examples

### Curvature-Vector Cross-Term D-Optimal Design

```python
all_mask = np.ones(design.Nsta, dtype=bool)
design.set_t_star_from_stack(all_mask, phase_names=phase_set, t0=0.0)

h = design.precompute_curvature_vectors_at_tstar(
    phase_names=phase_set,
    use_window=2,
    window_mode="mean",
)

chosen, I_greedy = mndf.greedy_d_opt_with_cross_terms(
    h,
    K_select=5,
    sigma2=design.sigma2,
    prior=1e-6,
    param_weights=[1.0, 1.0, 0.1, 0.01],
)
```

### Direct Uncertainty-Based Greedy Design

```python
chosen, I_per_source, stats = mndf.greedy_select_by_uncertainty_from_curvature_vectors(
    sources_xyz=sources,
    h=h,
    K_select=5,
    sigma2=design.sigma2,
    prior=1e-6,
    aggregation="local_cross_terms",
    local_k=9,
    spatial_metric="area",
    spatial_reducer="mean",
    spatial_weight=1.0,
    timing_reducer="mean",
    timing_weight=0.0,
    param_weights=[1.0, 1.0, 0.1, 0.01],
)
```

### Plot Source-Wise Uncertainty

```python
fig, out = mndf.plot_uncertainty_maps_from_curvature_vectors(
    sources_xyz=sources,
    stations_xyz=stations,
    h=h,
    sensors=chosen,
    sigma2=design.sigma2,
    prior=1e-6,
    conf="95",
    aggregation="local_cross_terms",
    horizontal_metric="area",
)
```

`out["stats"]` contains the per-source arrays that can be summarized further.
