import gc, glob, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from getdist import MCSamples, plots

plt.rcParams.update({
    "font.family": "serif",
    "mathtext.fontset": "cm",
    "axes.linewidth": 1.0,
})

def load_mcsamples(prefix, label, reweight_uniform_kc=False, positive_xi_only=False, burn=0.4, max_rows=45000):
    files = sorted(glob.glob(f"chains/{prefix}.[0-9]*.txt"))
    if not files:
        raise FileNotFoundError(f"Missing chain files for {prefix}")

    raw_cols = open(files[0]).readline().lstrip("#").split()[2:]
    seen, cols = {}, []
    for c in raw_cols:
        seen[c] = seen.get(c, 0) + 1
        cols.append(c if seen[c] == 1 else f"{c}_{seen[c]}")
    cmap = {n: i for i, n in enumerate(cols)}

    parts_list = []
    for f in files:
        rows, ncols = [], None
        with open(f) as fp:
            for line in fp:
                if line.startswith("#") or not line.strip():
                    continue
                sp = line.split()
                if ncols is None:
                    ncols = len(sp)
                if len(sp) == ncols:
                    rows.append([float(x) for x in sp])
        arr = np.array(rows)
        parts_list.append(arr[int(burn * len(arr)):])

    d = np.vstack(parts_list)
    if len(d) > max_rows:
        step = max(1, len(d) // max_rows)
        d = d[::step]

    w = d[:, 0].copy()
    ll = d[:, 1].copy()
    s = d[:, 2:].copy()

    # Filter physical regime (xi_reg >= 0) if requested
    if positive_xi_only and "xi_reg" in cmap:
        mask = s[:, cmap["xi_reg"]] >= 0.0
        w, ll, s = w[mask], ll[mask], s[mask]

    # Reweight from LogUniform(1/k_c) to Uniform(flat k_c) if requested
    if reweight_uniform_kc and "k_c" in cmap:
        w = w * s[:, cmap["k_c"]]

    # Add clean scaled & derived parameters for publication axes
    extra_cols, extra_names, extra_labels = [], [], []
    if "ombh2" in cmap:
        extra_cols.append(100.0 * s[:, cmap["ombh2"]])
        extra_names.append("ombh2_100")
        extra_labels.append(r"100\,\Omega_b h^2")
    if "As" in cmap:
        extra_cols.append(1e9 * s[:, cmap["As"]])
        extra_names.append("As_9")
        extra_labels.append(r"10^9 A_s")
    if "k_c" in cmap:
        kc_arr = s[:, cmap["k_c"]]
        xi_arr = s[:, cmap["xi_reg"]] if "xi_reg" in cmap else np.full_like(kc_arr, 0.01)
        T_sq = 1.0 / (1.0 + (np.pi**2 / 20.0) * (0.20 / kc_arr)**2)
        extra_cols.append(xi_arr * (1.0 - T_sq))
        extra_names.append("delta_damp")
        extra_labels.append(r"\delta_{\mathrm{damp}}(0.20)")

    if extra_cols:
        s = np.column_stack([s] + extra_cols)

    latex_map = {
        "k_c": r"k_c\;[\mathrm{Mpc}^{-1}]",
        "xi_reg": r"\xi_{\mathrm{reg}}",
        "Alens": r"A_{\mathrm{lens}}",
        "H0": r"H_0\;[\mathrm{km\,s^{-1}\,Mpc^{-1}}]",
        "omch2": r"\Omega_c h^2",
        "tau": r"\tau_{\mathrm{reio}}",
        "ns": r"n_s",
    }
    all_names = cols + extra_names
    all_labels = [latex_map.get(c, c) for c in cols] + extra_labels

    full_ranges = {
        "k_c": (0.05, 2.0),
        "xi_reg": (0.0, 0.2) if positive_xi_only else (-0.2, 0.2),
        "Alens": (0.5, 1.5),
        "delta_damp": (0.0, None) if positive_xi_only else (None, None),
    }
    active_ranges = {k: v for k, v in full_ranges.items() if k in all_names}

    return MCSamples(
        samples=s,
        weights=w,
        loglikes=ll,
        names=all_names,
        labels=all_labels,
        ranges=active_ranges,
        label=label,
        settings={"ignore_rows": 0.0, "smooth_scale_2D": 0.35, "smooth_scale_1D": 0.35},
    )

def wquant(x, w, qs):
    idx = np.argsort(x)
    xs, ws = x[idx], w[idx]
    cdf = (np.cumsum(ws) - 0.5 * ws) / np.sum(ws)
    return np.interp(qs, cdf, xs)

print("Loading converged MCMC chains...", flush=True)
s_base  = load_mcsamples("baseline_lcdm_PR4_ACT_SPT",       r"$\Lambda\mathrm{CDM}$")
s_lock  = load_mcsamples("crest_lcdm_locked_PR4_ACT_SPT",   r"CREST ($\xi_{\mathrm{reg}}=0.01$)")
s_free  = load_mcsamples("crest_lcdm_free_PR4_ACT_SPT",     r"CREST (Free $\xi_{\mathrm{reg}}$)")
s_alens = load_mcsamples("crest_lcdm_alens_free_PR4_ACT_SPT", r"CREST + Free $A_{\mathrm{lens}}$")

# ---------------------------------------------------------
# FIGURE 1: CREST Parameter Space & Degeneracies Triangle
# ---------------------------------------------------------
print("Rendering Figure 1: CREST Degeneracy Triangle...", flush=True)
g1 = plots.get_subplot_plotter(width_inch=8.8)
g1.settings.figure_legend_frame = False
g1.settings.alpha_filled_add = 0.72
g1.settings.axes_fontsize = 10
g1.settings.lab_fontsize = 11.5
g1.settings.legend_fontsize = 14

p_fig1 = ["k_c", "xi_reg", "ns", "H0", "Alens"]
g1.triangle_plot(
    [s_lock, s_free, s_alens],
    params=p_fig1,
    filled=True,
    contour_colors=["#1f77b4", "#d95f02", "#1b9e77"],
    contour_ls=["-", "-", "-"],
    contour_lws=[1.4, 1.4, 1.5],
)

# Add benchmark reference lines: xi_reg = 0.01 and Alens = 1.00
if g1.subplots[1, 1] is not None:
    g1.subplots[1, 1].axvline(0.01, color="crimson", ls="--", lw=1.2, alpha=0.85)
if g1.subplots[1, 0] is not None:
    g1.subplots[1, 0].axhline(0.01, color="crimson", ls="--", lw=1.2, alpha=0.85)
if g1.subplots[4, 4] is not None:
    g1.subplots[4, 4].axvline(1.00, color="black", ls=":", lw=1.2, alpha=0.8)

g1.export("figures/fig1_crest_degeneracy_triangle.pdf")
g1.export("figures/fig1_crest_degeneracy_triangle.png", dpi=300)
plt.close("all")
gc.collect()

# ---------------------------------------------------------
# FIGURE 2: EFT Damping Bounds & k_c Prior Sensitivity
# ---------------------------------------------------------
print("Rendering Figure 2: EFT Damping & Prior Sensitivity...", flush=True)
s_lock_uni  = load_mcsamples("crest_lcdm_locked_PR4_ACT_SPT",     r"Uniform $k_c$", reweight_uniform_kc=True)
s_lock_pos  = load_mcsamples("crest_lcdm_locked_PR4_ACT_SPT",     r"CREST ($\xi_{\mathrm{reg}}=0.01$)", reweight_uniform_kc=True, positive_xi_only=True)
s_free_pos  = load_mcsamples("crest_lcdm_free_PR4_ACT_SPT",       r"CREST (Free $\xi_{\mathrm{reg}}\geq 0$)", reweight_uniform_kc=True, positive_xi_only=True)
s_alens_pos = load_mcsamples("crest_lcdm_alens_free_PR4_ACT_SPT", r"CREST + Free $A_{\mathrm{lens}}$ ($\xi_{\mathrm{reg}}\geq 0$)", reweight_uniform_kc=True, positive_xi_only=True)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2), constrained_layout=True)

# Panel A: k_c Prior Sensitivity
d_kc_log = s_lock.get1DDensityGridData("k_c")
d_kc_uni = s_lock_uni.get1DDensityGridData("k_c")
kc_q05 = wquant(s_lock_uni.samples[:, s_lock_uni.paramNames.numberOfName("k_c")], s_lock_uni.weights, [0.05])[0]

ax1.plot(d_kc_log.x, d_kc_log.P, color="#1f77b4", lw=2.0, label=r"LogUniform prior ($\pi \propto 1/k_c$)")
ax1.fill_between(d_kc_log.x, 0, d_kc_log.P, color="#1f77b4", alpha=0.15)
ax1.plot(d_kc_uni.x, d_kc_uni.P, color="#d95f02", lw=2.0, ls="--", label=r"Uniform prior ($\pi = \mathrm{const}$)")
ax1.fill_between(d_kc_uni.x, 0, d_kc_uni.P, color="#d95f02", alpha=0.12)
ax1.axvline(kc_q05, color="#d95f02", ls=":", lw=1.4, label=rf"Uniform 95% C.L.: $k_c > {kc_q05:.2f}\,\mathrm{{Mpc}}^{{-1}}$")
ax1.set_xlim(0.05, 2.0)
ax1.set_ylim(0, 1.12)
ax1.set_xlabel(r"UV Regularization Scale $k_c\;[\mathrm{Mpc}^{-1}]$", fontsize=11)
ax1.set_ylabel(r"Normalized Posterior $\mathcal{P}/\mathcal{P}_{\max}$", fontsize=11)
ax1.set_title(r"(a) Prior Volume Sensitivity ($\xi_{\mathrm{reg}} = 0.01$)", fontsize=11.5)
ax1.legend(frameon=False, fontsize=9.2, loc="upper right")

# Panel B: Damping-Scale Suppression delta_damp(0.20)
curves = [
    (s_lock_pos,  "#1f77b4", "-",  r"CREST ($\xi_{\mathrm{reg}}=0.01$)"),
    (s_free_pos,  "#d95f02", "--", r"CREST (Free $\xi_{\mathrm{reg}}\geq 0$)"),
    (s_alens_pos, "#1b9e77", "-.", r"CREST + Free $A_{\mathrm{lens}}$ ($\xi_{\mathrm{reg}}\geq 0$)"),
]
for smp, col, ls, lbl in curves:
    dens = smp.get1DDensityGridData("delta_damp")
    dd_vals = smp.samples[:, smp.paramNames.numberOfName("delta_damp")]
    q95 = wquant(dd_vals, smp.weights, [0.95])[0]
    ax2.plot(dens.x, dens.P, color=col, lw=2.0, ls=ls, label=rf"{lbl} ($<{q95:.4f}$)")
    ax2.axvline(q95, color=col, ls=":", lw=1.3, alpha=0.85)

ax2.set_xlim(0.0, 0.011)
ax2.set_ylim(0, 1.12)
ax2.set_xlabel(r"Damping-Scale Suppression $\delta_{\mathrm{damp}}(k = 0.20\,\mathrm{Mpc}^{-1})$", fontsize=11)
ax2.set_ylabel(r"Normalized Posterior $\mathcal{P}/\mathcal{P}_{\max}$", fontsize=11)
ax2.set_title(r"(b) $A_{\mathrm{lens}}$-Invariant UV EFT Bound (95% C.L.)", fontsize=11.5)
ax2.legend(frameon=False, fontsize=9.0, loc="upper right")

fig.savefig("figures/fig2_eft_damping_bounds.pdf")
fig.savefig("figures/fig2_eft_damping_bounds.png", dpi=300)
plt.close("all")
gc.collect()

# ---------------------------------------------------------
# FIGURE 3: Standard 6-Parameter LCDM Consistency Triangle
# ---------------------------------------------------------
print("Rendering Figure 3: 4-Model LCDM Consistency Triangle...", flush=True)
g3 = plots.get_subplot_plotter(width_inch=9.2)
g3.settings.figure_legend_frame = False
g3.settings.alpha_filled_add = 0.65
g3.settings.axes_fontsize = 9.5
g3.settings.lab_fontsize = 11
g3.settings.legend_fontsize = 14

p_fig3 = ["H0", "ombh2_100", "omch2", "tau", "ns", "As_9"]
g3.triangle_plot(
    [s_base, s_lock, s_free, s_alens],
    params=p_fig3,
    filled=True,
    contour_colors=["#4d4d4d", "#1f77b4", "#d95f02", "#1b9e77"],
    contour_ls=["-", "-", "--", "-"],
    contour_lws=[1.3, 1.4, 1.4, 1.4],
)
g3.export("figures/fig3_lcdm_consistency_triangle.pdf")
g3.export("figures/fig3_lcdm_consistency_triangle.png", dpi=300)
plt.close("all")
gc.collect()

print("\n[SUCCESS] All 3 publication figures saved in ~/crest_lcdm_mcmc/figures/ !")
