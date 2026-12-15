import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import camb

plt.rcParams.update({
    "font.family": "serif",
    "mathtext.fontset": "cm",
    "axes.linewidth": 1.0,
})

# Joint Planck PR4 + ACT DR6 + SPT-3G posterior cosmology (crest_lcdm_locked median)
COSMO = {
    "H0": 67.725,
    "ombh2": 0.022425,
    "omch2": 0.11898,
    "tau": 0.0649,
    "ns": 0.9710,
    "As": 2.1029e-9,
}
XI_FRESNEL = 0.0100

def compute_cmb_spectra(kc=None, xi=0.0):
    pars = camb.CAMBparams()
    pars.set_cosmology(
        H0=COSMO["H0"],
        ombh2=COSMO["ombh2"],
        omch2=COSMO["omch2"],
        tau=COSMO["tau"],
        mnu=0.06,
        nnu=3.044,
    )
    pars.set_for_lmax(5200, lens_potential_accuracy=1)
    if kc is None or xi == 0.0:
        pars.InitPower.set_params(As=COSMO["As"], ns=COSMO["ns"], r=0.0)
    else:
        ks = np.geomspace(1e-4, 5.0, 3000)
        P0 = COSMO["As"] * (ks / 0.05) ** (COSMO["ns"] - 1.0)
        T_sq = 1.0 / (1.0 + (np.pi**2 / 20.0) * (ks / kc) ** 2)
        P_mod = P0 * (1.0 - xi * (1.0 - T_sq))
        pars.set_initial_power_table(ks, P_mod, effective_ns_for_nonlinear=COSMO["ns"])
    results = camb.get_results(pars)
    return results.get_cmb_power_spectra(pars, CMB_unit="muK")["total"]

def main():
    print("=== CREST PRODUCTION CAMB BOLTZMANN PIPELINE (PR4 + ACT DR6 + SPT-3G) ===", flush=True)
    cls_base = compute_cmb_spectra(None, 0.0)
    ells = np.arange(cls_base.shape[0])

    benchmarks = [
        (r"Uniform 95% C.L. Bound ($k_c = 0.193\,\mathrm{Mpc}^{-1}$)", 0.193, "#b83227", "-",  2.1),
        (r"LogUniform Median ($k_c = 0.418\,\mathrm{Mpc}^{-1}$)",      0.418, "#1f77b4", "--", 1.9),
        (r"Uniform Median ($k_c = 1.317\,\mathrm{Mpc}^{-1}$)",         1.317, "#1b9e77", "-.", 1.8),
    ]
    bins = [(2000, 3000), (3000, 4000), (4000, 5000)]

    summary_lines = [
        "# Fractional CMB Damping-Tail Power Deficits <Delta C_l / C_l^LCDM> (%)",
        "# Posterior Cosmology: H0=67.725, ombh2=0.022425, omch2=0.11898, tau=0.0649, ns=0.9710, As=2.1029e-9",
        "# Theory-locked Fresnel coupling: xi_reg = 0.0100",
        "-" * 92,
    ]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9.2, 6.6), sharex=True, constrained_layout=True)
    mask = (ells >= 2) & (ells <= 5000)
    l_plot = ells[mask]

    for label, kc_val, col, ls, lw in benchmarks:
        cls_mod = compute_cmb_spectra(kc_val, XI_FRESNEL)
        d_tt = 100.0 * (cls_mod[mask, 0] - cls_base[mask, 0]) / cls_base[mask, 0]
        d_ee = 100.0 * (cls_mod[mask, 1] - cls_base[mask, 1]) / cls_base[mask, 1]

        ax1.plot(l_plot, d_tt, color=col, linestyle=ls, linewidth=lw, label=label)
        ax2.plot(l_plot, d_ee, color=col, linestyle=ls, linewidth=lw, label=label)

        row_parts = [f"k_c={kc_val:.3f} Mpc^-1"]
        for lmin, lmax in bins:
            sl = slice(lmin, lmax + 1)
            m_tt = 100.0 * np.mean((cls_mod[sl, 0] - cls_base[sl, 0]) / cls_base[sl, 0])
            m_ee = 100.0 * np.mean((cls_mod[sl, 1] - cls_base[sl, 1]) / cls_base[sl, 1])
            row_parts.append(f"[{lmin},{lmax}]: TT={m_tt:+.4f}%, EE={m_ee:+.4f}%")
        line_str = " | ".join(row_parts)
        print(line_str, flush=True)
        summary_lines.append(line_str)

    with open("boltzmann_deficit_summary.txt", "w") as fp:
        fp.write("\n".join(summary_lines) + "\n")

    # Shade high-l damping tail windows & Popperian null threshold
    for ax in (ax1, ax2):
        ax.axhline(0.0, color="black", lw=0.9, alpha=0.6)
        ax.axhline(-0.15, color="#4a5568", ls=":", lw=1.2, label=r"Popperian Null Threshold ($-0.15\%$)" if ax is ax1 else None)
        ax.axvspan(2000, 3000, color="#edf2f7", alpha=0.55, zorder=0)
        ax.axvspan(3000, 4000, color="#e2e8f0", alpha=0.55, zorder=0)
        ax.axvspan(4000, 5000, color="#cbd5e0", alpha=0.45, zorder=0)
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.set_ylim(-0.95, 0.06)

    ax1.set_ylabel(r"$\Delta C_\ell^{TT} / C_\ell^{TT,\Lambda\mathrm{CDM}}\;[\%]$", fontsize=11.5, fontweight="bold")
    ax1.set_title(r"Linear Boltzmann Damping-Tail Suppression ($\xi_{\mathrm{reg}} = \xi_{\mathrm{fresnel}} = 0.0100$)", fontsize=12.5, fontweight="bold")
    ax1.legend(loc="lower left", frameon=True, framealpha=0.94, fontsize=9.5)

    ax2.set_ylabel(r"$\Delta C_\ell^{EE} / C_\ell^{EE,\Lambda\mathrm{CDM}}\;[\%]$", fontsize=11.5, fontweight="bold")
    ax2.set_xlabel(r"Angular Multipole $\ell$", fontsize=11.5, fontweight="bold")
    ax2.set_xlim(2, 5000)

    fig.savefig("crest_camb_deficit.pdf")
    fig.savefig("crest_camb_deficit.png", dpi=300)
    plt.close(fig)
    print("Saved updated crest_camb_deficit.pdf, crest_camb_deficit.png, and boltzmann_deficit_summary.txt", flush=True)

if __name__ == "__main__":
    main()
