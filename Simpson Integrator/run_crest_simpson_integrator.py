import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import simpson


def compute_T_bz(u_array, nx, ny, nz, sin_theta, theta, phi):
    """Evaluates the 2D spherical Simpson integral of the 3D cubic dispersion kernel."""
    results = np.zeros_like(u_array, dtype=float)
    for idx, u in enumerate(u_array):
        arg_x = 0.5 * np.pi * u * nx
        arg_y = 0.5 * np.pi * u * ny
        arg_z = 0.5 * np.pi * u * nz

        dispersion_sum = np.sin(arg_x) ** 2 + np.sin(arg_y) ** 2 + np.sin(arg_z) ** 2
        v_phase = (2.0 / (np.pi * u)) * np.sqrt(dispersion_sum)
        integrand = v_phase * sin_theta

        integral_phi = simpson(integrand, x=phi, axis=1)
        integral_2D = simpson(integral_phi, x=theta, axis=0)
        results[idx] = integral_2D / (4.0 * np.pi)
    return results


def compute_T_pade(u_array):
    """Evaluates the Pade [0/1] rational-resummed effective transfer operator."""
    return 1.0 / np.sqrt(1.0 + (np.pi**2 / 20.0) * (u_array**2))


def run_crest_simpson_integrator():
    print("=== CREST PRODUCTION 3D BRILLOUIN & PADE KERNEL VERIFIER ===")

    N_theta = 120
    N_phi = 240
    theta = np.linspace(1e-6, np.pi - 1e-6, N_theta + 1)
    phi = np.linspace(0.0, 2.0 * np.pi, N_phi + 1)

    THETA, PHI = np.meshgrid(theta, phi, indexing="ij")
    sin_theta = np.sin(THETA)
    nx = np.sin(THETA) * np.cos(PHI)
    ny = np.sin(THETA) * np.sin(PHI)
    nz = np.cos(THETA)

    # 1. Discrete Benchmark Verification Table
    u_benchmarks = np.array([1e-5, 0.10, 0.25, 0.50, 0.75, 1.00])
    T_bz_bench = compute_T_bz(u_benchmarks, nx, ny, nz, sin_theta, theta, phi)
    T_pade_bench = compute_T_pade(u_benchmarks)

    print("-" * 78)
    print(f"{'u = k/k_c':<12} | {'3D BZ Simpson':<18} | {'Pade [0/1] T_eff':<18} | {'Status'}")
    print("-" * 78)
    for u, tbz, tp in zip(u_benchmarks, T_bz_bench, T_pade_bench):
        status = "IR Continuum Limit" if u < 1e-4 else "UV Regularized"
        print(f"{u:<12.5f} | {tbz:<18.8f} | {tp:<18.8f} | {status}")
    print("-" * 78)

    T_eff_1 = compute_T_pade(1.0)
    r_1 = (1.0 - T_eff_1) / (1.0 + T_eff_1)
    xi_fresnel = r_1**2
    print(f"\nPade Boundary T_eff(1)     : {T_eff_1:.6f}")
    print(f"Fresnel Reflection r(1)    : {r_1:.6f}")
    print(f"Fresnel Coupling xi_fresnel: {xi_fresnel:.6f} (Benchmark: 0.0100)\n")

    # 2. High-Resolution Curves & Residuals
    u_dense = np.linspace(1e-4, 1.0, 150)
    T_bz_dense = compute_T_bz(u_dense, nx, ny, nz, sin_theta, theta, phi)
    T_pade_dense = compute_T_pade(u_dense)

    u_taylor = np.linspace(1e-4, 0.45, 80)
    T_taylor = 1.0 - (np.pi**2 / 40.0) * (u_taylor**2)

    u_res = np.linspace(0.02, 0.40, 20)
    res_bz = np.abs(compute_T_bz(u_res, nx, ny, nz, sin_theta, theta, phi) - (1.0 - (np.pi**2 / 40.0) * (u_res**2)))
    res_pade = np.abs(compute_T_pade(u_res) - (1.0 - (np.pi**2 / 40.0) * (u_res**2)))

    # 3. Two-Panel Publication Plot
    plt.style.use(
        "seaborn-v0_8-whitegrid"
        if "seaborn-v0_8-whitegrid" in plt.style.available
        else "default"
    )
    fig, (ax1, ax2) = plt.subplots(
        2,
        1,
        figsize=(8.8, 6.8),
        dpi=300,
        gridspec_kw={"height_ratios": [2.2, 1]},
        sharex=True,
    )

    ax1.plot(
        u_dense,
        T_bz_dense,
        color="#08519c",
        linewidth=2.3,
        label=r"3D Brillouin Simpson Quadrature $\mathcal{T}_{\mathrm{BZ}}(u)$",
    )
    ax1.plot(
        u_dense,
        T_pade_dense,
        color="#1b7837",
        linestyle="-.",
        linewidth=2.2,
        label=r"Pad'e $[0/1]$ Resummed Operator $\mathcal{T}_{\mathrm{eff}}(u) = (1 + \frac{\pi^2}{20}u^2)^{-1/2}$",
    )
    ax1.plot(
        u_taylor,
        T_taylor,
        color="#cb181d",
        linestyle="--",
        linewidth=1.9,
        label=r"Analytic IR Taylor Series: $1 - \frac{\pi^2}{40}u^2$",
    )
    ax1.scatter(
        u_benchmarks,
        T_pade_bench,
        color="#ff7f00",
        edgecolor="black",
        zorder=5,
        s=50,
        label=r"Pad'e Benchmarks ($\mathcal{T}_{\mathrm{eff}}(1) = 0.81828$)",
    )

    ax1.annotate(
        f"IR Continuum Limit\n{T_bz_bench[0]:.10f}",
        xy=(0.0, T_bz_bench[0]),
        xytext=(0.12, 0.965),
        arrowprops=dict(arrowstyle="->", color="black", lw=1.1),
        fontsize=9.2,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#eef2ff", edgecolor="#4f46e5"),
    )
    ax1.annotate(
        f"Pad'e Cutoff Value: {T_eff_1:.5f}\n(Fresnel $\\xi_{{\\mathrm{{fresnel}}}} = {xi_fresnel:.4f}$)",
        xy=(1.0, T_eff_1),
        xytext=(0.50, 0.865),
        arrowprops=dict(arrowstyle="->", color="black", lw=1.1),
        fontsize=9.2,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#ecfdf5", edgecolor="#059669"),
    )
    ax1.annotate(
        f"3D BZ Boundary: {T_bz_bench[-1]:.5f}",
        xy=(1.0, T_bz_bench[-1]),
        xytext=(0.54, 0.765),
        arrowprops=dict(arrowstyle="->", color="black", lw=1.1),
        fontsize=9.2,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#fff1f2", edgecolor="#e11d48"),
    )

    ax1.set_ylabel(r"Effective Transfer Kernel $\mathcal{T}(u)$", fontsize=12, fontweight="bold")
    ax1.set_title(
        r"3D Cubic Lattice Dispersion vs. Pad'e-Resummed EFT Transfer Operator",
        fontsize=12.8,
        pad=10,
        fontweight="bold",
    )
    ax1.set_ylim(0.73, 1.025)
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(loc="lower left", frameon=True, framealpha=0.95, facecolor="white", fontsize=8.8)

    ax2.semilogy(
        u_res,
        res_bz,
        color="#08519c",
        marker="s",
        markersize=4.2,
        linewidth=1.5,
        label=r"$|\mathcal{T}_{\mathrm{BZ}}(u) - \mathcal{T}_{\mathrm{Taylor}}(u)|$",
    )
    ax2.semilogy(
        u_res,
        res_pade,
        color="#1b7837",
        marker="o",
        markersize=4.2,
        linewidth=1.5,
        label=r"$|\mathcal{T}_{\mathrm{eff}}(u) - \mathcal{T}_{\mathrm{Taylor}}(u)|$",
    )
    ax2.set_xlabel(r"Normalized Wavenumber $u = k/k_c$", fontsize=12, fontweight="bold")
    ax2.set_ylabel("IR Residual", fontsize=11, fontweight="bold")
    ax2.set_xlim(-0.02, 1.02)
    ax2.set_ylim(1e-7, 3e-3)
    ax2.grid(True, which="both", linestyle=":", alpha=0.6)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.95, facecolor="white", fontsize=9.0)

    plt.tight_layout()
    fig.savefig("crest_brillouin_kernel.png", dpi=300)
    fig.savefig("crest_brillouin_kernel.pdf")
    plt.close(fig)
    print("Saved updated 'crest_brillouin_kernel.png' and 'crest_brillouin_kernel.pdf'.")


if __name__ == "__main__":
    run_crest_simpson_integrator()