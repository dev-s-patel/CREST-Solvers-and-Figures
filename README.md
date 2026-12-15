# Cosmological Regularized Effective Spectral Transfer (`CREST-Solvers-and-Figures`)

[![Preprint DOI (v2)](https://img.shields.io/badge/Zenodo%20Preprint%20(v2)-10.5281%2Fzenodo.25238474-blue.svg)](https://doi.org/10.5281/zenodo.25238474)
[![Concept DOI](https://img.shields.io/badge/Zenodo%20Concept%20DOI-10.5281%2Fzenodo.23864785-informational.svg)](https://doi.org/10.5281/zenodo.23864785)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0003--1557--244X-green.svg)](https://orcid.org/0009-0003-1557-244X)
[![License: CC BY 4.0](https://img.shields.io/badge/License-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)

Numerical solvers, custom `CAMB` Einstein–Boltzmann theory wrapper (`crest_lcdm_theory`), multi-survey `Cobaya` MCMC configurations, converged post-burn-in chains, `GetDist` statistical summaries, nested `Py-BOBYQA` frequentist minimizers, and publication figure scripts accompanying:

> **Cosmological Regularized Effective Spectral Transfer: An Effective Field Theory of UV-Regularized Cosmological Perturbations, CAMB Implementation, and Multi-Survey CMB Likelihood Bounds**  
> Dev S. Patel (December 15, 2026) — [https://doi.org/10.5281/zenodo.25238474](https://doi.org/10.5281/zenodo.25238474)

---

## 1. Theoretical & Phenomenological Overview

This repository implements a smooth ultraviolet (UV) dispersion regularizer in the primordial scalar curvature spectrum derived from orientation-averaged tight-binding cubic lattice dispersion coupled to Mukhanov–Sasaki Riccati–Bogoliubov mode evolution:

* **Padé $[0/1]$ Rational-Resummed Effective Transfer Operator:**
  $$\mathcal{T}_{\mathrm{eff}}(u) = \left(1 + \frac{\pi^2}{20}u^2\right)^{-1/2}, \qquad u \equiv \frac{k}{k_c}$$
* **Modulated Primordial Curvature Power Spectrum:**
  $$\mathcal{P}_{\mathcal{R}}(k) = \mathcal{P}_0(k)\left[1 - \xi_{\mathrm{reg}}\left(1 - \mathcal{T}_{\mathrm{eff}}^2(k/k_c)\right)\right]$$
* **Zero-Free-Parameter Fresnel Reflection Benchmark ($u = 1$):**
  $$\xi_{\mathrm{fresnel}} \equiv \left[\frac{1 - \mathcal{T}_{\mathrm{eff}}(1)}{1 + \mathcal{T}_{\mathrm{eff}}(1)}\right]^2 \approx 0.0100$$

---

## 2. Verified Repository Directory Structure

```text
CREST-Solvers-and-Figures/
|-- README.md
|-- Riccati-Bogoliubov Solver/
|   |-- run_crest_rk4_riccati_solver.py       # Explicit RK4 Riccati-Bogoliubov solver (Fig. 1)
|   |-- crest_riccati_emergence.{pdf,png}     # Mode emergence & symplectic unitarity check
|-- Simpson Integrator/
|   |-- run_crest_simpson_integrator.py       # 2D S^2 Simpson & Pade [0/1] verifier (Fig. 2)
|   |-- crest_brillouin_kernel.{pdf,png}      # 3D BZ vs. Pade & IR residual comparison
|-- CAMB Boltzmann Pipeline/
|   |-- run_crest_camb_production.py          # Line-of-sight TT/EE damping deficit script (Fig. 6)
|   |-- boltzmann_deficit_summary.txt         # Band-averaged deficits across l in [2000, 5000]
|   |-- crest_camb_deficit.{pdf,png}          # Fractional TT/EE damping-tail suppression plot
|-- Cobaya MCMC Pipeline/
    |-- theory/
    |   |-- crest_lcdm_theory.py              # Unclipped Pade-Fresnel CAMB theory wrapper
    |-- tests/
    |   |-- verify_crest_lcdm.py              # IR decoupling & numerical parity unit test
    |-- configs/
    |   |-- baseline_lcdm_PR4_ACT_SPT.yaml
    |   |-- crest_lcdm_locked_PR4_ACT_SPT.yaml
    |   |-- crest_lcdm_free_PR4_ACT_SPT.yaml
    |   |-- crest_lcdm_alens_free_PR4_ACT_SPT.yaml
    |-- chains/                               # Converged post-burn-in chains (.1.txt, .2.txt, .covmat)
    |-- getdist/
    |   |-- generate_getdist_stats.py         # Recomputes .margestats, .likestats, .covmat, .corr, .converge
    |   |-- <run_prefix>.{margestats,likestats,covmat,corr,converge}
    |-- results/
    |   |-- run_all_minimizers.py             # Nested pure-likelihood Py-BOBYQA minimizer
    |   |-- min_{baseline,locked,free,alens_free}.bestfit(.txt)
    |   |-- crest_4model_mle_summary.txt      # Verified 4-model nested dchi2_MLE summary
    |   |-- crest_4model_table.tex            # Publication LaTeX/REVTeX summary table
    |-- figures/
        |-- make_crest_figures.py             # Generates Figs. 3, 4, and 5 from converged chains
        |-- fig1_crest_degeneracy_triangle.{pdf,png}
        |-- fig2_eft_damping_bounds.{pdf,png}
        |-- fig3_lcdm_consistency_triangle.{pdf,png}
```

---

## 3. Summary of Multi-Survey Likelihood Results (Planck PR4 + ACT DR6 + SPT-3G)

| Observable / Metric | `baseline_lcdm` | `crest_lcdm_locked` ($\xi_{\mathrm{reg}}=0.01$) | `crest_lcdm_free` | `crest_lcdm_alens_free` |
| :--- | :---: | :---: | :---: | :---: |
| $A_{\mathrm{lens}}$ | $1$ (fixed) | $1$ (fixed) | $1$ (fixed) | $1.041 \pm 0.030$ |
| $H_0\;[\mathrm{km\,s^{-1}\,Mpc^{-1}}]$ | $67.80 \pm 0.45$ | $67.73 \pm 0.40$ | $67.74 \pm 0.36$ | $67.67 \pm 0.50$ |
| $n_s$ | $0.9709 \pm 0.0030$ | $0.9710 \pm 0.0033$ | $0.9638 \pm 0.0061$ | $0.9672 \pm 0.0039$ |
| $k_c\;[\mathrm{Mpc}^{-1}]$ ($95\%$ C.L., Unif.) | — | $> 0.193$ | $[0.155, 1.910]$ | $[0.155, 0.652]$ |
| Projected $\ell_c \equiv k_c D_M(z_*)$ ($95\%$ C.L., Unif.) | — | $> 2677$ | $> 2596$ | — |
| $\delta_{\mathrm{damp}}(0.20)$ ($95\%$ C.L., $\xi_{\mathrm{reg}} \ge 0$) | — | $< 0.0035$ | $< 0.0044$ | $< 0.0053$ |
| $\Delta\chi^2_{\mathrm{MLE}}$ (nested BOBYQA) | $0.00$ | $-3.63$ | $-5.55$ | $-26.59$ |
| $\Delta\mathrm{AIC}$ | $0.00$ | $-1.63$ | $-1.55$ | $-20.59$ |

---

## 4. Environment & Reproduction Commands

### Dependencies
* Python 3.10+ with `numpy`, `scipy`, `matplotlib`, `camb`, `cobaya`, `getdist`, and `pybobyqa`.
* Installed likelihood datasets for full MCMC reproduction: `planck_2018_lowl.TT`, `planck_2020_lollipop.lowE`, `planck_2020_hillipop.TTTEEE`, `act_dr6`, and `spt3g_2018`.

### Running Verification Pipelines

```bash
# 1. Primordial Riccati-Bogoliubov solver & 3D Brillouin Simpson quadrature
python3 "Riccati-Bogoliubov Solver/run_crest_rk4_riccati_solver.py"
python3 "Simpson Integrator/run_crest_simpson_integrator.py"

# 2. Boltzmann theory wrapper parity check & high-l damping spectra
cd "Cobaya MCMC Pipeline"
export PYTHONPATH="$PWD/theory:$PYTHONPATH"
python3 tests/verify_crest_lcdm.py
cd "../CAMB Boltzmann Pipeline"
python3 run_crest_camb_production.py

# 3. Post-processing, GetDist summaries, nested minimizers, and publication figures
cd "../Cobaya MCMC Pipeline"
export PYTHONPATH="$PWD/theory:$PYTHONPATH"
python3 getdist/generate_getdist_stats.py
python3 results/run_all_minimizers.py
python3 figures/make_crest_figures.py
```

---

## 5. Citation

```bibtex
@misc{Patel2026CREST,
  author       = {Patel, Dev S.},
  title        = {{Cosmological Regularized Effective Spectral Transfer: An Effective Field Theory of UV-Regularized Cosmological Perturbations, CAMB Implementation, and Multi-Survey CMB Likelihood Bounds}},
  year         = {2026},
  month        = dec,
  version      = {v2},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.25238474},
  url          = {[https://doi.org/10.5281/zenodo.25238474](https://doi.org/10.5281/zenodo.25238474)}
}
```
