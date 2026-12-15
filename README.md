# Cosmological Regularized Effective Spectral Transfer: Verification Suite (v2.0)

[![Zenodo Concept DOI](https://img.shields.io/badge/Zenodo%20Concept%20DOI-10.5281%2Fzenodo.23864785-0f4c81)](https://doi.org/10.5281/zenodo.23864785)
[![Zenodo Software (v2.0)](https://img.shields.io/badge/Zenodo%20Software%20(v2.0)-10.5281%2Fzenodo.25240490-1b7837)](https://doi.org/10.5281/zenodo.25240490)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0003--1557--244X-a6ce39)](https://orcid.org/0009-0003-1557-244X)
[![Python](https://img.shields.io/badge/Python-3.8%2B-3776ab)](https://www.python.org/)

Numerical solvers, custom `CAMB` Einstein–Boltzmann theory wrapper (`crest_lcdm_theory`), multi-survey `Cobaya` MCMC configurations, converged post-burn-in chains, `GetDist` statistical summaries, nested `Py-BOBYQA` frequentist minimizers, and publication figure scripts accompanying:

> **Dev S. Patel**, *Cosmological Regularized Effective Spectral Transfer: An Effective Field Theory of UV-Regularized Cosmological Perturbations, CAMB Implementation, and Multi-Survey CMB Likelihood Bounds*, Zenodo Preprint (2026), [`doi: 10.5281/zenodo.23864785`](https://doi.org/10.5281/zenodo.23864785).

---

## 1. Theoretical & Phenomenological Overview

This repository implements a smooth ultraviolet (UV) dispersion-regularized effective field theory (EFT) for primordial scalar perturbations. Orientation-averaged 3D tight-binding cubic Brillouin dispersion resummed via a `[0/1]` Padé rational kernel defines the effective transfer operator and modulated primordial curvature spectrum:

- **Padé `[0/1]` Transfer Operator:** `T_eff(u) = (1 + (π² / 20) u²)⁻¹/²`, where `u ≡ k / k_c`
- **Modulated Primordial Spectrum:** `P_R(k) = P_0(k) [1 − ξ_reg (1 − T_eff²(k / k_c))]`
- **Fresnel Reflection Benchmark:** `ξ_fresnel ≡ [(1 − T_eff(1)) / (1 + T_eff(1))]² ≈ 0.0100`

Finite recombination visibility thickness (`Δχ_rec ~ 150–250 Mpc`) smears out microscopic Bogoliubov mode ringing and isolates a smooth, monotonic power suppression across the high-multipole CMB acoustic damping tail (`ℓ > 2000`).

---

## 2. Repository Directory Structure

```text
CREST-Solvers-and-Figures/
├── Riccati-Bogoliubov Solver/
│   ├── run_crest_rk4_riccati_solver.py
│   └── crest_riccati_emergence.{pdf,png}
├── Simpson Integrator/
│   ├── run_crest_simpson_integrator.py
│   └── crest_brillouin_kernel.{pdf,png}
├── CAMB Boltzmann Pipeline/
│   ├── run_crest_camb_production.py
│   ├── boltzmann_deficit_summary.txt
│   └── crest_camb_deficit.{pdf,png}
└── Cobaya MCMC Pipeline/
    ├── theory/
    │   └── crest_lcdm_theory.py
    ├── tests/
    │   └── verify_crest_lcdm.py
    ├── configs/
    │   ├── baseline_lcdm_PR4_ACT_SPT.yaml
    │   ├── crest_lcdm_locked_PR4_ACT_SPT.yaml
    │   ├── crest_lcdm_free_PR4_ACT_SPT.yaml
    │   └── crest_lcdm_alens_free_PR4_ACT_SPT.yaml
    ├── chains/
    │   ├── baseline_lcdm_PR4_ACT_SPT.{1.txt,2.txt,covmat}
    │   ├── crest_lcdm_locked_PR4_ACT_SPT.{1.txt,2.txt,covmat}
    │   ├── crest_lcdm_free_PR4_ACT_SPT.{1.txt,2.txt,covmat}
    │   └── crest_lcdm_alens_free_PR4_ACT_SPT.{1.txt,2.txt,covmat}
    ├── getdist/
    │   ├── generate_getdist_stats.py
    │   └── <run_prefix>.{margestats,likestats,covmat,corr,converge}
    ├── results/
    │   ├── run_all_minimizers.py
    │   ├── min_{baseline,locked,free,alens_free}.bestfit(.txt)
    │   ├── crest_4model_mle_summary.txt
    │   └── crest_4model_table.tex
    └── figures/
        ├── make_crest_figures.py
        ├── fig1_crest_degeneracy_triangle.{pdf,png}
        ├── fig2_eft_damping_bounds.{pdf,png}
        └── fig3_lcdm_consistency_triangle.{pdf,png}
```

---

## 3. Multi-Survey CMB Constraints (Planck PR4 + ACT DR6 + SPT-3G)

Marginalized 68% C.L. posterior constraints (`GetDist`), 95% C.L. UV damping bounds (`ξ_reg ≥ 0`, uniform `k_c` prior), and nested `Py-BOBYQA` frequentist metrics across the four-model hypothesis ladder:

| Parameter | `baseline_lcdm` (`ξ_reg ≡ 0`) | `crest_lcdm_locked` (`ξ_reg ≡ 0.0100`) | `crest_lcdm_free` (Free `ξ_reg`) | `crest_lcdm_alens_free` (Free `ξ_reg, A_lens`) |
| :--- | :---: | :---: | :---: | :---: |
| `A_lens` | `1` (fixed) | `1` (fixed) | `1` (fixed) | `1.041 ± 0.030` |
| `H₀` [km s⁻¹ Mpc⁻¹] | `67.80 ± 0.45` | `67.73 ± 0.40` | `67.74 ± 0.36` | `67.67 ± 0.50` |
| `100 Ω_b h²` | `2.243 ± 0.009` | `2.243 ± 0.009` | `2.239 ± 0.008` | `2.238 ± 0.011` |
| `Ω_c h²` | `0.11879 ± 0.00106` | `0.11898 ± 0.00096` | `0.11885 ± 0.00087` | `0.11941 ± 0.00114` |
| `τ_reio` | `0.0654 ± 0.0039` | `0.0650 ± 0.0063` | `0.0630 ± 0.0064` | `0.0611 ± 0.0071` |
| `n_s` | `0.9709 ± 0.0030` | `0.9710 ± 0.0033` | `0.9638 ± 0.0061` | `0.9672 ± 0.0039` |
| `10⁹ A_s` | `2.102 ± 0.019` | `2.103 ± 0.028` | `2.086 ± 0.032` | `2.110 ± 0.029` |
| `ξ_reg` | `0` (fixed) | `0.0100` (fixed) | `−0.071 ± 0.093` | `+0.014 ± 0.038` |
| `k_c` [Mpc⁻¹] (95% C.L., Unif.) | — | `> 0.193` (`ℓ_c > 2677`) | `[0.155, 1.910]` | `[0.155, 0.652]` |
| `δ_damp(0.20)` (95% C.L.) | — | `< 0.0035` | `< 0.0044` | `< 0.0053` |
| `Δχ²_MLE` (nested BOBYQA) | `0.00` | `−3.63` | `−5.55` | `−26.59` |
| `ΔAIC` | `0.00` | `−1.63` | `−1.55` | `−20.59` |

---

## 4. Quick Reproduction Commands

Requires Python 3 with `numpy`, `scipy`, `matplotlib`, `camb`, `cobaya` (with `planck_2018_lowl.TT`, `planck_2020_lollipop.lowE`, `planck_2020_hillipop.TTTEEE`, `act_dr6`, and `spt3g_2018` likelihoods), `getdist`, and `pybobyqa`:

```bash
# 1. Primordial Riccati Evolution and 3D Brillouin Dispersion
python3 "Riccati-Bogoliubov Solver/run_crest_rk4_riccati_solver.py"
python3 "Simpson Integrator/run_crest_simpson_integrator.py"

# 2. Boltzmann Wrapper Verification and High-l Damping Spectra
cd "Cobaya MCMC Pipeline"
export PYTHONPATH="$PWD/theory:$PYTHONPATH"
python3 tests/verify_crest_lcdm.py
cd "../CAMB Boltzmann Pipeline"
python3 run_crest_camb_production.py

# 3. Post-Processing, Frequentist Minimizers, and Figures
cd "../Cobaya MCMC Pipeline"
python3 getdist/generate_getdist_stats.py
python3 results/run_all_minimizers.py
python3 figures/make_crest_figures.py
```

---

## 5. Citation

```bibtex
@misc{patel2026crest,
  author    = {Patel, Dev S.},
  title     = {{Cosmological Regularized Effective Spectral Transfer: An Effective Field Theory of UV-Regularized Cosmological Perturbations, CAMB Implementation, and Multi-Survey CMB Likelihood Bounds}},
  year      = {2026},
  month     = {dec},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.23864785},
  url       = {https://doi.org/10.5281/zenodo.23864785}
}
```
