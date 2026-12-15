import warnings
import numpy as np
from cobaya.model import get_model

warnings.filterwarnings("error")  # Catch any runtime/spline warnings immediately

# 1. IR (k -> 0) and true UV (k >> k_c) asymptotic check
As, ns, pivot = 2.1e-9, 0.9649, 0.05
for kc in [0.05, 0.25]:
    ks_ext = np.geomspace(1e-5, 100.0 * kc, 4000)
    P_0 = As * (ks_ext / pivot) ** (ns - 1.0)
    for xi in [0.0, 0.010, 0.10]:
        u = ks_ext / kc
        T_sq = 1.0 / (1.0 + (np.pi**2 / 20.0) * (u**2))
        P_mod = P_0 * (1.0 - xi * (1.0 - T_sq))
        assert np.all(np.isfinite(P_mod)) and np.all(P_mod > 0), "Non-finite or non-positive P_mod!"
        ir_ratio = P_mod[0] / P_0[0]
        uv_ratio = P_mod[-1] / P_0[-1]
        expected_uv = 1.0 - xi
        print(
            f"kc={kc:4.2f}, xi={xi:5.3f} | "
            f"IR(k->0)={ir_ratio:.8f} | "
            f"UV(k=100*kc)={uv_ratio:.6f} (target 1-xi={expected_uv:.6f}, diff={abs(uv_ratio-expected_uv):.2e})"
        )

# 2. Cobaya Cl and chi2 parity at xi_reg = 0 vs standard CAMB
base_params = {
    "ombh2": 0.02237,
    "omch2": 0.1200,
    "cosmomc_theta": 0.0104092,
    "tau": 0.0544,
    "As": np.exp(3.044) * 1e-10,
    "ns": 0.9649,
}

def make_info(theory_dict, extra_params=None):
    return {
        "params": {**base_params, **(extra_params or {})},
        "theory": theory_dict,
        "likelihood": {
            "cl_probe": {
                "external": lambda _self=None: 0.0,
                "requires": {"Cl": {"tt": 2500, "ee": 2500}},
            }
        },
    }

m_std = get_model(make_info({"camb": {"extra_args": {"lens_potential_accuracy": 1}}}))
m_crest = get_model(
    make_info(
        {"crest_lcdm_theory.crest_lcdm_theory": {"extra_args": {"lens_potential_accuracy": 1}}},
        {"k_c": 0.25, "xi_reg": 0.0},
    )
)

m_std.logposterior({})
m_crest.logposterior({})

cl_std_tt = m_std.provider.get_Cl(ell_factor=True)["tt"][2:2501]
cl_crest_tt = m_crest.provider.get_Cl(ell_factor=True)["tt"][2:2501]

rel_tt = np.abs(cl_crest_tt - cl_std_tt) / cl_std_tt
# Cosmic-variance-like mock chi2 proxy to quantify numerical offset on chi2 scale
ells = np.arange(2, 2501)
cv_sigma = np.sqrt(2.0 / (2.0 * ells + 1.0)) * cl_std_tt
chi2_diff_proxy = np.sum(((cl_crest_tt - cl_std_tt) / cv_sigma) ** 2)

print(f"\nCl^TT max rel diff:    {rel_tt.max():.6e}")
print(f"Cl^TT median rel diff: {np.median(rel_tt):.6e}")
print(f"CV-weighted chi2 diff proxy (xi=0 vs CAMB): {chi2_diff_proxy:.6e}")
