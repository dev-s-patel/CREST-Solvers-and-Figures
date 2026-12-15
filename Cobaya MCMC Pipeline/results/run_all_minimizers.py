import glob, os, time
import numpy as np
from cobaya.yaml import yaml_load_file
from cobaya.run import run

models = [
    ("baseline",   "Baseline LCDM",      "configs/baseline_lcdm_PR4_ACT_SPT.yaml",          "chains/baseline_lcdm_PR4_ACT_SPT"),
    ("locked",     "CREST Locked",       "configs/crest_lcdm_locked_PR4_ACT_SPT.yaml",      "chains/crest_lcdm_locked_PR4_ACT_SPT"),
    ("free",       "CREST Free",         "configs/crest_lcdm_free_PR4_ACT_SPT.yaml",        "chains/crest_lcdm_free_PR4_ACT_SPT"),
    ("alens_free", "CREST + Alens Free", "configs/crest_lcdm_alens_free_PR4_ACT_SPT.yaml",  "chains/crest_lcdm_alens_free_PR4_ACT_SPT"),
]

def get_best_point_and_cov(prefix, sampled_params):
    files = sorted(glob.glob(f"{prefix}.[0-9]*.txt"))
    raw_cols = open(files[0]).readline().lstrip("#").split()[2:]
    seen, cols = {}, []
    for c in raw_cols:
        seen[c] = seen.get(c, 0) + 1
        cols.append(c if seen[c] == 1 else f"{c}_{seen[c]}")
    cmap = {n: i for i, n in enumerate(cols)}

    all_rows, post_rows = [], []
    for f in files:
        rows, ncols = [], None
        with open(f) as fp:
            for line in fp:
                if line.startswith("#") or not line.strip():
                    continue
                parts = line.split()
                if ncols is None:
                    ncols = len(parts)
                if len(parts) == ncols:
                    rows.append([float(x) for x in parts])
        arr = np.array(rows)
        all_rows.append(arr)
        post_rows.append(arr[int(0.4 * len(arr)):])

    d_all = np.vstack(all_rows)
    d_post = np.vstack(post_rows)

    if "chi2" in cmap:
        mll = 0.5 * d_all[:, 2 + cmap["chi2"]]
    elif "minuslogprior" in cmap:
        mll = d_all[:, 1] - d_all[:, 2 + cmap["minuslogprior"]]
    else:
        mll = d_all[:, 1]

    best_idx = int(np.argmin(mll))
    best_row = d_all[best_idx]
    best_dict = {p: float(best_row[2 + cmap[p]]) for p in sampled_params if p in cmap}

    valid_params = [p for p in sampled_params if p in cmap]
    X = np.column_stack([d_post[:, 2 + cmap[p]] for p in valid_params])
    w = d_post[:, 0]
    cov = np.cov(X, rowvar=False, aweights=w)
    cov = 0.5 * (cov + cov.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    eigvals = np.maximum(eigvals, 1e-12)
    cov_spd = (eigvecs * eigvals) @ eigvecs.T
    cov_spd = 0.5 * (cov_spd + cov_spd.T)
    return best_dict, float(2.0 * mll[best_idx]), valid_params, cov_spd

def read_existing_minimum(min_txt_path):
    if not os.path.exists(min_txt_path):
        return None
    lines = [l.strip() for l in open(min_txt_path) if l.strip()]
    if len(lines) < 2 or not lines[0].startswith("#"):
        return None
    cols = lines[0].lstrip("#").split()
    vals = [float(x) for x in lines[-1].split()]
    if len(cols) != len(vals):
        return None
    return dict(zip(cols, vals))

summary = []
base_mle = None

for tag, label, cfg_path, chain_prefix in models:
    t0 = time.time()
    info = yaml_load_file(cfg_path)
    sampled = [k for k, v in info["params"].items() if isinstance(v, dict) and "prior" in v]
    best_dict, chain_chi2, cov_params, cov_spd = get_best_point_and_cov(chain_prefix, sampled)

    existing = read_existing_minimum(f"results/min_{tag}.minimum.txt")
    if existing is not None and "chi2" in existing:
        mle_chi2 = float(existing["chi2"])
        if base_mle is None:
            base_mle = mle_chi2
        dchi2 = mle_chi2 - base_mle
        extra = [f"{k}={existing[k]:.4g}" for k in ["Alens", "k_c", "xi_reg", "H0", "ns"] if k in existing]
        line = f"{label:<19} | ChainBest={chain_chi2:10.3f} | MLE_chi2={mle_chi2:10.3f} | dchi2={dchi2:+7.3f} | cached | {', '.join(extra)}"
        summary.append(line)
        print(f"[DONE]  {line}", flush=True)
        continue

    print(f"\n{'='*65}\n[START] {label} ({cfg_path})\n{'='*65}", flush=True)
    print(f"Seeded from chain best pure-likelihood chi2 = {chain_chi2:.3f}", flush=True)

    for p, val in best_dict.items():
        if isinstance(info["params"].get(p), dict):
            pr = info["params"][p]["prior"]
            if "min" in pr and "max" in pr:
                eps = 1e-7 * (pr["max"] - pr["min"])
                val = float(np.clip(val, pr["min"] + eps, pr["max"] - eps))
            info["params"][p]["ref"] = val

    spd_path = f"results/min_{tag}_spd.covmat"
    np.savetxt(spd_path, cov_spd, header=" ".join(cov_params), comments="# ", fmt="%.16e")

    info["output"] = f"results/min_{tag}"
    info["force"] = True
    info["sampler"] = {
        "minimize": {
            "method": "bobyqa",
            "ignore_prior": True,
            "max_evals": 2500,
            "best_of": 2,
            "confidence_for_unbounded": 0.9999995,
            "covmat": spd_path,
            "covmat_params": None,
        }
    }

    updated_info, sampler = run(info)
    row = sampler.products()["minimum"].data.iloc[0]
    mle_chi2 = float(row["chi2"]) if "chi2" in row.index else float(2.0 * row["minuslogpost"])
    if base_mle is None:
        base_mle = mle_chi2
    dchi2 = mle_chi2 - base_mle
    dt = (time.time() - t0) / 60.0

    extra = [f"{k}={float(row[k]):.4g}" for k in ["Alens", "k_c", "xi_reg", "H0", "ns"] if k in row.index]
    line = f"{label:<19} | ChainBest={chain_chi2:10.3f} | MLE_chi2={mle_chi2:10.3f} | dchi2={dchi2:+7.3f} | {dt:5.1f}m | {', '.join(extra)}"
    summary.append(line)
    print(f"[DONE]  {line}", flush=True)

print("\n" + "="*85)
print("=== FINAL 4-MODEL PURE-LIKELIHOOD MLE SUMMARY ===")
print("="*85)
for s in summary:
    print(s)

with open("results/crest_4model_mle_summary.txt", "w") as fp:
    fp.write("\n".join(summary) + "\n")
