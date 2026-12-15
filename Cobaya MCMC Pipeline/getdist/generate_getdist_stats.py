import glob, os
import numpy as np
from getdist import MCSamples

runs = [
    ("baseline_lcdm_PR4_ACT_SPT",          "Baseline LCDM"),
    ("crest_lcdm_locked_PR4_ACT_SPT",      "CREST Locked (xi_reg=0.01)"),
    ("crest_lcdm_free_PR4_ACT_SPT",        "CREST Free"),
    ("crest_lcdm_alens_free_PR4_ACT_SPT",  "CREST + Alens Free"),
]

def load_post_burn_chains(prefix, burn=0.4):
    files = sorted(glob.glob(f"chains/{prefix}.[0-9]*.txt"))
    if not files:
        raise FileNotFoundError(f"No chain files found for {prefix}")

    raw_cols = open(files[0]).readline().lstrip("#").split()[2:]
    seen, cols = {}, []
    for c in raw_cols:
        seen[c] = seen.get(c, 0) + 1
        cols.append(c if seen[c] == 1 else f"{c}_{seen[c]}")

    keep_idx = [i for i, c in enumerate(cols) if not c.startswith("minuslog") and c != "chi2"]
    keep_names = [cols[i] for i in keep_idx]

    chain_blocks = []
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
        chain_blocks.append(arr[int(burn * len(arr)):])

    d = np.vstack(chain_blocks)
    w = d[:, 0]
    ll = d[:, 1]
    s = d[:, 2:][:, keep_idx]

    samples = MCSamples(
        samples=s,
        weights=w,
        loglikes=ll,
        names=keep_names,
        labels=keep_names,
        settings={"ignore_rows": 0.0},
    )
    return samples, chain_blocks, keep_idx, keep_names

os.makedirs("getdist", exist_ok=True)

for prefix, label in runs:
    print(f"Processing GetDist stats for {label} ({prefix})...", flush=True)
    smp, blocks, keep_idx, keep_names = load_post_burn_chains(prefix, burn=0.4)
    out_base = os.path.join("getdist", prefix)

    # 1. Marginalized 1D stats (.margestats)
    marge = smp.getMargeStats()
    marge.saveAsText(f"{out_base}.margestats")

    # 2. Best-fit & N-D likelihood bounds (.likestats)
    like = smp.getLikeStats()
    like.saveAsText(f"{out_base}.likestats")

    # 3. Parameter covariance (.covmat) & correlation matrix (.corr)
    cov = smp.getCovMat()
    cov.saveToFile(f"{out_base}.covmat")
    corr = smp.getCorrelationMatrix()
    np.savetxt(f"{out_base}.corr", corr, header=" ".join(keep_names), comments="# ", fmt="%10.5f")

    # 4. Per-parameter Gelman-Rubin R-1 & effective sample count (.converge)
    n_eff = smp.getEffectiveSamples()
    with open(f"{out_base}.converge", "w") as fp:
        fp.write(f"# Gelman-Rubin 1D R-1 Convergence Diagnostics for {prefix}\n")
        fp.write(f"# Post-burn-in total rows = {len(smp.weights)}, Effective samples (N_eff) = {n_eff:.1f}\n")
        fp.write(f"# {'Parameter':<28} {'R-1 (1D)':>12}\n")
        for j, name in enumerate(keep_names):
            col_i = keep_idx[j]
            means, vars_ = [], []
            for blk in blocks:
                v, w = blk[:, 2 + col_i], blk[:, 0]
                m = np.sum(w * v) / np.sum(w)
                var = np.sum(w * (v - m) ** 2) / np.sum(w)
                means.append(m)
                vars_.append(var)
            W = np.mean(vars_)
            r1 = float(np.var(means, ddof=1) / W) if (W > 0 and len(means) > 1) else 0.0
            fp.write(f"  {name:<28} {r1:12.5f}\n")

print("\n[DONE] All 4-model GetDist statistical summaries generated in ~/crest_lcdm_mcmc/getdist/")
