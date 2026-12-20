#!/usr/bin/env python3
"""
STarAGI BSD v4 Stratified 42-Curve LMFDB/Cremona |Sha| Census Lab
==================================================================
Tests whether Nagao-Mestre residuals, GraphEDP multiplicative D_E(N),
and Non-Multiplicative Chebyshev Dyer-AP reach p < 0.01 statistical significance
across 42 verified rank-0 elliptic curves over Q spanning |Sha| in {1, 4, 9, 16, 25, 49},
with exact partial correlations controlling for conductor log(N) and BSD base factor
log(Omega * prod(c_p) / |E_tors|^2).

Data source: Official John Cremona / LMFDB `allbsd` database (`JohnCremona/ecdata`).
Zero hardcoded traces: every a_p is computed from minimal Weierstrass [a1..a6].
"""

from __future__ import annotations

import ast
import importlib.util
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats as sp_stats


V2_PATH = Path("/working_dir/c_b2633b552e1919ae/user_uploaded_files/ttl=63d/user_uploaded/Staragi Bsd V2 Deep Audit.py")
_spec = importlib.util.spec_from_file_location("bsd_v2_mod", str(V2_PATH))
assert _spec is not None and _spec.loader is not None
bsd_v2 = importlib.util.module_from_spec(_spec)
sys.modules["bsd_v2_mod"] = bsd_v2
_spec.loader.exec_module(bsd_v2)


def load_stratified_42_curves(inter_dir: Path) -> List[Dict[str, Any]]:
    """
    Select 42 distinct rank-0 isogeny classes from official Cremona `allbsd`:
      - 6 smallest-conductor |Sha|=1 curves
      - 6 conductor-matched |Sha|=1 curves (N >= 1500) to control for conductor
      - 6 smallest-conductor curves each for |Sha| in {4, 9, 16, 25, 49}
    """
    tiers = {1: [], "1_matched": [], 4: [], 9: [], 16: [], 25: [], 49: []}
    seen_isog = set()

    for fname in ["allbsd.00000-09999", "allbsd.10000-19999"]:
        for line in (inter_dir / fname).read_text().splitlines():
            parts = line.split()
            if len(parts) < 11:
                continue
            N = int(parts[0])
            iso = parts[1]
            num = int(parts[2])
            rank = int(parts[4])
            if rank != 0 or num != 1:
                continue
            sha = round(float(parts[10]))
            if sha not in (1, 4, 9, 16, 25, 49):
                continue
            key = (N, iso)
            if key in seen_isog:
                continue
            ainvs = tuple(int(v) for v in ast.literal_eval(parts[3]))
            rec = {
                "label": f"{N}{iso}{num}",
                "conductor": N,
                "ainvs": ainvs,
                "rank": 0,
                "torsion": int(parts[5]),
                "tamagawa": int(parts[6]),
                "real_period": float(parts[7]),
                "L1": float(parts[8]),
                "regulator": float(parts[9]),
                "sha": int(sha),
                "matched_sha1": False,
            }
            if sha == 1:
                if len(tiers[1]) < 6:
                    seen_isog.add(key)
                    tiers[1].append(rec)
                elif N >= 1500 and len(tiers["1_matched"]) < 6:
                    # Space out matched conductors across [1500, 12000]
                    if not tiers["1_matched"] or N >= tiers["1_matched"][-1]["conductor"] + 1200:
                        seen_isog.add(key)
                        rec["matched_sha1"] = True
                        tiers["1_matched"].append(rec)
            else:
                if len(tiers[sha]) < 6:
                    seen_isog.add(key)
                    tiers[sha].append(rec)

    out = []
    for k in (1, "1_matched", 4, 9, 16, 25, 49):
        out.extend(tiers[k])
    return out


def partial_corr(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> Tuple[float, float]:
    """Exact linear partial correlation r(x, y | z) and two-sided t-test p-value."""
    # Regress x and y on [1, z]
    Z = np.column_stack([np.ones(len(z)), z]) if z.ndim == 1 else np.column_stack([np.ones(len(z)), z])
    bx, _, _, _ = np.linalg.lstsq(Z, x, rcond=None)
    by, _, _, _ = np.linalg.lstsq(Z, y, rcond=None)
    rx = x - Z @ bx
    ry = y - Z @ by
    r = float(np.corrcoef(rx, ry)[0, 1])
    df = len(x) - Z.shape[1] - 1
    t_stat = r * math.sqrt(df / max(1e-15, 1.0 - r * r))
    p_val = float(2.0 * sp_stats.t.sf(abs(t_stat), df=df))
    return r, p_val


def run_ols(y: np.ndarray, X: np.ndarray, names: List[str]) -> Dict[str, Any]:
    """OLS regression y = X beta + eps with exact t-stats, p-values, and R^2."""
    n, k = X.shape
    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    yhat = X @ beta
    resid = y - yhat
    sse = float(np.sum(resid ** 2))
    sst = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - sse / sst
    s2 = sse / (n - k)
    cov = s2 * np.linalg.inv(X.T @ X)
    se = np.sqrt(np.diag(cov))
    t_stats = beta / se
    p_vals = [float(2.0 * sp_stats.t.sf(abs(t), df=n - k)) for t in t_stats]
    return {
        "r2": r2,
        "n": n,
        "coeffs": {
            nm: {"beta": float(b), "se": float(s), "t": float(t), "p": float(p)}
            for nm, b, s, t, p in zip(names, beta, se, t_stats, p_vals)
        },
    }


def main() -> None:
    t0 = time.perf_counter()
    inter_dir = Path("/working_dir/c_b2633b552e1919ae/artifacts/file_generation/ttl=63d/intermediate")
    out_dir = Path("/working_dir/c_b2633b552e1919ae/artifacts/file_generation/ttl=63d/output")
    out_dir.mkdir(parents=True, exist_ok=True)

    curves = load_stratified_42_curves(inter_dir)
    P_MAX = 15000
    N_DYER = 12000

    accel = bsd_v2.detect_accelerator(prefer_gpu=False)
    core = bsd_v2.BSDZeroIOCore(accel, max_prime=P_MAX, mc_draws=100, seed=20261220)
    primes = core.sieve_primes(P_MAX)
    T_full = math.log(float(P_MAX))
    arch_bohman = core._archimedean_integral("bohman", T_full)
    phi0_bohman = core._kernel_hat_zero("bohman")

    mask_n = primes <= N_DYER
    p_sub = primes[mask_n].astype(np.float64)
    log_p = np.log(p_sub)
    inv_p = 1.0 / p_sub
    mestre_basis = float(np.sum(log_p * inv_p))

    # Sieve SPF up to N_DYER for multiplicative GraphEDP & Chebyshev AP
    spf = np.arange(N_DYER + 1, dtype=np.int64)
    for i in range(2, math.isqrt(N_DYER) + 1):
        if spf[i] == i:
            spf[i * i : N_DYER + 1 : i] = i
    p_to_idx = {int(p): i for i, p in enumerate(primes)}

    # Pre-factorize n <= N_DYER for Chebyshev AP
    pp_of_n: List[List[Tuple[int, int]]] = [[] for _ in range(N_DYER + 1)]
    for n in range(2, N_DYER + 1):
        m = n
        while m > 1:
            p = int(spf[m])
            k = 0
            while m % p == 0:
                m //= p
                k += 1
            pp_of_n[n].append((p, k))

    rows: List[Dict[str, Any]] = []
    for rec in curves:
        spec = bsd_v2.EllipticCurveSpec(
            label=rec["label"],
            lmfdb_label=rec["label"],
            ainvs=rec["ainvs"],
            conductor=rec["conductor"],
            rank=0,
            sha_order=rec["sha"],
            sha_source="Cremona allbsd",
            tamagawa_product=rec["tamagawa"],
            torsion_order=rec["torsion"],
            expected_disc=None,
            panel="census",
        )
        ap_arr, _ = core.compute_ap_array(spec, primes)
        ap_f = ap_arr[mask_n].astype(np.float64)

        # 1. Bohman O(x^-4) rank-0 certificate
        log_pk, w_pk = core._build_prime_power_terms(spec, primes, ap_arr, float(P_MAX))
        S_boh = float(np.sum(w_pk * core._kernel_eval("bohman", log_pk / T_full)))
        r_bohman = (math.log(rec["conductor"] / (4.0 * math.pi * math.pi)) + arch_bohman - 2.0 * S_boh) / (T_full * phi0_bohman)

        # 2. Mestre & Nagao-Mestre residuals (r = 0 => Mestre pred = -0.5 * sum(log p / p))
        mestre_pred = -0.5 * mestre_basis
        M_E = float(np.sum(-ap_f * log_p * inv_p))
        mestre_resid = M_E - mestre_pred
        nagao_sum = float(np.sum((-ap_f / (p_sub + 1.0 - ap_f)) * log_p))
        nagao_resid = nagao_sum - mestre_pred
        # Exact partial Euler product log: log prod_{p<=N} (#E(F_p)/p) = sum log(1 - a_p/p + 1/p)
        # By BSD: prod (#E(F_p)/p) ~ 1 / L(E,1), so -log prod ~ +log L(E,1)!
        neg_log_euler = -float(np.sum(np.log((p_sub + 1.0 - ap_f) / p_sub)))

        # 3. Multiplicative GraphEDP D_E(12k) and signed prefix
        f_mult = np.ones(N_DYER + 1, dtype=np.int8)
        for n in range(2, N_DYER + 1):
            p = int(spf[n])
            sgn = 1 if (-int(ap_arr[p_to_idx[p]])) >= 0 else -1
            f_mult[n] = f_mult[n // p] * sgn
        pref = np.cumsum(f_mult[1:], dtype=np.int64)
        D_mult = int(np.max(np.abs(pref)))
        P_mult = int(pref[-1])
        p_plus = float(np.mean((-ap_arr[primes > 3]) >= 0))

        # 4. Non-multiplicative Chebyshev Dyer-AP
        u_cache: Dict[Tuple[int, int], float] = {}
        g_cheb = np.zeros(N_DYER + 1, dtype=np.float64)
        cond = rec["conductor"]
        for n in range(2, N_DYER + 1):
            sv = 0.0
            for p, k in pp_of_n[n]:
                key = (p, k)
                if key not in u_cache:
                    a = float(ap_arr[p_to_idx[p]])
                    if cond % p == 0:
                        Ak = a ** k
                    elif k == 1:
                        Ak = a
                    else:
                        c0, c1 = 2.0, a
                        for _ in range(2, k + 1):
                            c0, c1 = c1, a * c1 - p * c0
                        Ak = c1
                    u_cache[key] = -Ak / (2.0 * (p ** (0.5 * k)))
                sv += u_cache[key]
            g_cheb[n] = sv
        cheb_d1 = float(np.max(np.abs(np.cumsum(g_cheb[1:]))))
        cheb_d2 = float(np.max(np.abs(np.cumsum(g_cheb[2::2]))))
        cheb_d1_half = float(np.max(np.abs(np.cumsum(g_cheb[1 : N_DYER // 2 + 1]))))
        ap_break_d2 = cheb_d2 / cheb_d1_half if cheb_d1_half > 0 else 1.0

        bsd_base = (rec["real_period"] * rec["tamagawa"]) / (rec["torsion"] ** 2)
        rows.append({
            **rec,
            "r_bohman": r_bohman,
            "mestre_resid": mestre_resid,
            "nagao_resid": nagao_resid,
            "neg_log_euler": neg_log_euler,
            "D_mult": D_mult,
            "P_mult": P_mult,
            "p_plus": p_plus,
            "cheb_d1": cheb_d1,
            "ap_break_d2": ap_break_d2,
            "log_sha": math.log(rec["sha"]),
            "log_N": math.log(rec["conductor"]),
            "log_L1": math.log(rec["L1"]),
            "log_bsd_base": math.log(bsd_base),
        })

    # Statistical analysis across all 42 curves AND conductor-matched 36 curves (dropping small-N Sha=1)
    def analyze_subset(sub: List[Dict[str, Any]], tag: str) -> Dict[str, Any]:
        log_sha = np.array([r["log_sha"] for r in sub])
        log_N = np.array([r["log_N"] for r in sub])
        log_L1 = np.array([r["log_L1"] for r in sub])
        log_base = np.array([r["log_bsd_base"] for r in sub])

        metrics = {
            "nagao_resid": np.array([r["nagao_resid"] for r in sub]),
            "mestre_resid": np.array([r["mestre_resid"] for r in sub]),
            "neg_log_euler": np.array([r["neg_log_euler"] for r in sub]),
            "D_mult": np.array([r["D_mult"] for r in sub], dtype=np.float64),
            "P_mult": np.array([r["P_mult"] for r in sub], dtype=np.float64),
            "cheb_d1": np.array([r["cheb_d1"] for r in sub]),
        }

        res = {"tag": tag, "n": len(sub), "metrics": {}}
        for mname, y in metrics.items():
            pr_sha = sp_stats.pearsonr(log_sha, y)
            sr_sha = sp_stats.spearmanr(log_sha, y)
            pr_L1 = sp_stats.pearsonr(log_L1, y)
            sr_L1 = sp_stats.spearmanr(log_L1, y)
            part_sha_N = partial_corr(log_sha, y, log_N)
            part_sha_base = partial_corr(log_sha, y, np.column_stack([log_N, log_base]))
            ols = run_ols(
                y,
                np.column_stack([np.ones(len(sub)), log_sha, log_base, log_N]),
                ["intercept", "log_sha", "log_bsd_base", "log_N"],
            )
            res["metrics"][mname] = {
                "vs_log_sha": {"pearson_r": float(pr_sha.statistic), "p": float(pr_sha.pvalue), "spearman_rho": float(sr_sha.statistic), "sp_p": float(sr_sha.pvalue)},
                "vs_log_L1": {"pearson_r": float(pr_L1.statistic), "p": float(pr_L1.pvalue), "spearman_rho": float(sr_L1.statistic), "sp_p": float(sr_L1.pvalue)},
                "partial_sha_given_logN": {"r": part_sha_N[0], "p": part_sha_N[1]},
                "partial_sha_given_logN_and_base": {"r": part_sha_base[0], "p": part_sha_base[1]},
                "ols": ols,
            }
        return res

    stats_all42 = analyze_subset(rows, "all_42_curves")
    matched36 = [r for r in rows if not (r["sha"] == 1 and not r["matched_sha1"])]
    stats_m36 = analyze_subset(matched36, "conductor_matched_36_curves")

    # Tier means for table & plotting
    tier_summary = []
    for sha_val in (1, 4, 9, 16, 25, 49):
        sub_t = [r for r in matched36 if r["sha"] == sha_val]
        tier_summary.append({
            "sha": sha_val,
            "n": len(sub_t),
            "mean_N": float(np.mean([r["conductor"] for r in sub_t])),
            "mean_L1": float(np.mean([r["L1"] for r in sub_t])),
            "mean_nagao": float(np.mean([r["nagao_resid"] for r in sub_t])),
            "mean_mestre": float(np.mean([r["mestre_resid"] for r in sub_t])),
            "mean_D_mult": float(np.mean([r["D_mult"] for r in sub_t])),
            "mean_P_mult": float(np.mean([r["P_mult"] for r in sub_t])),
            "mean_cheb_d1": float(np.mean([r["cheb_d1"] for r in sub_t])),
        })

    # Generate 4-panel publication-grade figure
    plt.rcParams.update({
        "font.size": 10.0,
        "axes.titlesize": 11.0,
        "axes.labelsize": 10.0,
        "legend.fontsize": 8.6,
        "figure.dpi": 180,
    })
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.6), constrained_layout=True)

    log_sha_all = np.array([r["log_sha"] for r in rows])
    log_L1_all = np.array([r["log_L1"] for r in rows])
    nagao_all = np.array([r["nagao_resid"] for r in rows])
    dmult_all = np.array([r["D_mult"] for r in rows], dtype=np.float64)
    pmult_all = np.array([r["P_mult"] for r in rows], dtype=np.float64)
    nle_all = np.array([r["neg_log_euler"] for r in rows])
    sha_colors = {1: "#1f77b4", 4: "#2ca02c", 9: "#ff7f0e", 16: "#9467bd", 25: "#8c564b", 49: "#d62728"}
    cols_all = [sha_colors[r["sha"]] for r in rows]

    # Panel A: Nagao-Mestre Residual vs log|Sha|
    ax = axes[0, 0]
    ax.scatter(log_sha_all, nagao_all, c=cols_all, s=55, alpha=0.88, edgecolors="#222222", lw=0.6)
    lr = sp_stats.linregress(log_sha_all, nagao_all)
    xs_line = np.linspace(0, math.log(49), 50)
    ax.plot(xs_line, lr.intercept + lr.slope * xs_line, "--", color="#222222", lw=1.6,
            label=f"OLS: $r={lr.rvalue:+.3f}$, $p={lr.pvalue:.2e}$")
    p_ctrl = stats_all42["metrics"]["nagao_resid"]["partial_sha_given_logN_and_base"]
    ax.set_title(f"Nagao–Mestre Residual vs $\\log|\\mathrm{{Ш}}|$ ($n=42$)\nPartial $r(|\\mathrm{{Ш}}|\\,|\\,N,\\mathrm{{base}})={p_ctrl['r']:+.3f}$, $p={p_ctrl['p']:.2e}$")
    ax.set_xlabel("$\\log|\\mathrm{Ш}|$ ($|\\mathrm{Ш}| \\in \\{1,4,9,16,25,49\\}$)")
    ax.set_ylabel("Nagao–Mestre Residual $R_{\\mathrm{Nagao}}(12\\text{k})$")
    ax.set_xticks([math.log(s) for s in (1, 4, 9, 16, 25, 49)])
    ax.set_xticklabels(["1", "4", "9", "16", "25", "49"])
    ax.grid(True, alpha=0.28)
    ax.legend(loc="lower left", frameon=True)

    # Panel B: Nagao-Mestre & -log Euler Product vs Exact log L(E,1)
    ax = axes[0, 1]
    ax.scatter(log_L1_all, nle_all, c=cols_all, s=55, alpha=0.88, edgecolors="#222222", lw=0.6)
    lr2 = sp_stats.linregress(log_L1_all, nle_all)
    xl2 = np.linspace(float(np.min(log_L1_all)), float(np.max(log_L1_all)), 50)
    ax.plot(xl2, lr2.intercept + lr2.slope * xl2, "--", color="#222222", lw=1.6,
            label=f"$-\\log\\prod(N_p/p)$: $r={lr2.rvalue:+.4f}$, $p={lr2.pvalue:.2e}$")
    ax.set_title("Exact BSD Euler Mechanism: $-\\log\\prod_{p\\leq 12\\text{k}}(N_p/p)$ vs $\\log L(E,1)$")
    ax.set_xlabel("Exact $\\log L(E, 1)$ (Cremona `allbsd`)")
    ax.set_ylabel("$-\\log\\prod_{p\\leq 12\\text{k}} (N_p/p)$")
    ax.grid(True, alpha=0.28)
    ax.legend(loc="upper left", frameon=True)

    # Panel C: GraphEDP Signed Prefix P_E(12k) vs log L(E,1)
    ax = axes[1, 0]
    ax.scatter(log_L1_all, pmult_all, c=cols_all, s=55, alpha=0.88, edgecolors="#222222", lw=0.6)
    lr3 = sp_stats.linregress(log_L1_all, pmult_all)
    ax.plot(xl2, lr3.intercept + lr3.slope * xl2, "--", color="#222222", lw=1.6,
            label=f"OLS: $r={lr3.rvalue:+.3f}$, $p={lr3.pvalue:.2e}$")
    ax.axhline(0, color="#666666", lw=0.9, alpha=0.6)
    ax.set_title("GraphEDP Multiplicative Prefix $P_E(12\\text{k}) = \\sum f_E(n)$ vs $\\log L(E,1)$")
    ax.set_xlabel("Exact $\\log L(E, 1)$")
    ax.set_ylabel("Signed Multiplicative Prefix $P_E(12{,}000)$")
    ax.grid(True, alpha=0.28)
    ax.legend(loc="upper right", frameon=True)

    # Panel D: Tier Means across |Sha| in {1, 4, 9, 16, 25, 49} (Conductor-Matched n=36)
    ax = axes[1, 1]
    sha_lbls = [str(t["sha"]) for t in tier_summary]
    x_pos = np.arange(len(sha_lbls))
    w = 0.36
    # Plot standardized z-scores of Nagao residual and GraphEDP P_mult by tier
    nag_t = np.array([t["mean_nagao"] for t in tier_summary])
    pm_t = np.array([t["mean_P_mult"] for t in tier_summary])
    nag_z = (nag_t - np.mean(nag_t)) / np.std(nag_t)
    pm_z = (pm_t - np.mean(pm_t)) / np.std(pm_t)
    ax.bar(x_pos - w / 2, nag_z, w, color="#1f77b4", label="Mean Nagao–Mestre Residual (z-score)")
    ax.bar(x_pos + w / 2, pm_z, w, color="#d62728", label="Mean GraphEDP Prefix $P_E(12\\text{k})$ (z-score)")
    ax.axhline(0, color="#333333", lw=0.9)
    ax.set_xticks(x_pos)
    ax.set_xticklabels([f"|Ш|={s}" for s in sha_lbls])
    ax.set_title("Conductor-Matched $n=36$ Tier Profile ($r=0$ across $|\\mathrm{Ш}|=1..49$)")
    ax.set_ylabel("Standardized Tier Mean (z-score)")
    ax.grid(True, axis="y", alpha=0.28)
    ax.legend(loc="upper right", frameon=True)

    fig_path = out_dir / "bsd_v4_sha_census_42curves.png"
    fig.savefig(fig_path, dpi=200)
    plt.close(fig)

    elapsed = time.perf_counter() - t0
    out_obj = {
        "elapsed_seconds": round(elapsed, 2),
        "n_curves": len(rows),
        "max_bohman_rank0_err": float(max(abs(r["r_bohman"]) for r in rows)),
        "stats_all42": stats_all42,
        "stats_matched36": stats_m36,
        "tier_summary_matched36": tier_summary,
        "curves": rows,
        "figure": str(fig_path),
    }
    (out_dir / "staragi_bsd_v4_sha_census_results.json").write_text(json.dumps(out_obj, indent=2), encoding="utf-8")

    print(f"Completed 42-curve Cremona/LMFDB r=0 |Sha| census in {elapsed:.2f}s | max |r_Bohman - 0| = {out_obj['max_bohman_rank0_err']:.5f}")
    print("\n=== ALL 42 CURVES: RAW vs PARTIAL CORRELATIONS (Controlling for log N & BSD Base) ===")
    for mname in ("neg_log_euler", "nagao_resid", "mestre_resid", "P_mult", "D_mult", "cheb_d1"):
        m = stats_all42["metrics"][mname]
        print(
            f"  {mname:<14} | vs log|Sha|: r={m['vs_log_sha']['pearson_r']:+.4f} (p={m['vs_log_sha']['p']:.2e}), "
            f"rho={m['vs_log_sha']['spearman_rho']:+.4f} | "
            f"vs log L(1): r={m['vs_log_L1']['pearson_r']:+.4f} (p={m['vs_log_L1']['p']:.2e}) | "
            f"partial(Sha|N,base): r={m['partial_sha_given_logN_and_base']['r']:+.4f} (p={m['partial_sha_given_logN_and_base']['p']:.2e})"
        )
    print("\n=== CONDUCTOR-MATCHED 36 CURVES (6 per tier |Sha| in {1,4,9,16,25,49}) ===")
    for mname in ("neg_log_euler", "nagao_resid", "mestre_resid", "P_mult", "D_mult", "cheb_d1"):
        m = stats_m36["metrics"][mname]
        print(
            f"  {mname:<14} | vs log|Sha|: r={m['vs_log_sha']['pearson_r']:+.4f} (p={m['vs_log_sha']['p']:.2e}) | "
            f"vs log L(1): r={m['vs_log_L1']['pearson_r']:+.4f} (p={m['vs_log_L1']['p']:.2e}) | "
            f"partial(Sha|N,base): r={m['partial_sha_given_logN_and_base']['r']:+.4f} (p={m['partial_sha_given_logN_and_base']['p']:.2e})"
        )
    print("\n=== TIER MEANS (Conductor-Matched n=36) ===")
    for t in tier_summary:
        print(
            f"  |Sha|={t['sha']:2d} (mean N={t['mean_N']:6.0f}, mean L(1)={t['mean_L1']:.2f}): "
            f"Nagao={t['mean_nagao']:+.3f}, Mestre={t['mean_mestre']:+.3f}, "
            f"P_mult={t['mean_P_mult']:+6.1f}, D_mult={t['mean_D_mult']:5.1f}, cheb_d1={t['mean_cheb_d1']:6.1f}"
        )


if __name__ == "__main__":
    main()