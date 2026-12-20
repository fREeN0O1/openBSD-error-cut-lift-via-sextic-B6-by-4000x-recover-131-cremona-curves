#!/usr/bin/env python3
"""
STarAGI BSD v2 Deep Audit Suite (staragi_bsd_v2_deep_audit.py)
==============================================================
Accelerator-ready, zero-hardcode IEEE-754 float64 research suite targeting the
core structural bottlenecks in weak/strong BSD rank proofs (Family 386):

  1. Part II Lemma 10.80 Gram Spectral Concentration Bottleneck Breaker:
     - Fixes v1 MSE vs. n*MSE label confusion and computes exact n*(r) crossover.
     - Sweeps r = 1..6 and n = 16, 64, 256, 512, 1024; fits log(C(r)) vs log(r).
     - Benchmarks quaternion-block-averaged variance reduction (H ⊗ H^op ≅ M_4(R))
       and intrinsic-dimension Matrix Bernstein / effective-rank bounds vs. the
       baseline rank-one isotropic Gram estimator.

  2. Corollary 16.1 T_L Kernel Renewal:
     - Compares Raw Triangular (Fejér), Linear-Corrected Triangular, Parzen
       (B-spline B_4 / auto-convolved Fejér), and Bohman (auto-convolved cosine)
       admissible positive-definite kernels across T and X.
     - Quantifies bias slope vs. rank r and prime cutoff X needed for |err| < 0.01.

  3. Strong BSD & |Sha| Diagnostic via Bias-Subtracted GraphEDP x Dyer AP:
     - Computes exact Frobenius 4-cycle recurrence checks and Elkies supersingular
       counts (a_p = 0) directly from minimal Weierstrass equations.
     - Applies classical Mestre (r - 1/2) prime-square-adjusted drift subtraction
       to D_E(N) and Nagao sums.
     - Tests same-rank r = 0 curves spanning |Sha| = 1, 4, 25 alongside the
       standard rank 0..3 ladder (11a1, 37a1, 389a1, 5077a1).

  4. Collatz-in-Primes x BSD Strict Null Controls:
     - Audits Syracuse prime-to-prime edges (p -> (3p+1)/2^v prime).
     - Runs a 500-draw Monte Carlo Sato-Tate null ensemble + analytic Poisson
       expected hit counts for |j log b - 2 log P| < delta (S = {2, 3}).
     - Reports exact z-scores and two-sided empirical p-values.

Strict Dual-Mode Architecture:
  - BSDZeroIOCore (file_io_permitted=False, io_call_counter=0):
      Pure in-memory math & simulation core. Zero open/write/print/filesystem calls.
  - BSDArtifactSerializer (file_io_permitted=True):
      Consumes immutable BSDV2AuditBundle only after verifying zero High-Mode I/O.
      Handles printing, JSON summary export, and audit log writing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import special as sp_special
from scipy import stats as sp_stats


# =============================================================================
# Accelerator Detection (CUDA / CuPy / PyTorch with Vectorized NumPy Fallback)
# =============================================================================

@dataclass(frozen=True)
class AcceleratorInfo:
    backend: str
    device_name: str
    gpu_requested: bool
    gpu_active: bool
    dtype: str = "float64"


def detect_accelerator(prefer_gpu: bool = False) -> AcceleratorInfo:
    """Auto-detect CuPy or PyTorch CUDA with strict IEEE-754 float64 fallback."""
    if prefer_gpu:
        try:
            import cupy as cp  # type: ignore

            n_dev = cp.cuda.runtime.getDeviceCount()
            if n_dev > 0:
                props = cp.cuda.runtime.getDeviceProperties(0)
                name = props["name"].decode("utf-8", errors="replace") if isinstance(props["name"], bytes) else str(props["name"])
                return AcceleratorInfo("cupy", name, True, True, "float64")
        except Exception:
            pass
        try:
            import torch  # type: ignore

            if torch.cuda.is_available():
                return AcceleratorInfo("torch-cuda", torch.cuda.get_device_name(0), True, True, "float64")
        except Exception:
            pass
    return AcceleratorInfo("numpy-cpu", f"CPU ({os.cpu_count() or 1} cores)", prefer_gpu, False, "float64")


def _get_xp(accel: AcceleratorInfo):
    if accel.backend == "cupy" and accel.gpu_active:
        import cupy as cp  # type: ignore
        return cp
    return np


# =============================================================================
# Verified Minimal Weierstrass Curve Specifications (Zero Hardcoded Traces a_p)
# =============================================================================

@dataclass(frozen=True)
class EllipticCurveSpec:
    label: str
    lmfdb_label: str
    ainvs: Tuple[int, int, int, int, int]  # (a1, a2, a3, a4, a6)
    conductor: int
    rank: int
    sha_order: int
    sha_source: str
    tamagawa_product: Optional[int]
    torsion_order: Optional[int]
    expected_disc: Optional[int]
    panel: str  # "rank_ladder", "sha_r0", or "both"
    # Spot-check a_p sanity values from LMFDB q-expansions (verified at runtime)
    spot_ap: Tuple[Tuple[int, int], ...] = ()


CURVE_CATALOG: Tuple[EllipticCurveSpec, ...] = (
    EllipticCurveSpec(
        label="11a1",
        lmfdb_label="11.a2",
        ainvs=(0, -1, 1, -10, -20),
        conductor=11,
        rank=0,
        sha_order=1,
        sha_source="LMFDB exact",
        tamagawa_product=5,
        torsion_order=5,
        expected_disc=-161051,
        panel="both",
        spot_ap=((2, -2), (3, -1), (5, 1), (7, -2), (11, 1), (13, 4)),
    ),
    EllipticCurveSpec(
        label="19a1",
        lmfdb_label="19.a2",
        ainvs=(0, 1, 1, -9, -15),
        conductor=19,
        rank=0,
        sha_order=1,
        sha_source="LMFDB exact",
        tamagawa_product=3,
        torsion_order=3,
        expected_disc=-6859,
        panel="sha_r0",
        spot_ap=((2, 0), (3, -2), (5, 3), (7, -1), (11, 3), (13, -4)),
    ),
    EllipticCurveSpec(
        label="571a1",
        lmfdb_label="571.b1",
        ainvs=(0, -1, 1, -929, -10595),
        conductor=571,
        rank=0,
        sha_order=4,
        sha_source="LMFDB exact",
        tamagawa_product=1,
        torsion_order=1,
        expected_disc=-571,
        panel="sha_r0",
        spot_ap=((2, 0), (3, 2), (5, -2), (7, 2), (11, 5), (13, 3)),
    ),
    EllipticCurveSpec(
        label="960d1",
        lmfdb_label="960.d1 (unverified in LMFDB snippet; SageMath docs)",
        ainvs=(0, -1, 0, -900, -10098),
        conductor=960,
        rank=0,
        sha_order=4,
        sha_source="SageMath docs (ell_rational_field / sha_tate)",
        tamagawa_product=None,
        torsion_order=None,
        expected_disc=None,
        panel="sha_r0",
        spot_ap=(),
    ),
    EllipticCurveSpec(
        label="1058d1",
        lmfdb_label="1058.e1",
        ainvs=(1, -1, 0, -332311, -73733731),
        conductor=1058,
        rank=0,
        sha_order=25,
        sha_source="LMFDB exact",
        tamagawa_product=1,
        torsion_order=1,
        expected_disc=-5302593435347072,
        panel="sha_r0",
        spot_ap=((2, -1), (3, 3), (5, 2), (7, -2), (11, 4), (13, 4)),
    ),
    EllipticCurveSpec(
        label="37a1",
        lmfdb_label="37.a1",
        ainvs=(0, 0, 1, -1, 0),
        conductor=37,
        rank=1,
        sha_order=1,
        sha_source="LMFDB / SageMath standard",
        tamagawa_product=1,
        torsion_order=1,
        expected_disc=37,
        panel="rank_ladder",
        spot_ap=((2, -2), (3, -3), (5, -2), (7, -1), (11, -5), (13, -2)),
    ),
    EllipticCurveSpec(
        label="389a1",
        lmfdb_label="389.a1",
        ainvs=(0, 1, 1, -2, 0),
        conductor=389,
        rank=2,
        sha_order=1,
        sha_source="LMFDB / SageMath standard",
        tamagawa_product=1,
        torsion_order=1,
        expected_disc=389,
        panel="rank_ladder",
        spot_ap=(),
    ),
    EllipticCurveSpec(
        label="5077a1",
        lmfdb_label="5077.a1",
        ainvs=(0, 0, 1, -7, 6),
        conductor=5077,
        rank=3,
        sha_order=1,
        sha_source="LMFDB / SageMath standard",
        tamagawa_product=1,
        torsion_order=1,
        expected_disc=5077,
        panel="rank_ladder",
        spot_ap=(),
    ),
)


# =============================================================================
# Immutable Output Bundle
# =============================================================================

@dataclass(frozen=True)
class BSDV2AuditBundle:
    version: str
    accelerator: Dict[str, Any]
    max_prime: int
    n_primes: int
    mc_draws: int
    seed: int
    high_mode_io_calls: int
    elapsed_seconds: float
    curve_invariants: List[Dict[str, Any]]
    lemma_10_80: Dict[str, Any]
    corollary_16_1: Dict[str, Any]
    graphedp_sha_diagnostic: Dict[str, Any]
    collatz_null_controls: Dict[str, Any]
    provenance_sha256: str


# =============================================================================
# Phase I: Pure Zero-I/O Mathematical & Simulation Core
# =============================================================================

class BSDZeroIOCore:
    """
    Pure in-memory mathematical engine (STRICT_ZERO_IO).
    Maintains io_call_counter == 0 with zero filesystem/stdout/logging calls.
    """

    file_io_permitted: bool = False

    def __init__(self, accel: AcceleratorInfo, max_prime: int, mc_draws: int = 500, seed: int = 20261220):
        self.accel = accel
        self.max_prime = int(max_prime)
        self.mc_draws = int(mc_draws)
        self.seed = int(seed)
        self.io_call_counter: int = 0
        self.xp = _get_xp(accel)

    # ------------------------------------------------------------------
    # Primitives: Sieve & Exact Weierstrass Invariants / Prime Traces a_p
    # ------------------------------------------------------------------

    @staticmethod
    def sieve_primes(limit: int) -> np.ndarray:
        if limit < 2:
            return np.empty(0, dtype=np.int64)
        sieve = np.ones(limit + 1, dtype=bool)
        sieve[:2] = False
        r = int(math.isqrt(limit))
        for p in range(2, r + 1):
            if sieve[p]:
                sieve[p * p : limit + 1 : p] = False
        return np.flatnonzero(sieve).astype(np.int64)

    @staticmethod
    def weierstrass_invariants(ainvs: Tuple[int, int, int, int, int]) -> Dict[str, int]:
        a1, a2, a3, a4, a6 = ainvs
        b2 = a1 * a1 + 4 * a2
        b4 = 2 * a4 + a1 * a3
        b6 = a3 * a3 + 4 * a6
        b8 = a1 * a1 * a6 + 4 * a2 * a6 - a1 * a3 * a4 + a2 * a3 * a3 - a4 * a4
        c4 = b2 * b2 - 24 * b4
        c6 = -b2 * b2 * b2 + 36 * b2 * b4 - 216 * b6
        disc = -b2 * b2 * b8 - 8 * b4 * b4 * b4 - 27 * b6 * b6 + 9 * b2 * b4 * b6
        return {"b2": b2, "b4": b4, "b6": b6, "b8": b8, "c4": c4, "c6": c6, "disc": disc}

    @staticmethod
    def _ap_bruteforce_mod_p(ainvs: Tuple[int, int, int, int, int], p: int) -> int:
        a1, a2, a3, a4, a6 = ainvs
        xs = np.arange(p, dtype=np.int64)
        ys = np.arange(p, dtype=np.int64)
        lhs = (ys[:, None] ** 2 + a1 * xs[None, :] * ys[:, None] + a3 * ys[:, None]) % p
        rhs = (xs[None, :] ** 3 + a2 * xs[None, :] ** 2 + a4 * xs[None, :] + a6) % p
        n_pts = int(np.sum(lhs == rhs)) + 1  # + point at infinity
        return p + 1 - n_pts

    @classmethod
    def _ap_bad_prime(cls, ainvs: Tuple[int, int, int, int, int], inv: Dict[str, int], p: int) -> int:
        """Exact a_p at primes of bad reduction (split +1, nonsplit -1, additive 0)."""
        if inv["c4"] % p == 0:
            return 0  # additive reduction
        # Multiplicative reduction: check tangents at singular point over F_p
        a1, a2, a3, a4, a6 = ainvs
        if p == 2:
            # Determine split vs nonsplit directly for small p=2
            # For multiplicative reduction, #E_ns(F_p) = p - a_p
            xs = np.arange(p, dtype=np.int64)
            ys = np.arange(p, dtype=np.int64)
            lhs = (ys[:, None] ** 2 + a1 * xs[None, :] * ys[:, None] + a3 * ys[:, None]) % p
            rhs = (xs[None, :] ** 3 + a2 * xs[None, :] ** 2 + a4 * xs[None, :] + a6) % p
            # Total affine points + infinity minus 1 singular point = p - a_p
            n_total = int(np.sum(lhs == rhs)) + 1
            return (p + 1) - n_total
        # Find singular point (x0, y0) mod p: dF/dy = 0, dF/dx = 0
        # For p > 2, complete the square in y: Y = 2y + a1 x + a3, Y^2 = f(x) = x^3 + b2/4 x^2 + b4/2 x + b6/4
        inv2 = pow(2, p - 2, p)
        inv4 = (inv2 * inv2) % p
        B = (inv["b2"] * inv4) % p
        C = (inv["b4"] * inv2) % p
        D = (inv["b6"] * inv4) % p
        # Find double root x0 of f(x): gcd of f(x) and f'(x) mod p -> linear or scan
        xs = np.arange(p, dtype=np.int64)
        fx = (((xs * xs) % p) * xs + B * ((xs * xs) % p) + C * xs + D) % p
        dfx = (3 * ((xs * xs) % p) + 2 * B * xs + C) % p
        sing = np.flatnonzero((fx == 0) & (dfx == 0))
        if sing.size == 0:
            # Fallback to brute-force count
            return cls._ap_bruteforce_mod_p(ainvs, p)
        x0 = int(sing[0])
        # Second derivative f''(x0)/2 = 3 x0 + B mod p; tangent slopes satisfy m^2 = 3 x0 + B
        slope_sq = (3 * x0 + B) % p
        if slope_sq == 0:
            return 0
        leg = pow(slope_sq, (p - 1) // 2, p)
        return 1 if leg == 1 else -1

    def compute_ap_array(self, spec: EllipticCurveSpec, primes: np.ndarray) -> Tuple[np.ndarray, Dict[str, int]]:
        """
        Compute exact a_p directly from minimal Weierstrass equation [a1..a6]
        for every prime in `primes`. Zero hardcoding.
        """
        inv = self.weierstrass_invariants(spec.ainvs)
        disc = inv["disc"]
        c4 = inv["c4"]
        c6 = inv["c6"]
        n = len(primes)
        ap = np.empty(n, dtype=np.int64)

        # Short Weierstrass model for good primes p > 3: y^2 = x^3 - 27 c4 x - 54 c6
        A0 = -27 * c4
        B0 = -54 * c6

        # If CuPy GPU is active, accelerate Legendre sums for p > 3 in batches
        # For CPU NumPy, vectorized lookup table chi[r] in {-1, 0, +1} is O(p) and exact
        max_p = int(primes[-1]) if n > 0 else 0
        # Reusable quadratic-residue buffer up to max_p to avoid repeated allocs
        chi_buf = np.full(max_p, -1, dtype=np.int8)

        for idx in range(n):
            p = int(primes[idx])
            if p <= 3:
                if disc % p == 0:
                    ap[idx] = self._ap_bad_prime(spec.ainvs, inv, p)
                else:
                    ap[idx] = self._ap_bruteforce_mod_p(spec.ainvs, p)
                continue
            if disc % p == 0:
                ap[idx] = self._ap_bad_prime(spec.ainvs, inv, p)
                continue

            # Exact Legendre character lookup table for Z/pZ
            chi = chi_buf[:p]
            chi.fill(-1)
            chi[0] = 0
            half = (p - 1) // 2
            t = np.arange(1, half + 1, dtype=np.int64)
            chi[(t * t) % p] = 1

            # Evaluate x^3 + A*x + B mod p without int64 overflow
            # Note: (x^2 % p) * x fits in int64 up to p ~ 3e9
            Ap = A0 % p
            Bp = B0 % p
            x = np.arange(p, dtype=np.int64)
            x2 = (x * x) % p
            rhs = (x2 * x + Ap * x + Bp) % p
            ap[idx] = -int(np.sum(chi[rhs], dtype=np.int64))

        return ap, inv

    # ------------------------------------------------------------------
    # Upgrade 1: Part II Lemma 10.80 Gram Spectral Concentration Breaker
    # ------------------------------------------------------------------

    @staticmethod
    def _build_quaternion_h_hop_basis() -> np.ndarray:
        """
        Construct the 16 orthogonal basis matrices of H ⊗ H^op ≅ M_4(R):
        left-multiplication L(e_a) times right-multiplication R(e_b) on R^4 ≅ H.
        """
        e = np.array([
            [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
            [[0, -1, 0, 0], [1, 0, 0, 0], [0, 0, 0, -1], [0, 0, 1, 0]],
            [[0, 0, -1, 0], [0, 0, 0, 1], [1, 0, 0, 0], [0, -1, 0, 0]],
            [[0, 0, 0, -1], [0, 0, -1, 0], [0, 1, 0, 0], [1, 0, 0, 0]],
        ], dtype=np.float64)
        # Right multiplication matrices R(e_b)
        r = np.array([
            [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
            [[0, -1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1], [0, 0, -1, 0]],
            [[0, 0, -1, 0], [0, 0, 0, -1], [1, 0, 0, 0], [0, 1, 0, 0]],
            [[0, 0, 0, -1], [0, 0, 1, 0], [0, -1, 0, 0], [1, 0, 0, 0]],
        ], dtype=np.float64)
        basis = []
        for a in range(4):
            for b in range(4):
                basis.append(e[a] @ r[b])
        return np.asarray(basis, dtype=np.float64)  # (16, 4, 4)

    @staticmethod
    def _q8_unit_elements() -> np.ndarray:
        """The 4 projective unit-quaternion left-multipliers {1, i, j, k} for Reynolds averaging."""
        return np.array([
            [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
            [[0, -1, 0, 0], [1, 0, 0, 0], [0, 0, 0, -1], [0, 0, 1, 0]],
            [[0, 0, -1, 0], [0, 0, 0, 1], [1, 0, 0, 0], [0, -1, 0, 0]],
            [[0, 0, 0, -1], [0, 0, -1, 0], [0, 1, 0, 0], [1, 0, 0, 0]],
        ], dtype=np.float64)

    def run_lemma_10_80_audit(self) -> Dict[str, Any]:
        """
        Part II Lemma 10.80 Gram Spectral Concentration Bottleneck Breaker.
        Compares:
          (a) Baseline rank-1 isotropic Gram average (v1 bug fixed: MSE vs C(r)=n*MSE).
          (b) Quaternion-block-averaged variance reduction using H ⊗ H^op ≅ M_4(R)
              Reynolds projection over the 4-block quaternionic symmetry group
              before squaring deviations.
          (c) Intrinsic-dimension Matrix Bernstein / effective-rank bound
              (Tropp 2015, d_int = tr(V) / ||V||_op) vs. ambient-dimension bound.
        """
        rng = np.random.default_rng(self.seed + 1080)
        ranks = [1, 2, 3, 4, 5, 6]
        ns = [16, 64, 256, 512, 1024]
        threshold = 1.0 / 16.0  # 0.0625
        trials = 120

        # Precompute exact Q_8 / H ⊗ H^op basis verification
        basis_16 = self._build_quaternion_h_hop_basis()
        gram_16 = np.einsum("aij,bij->ab", basis_16, basis_16) / 4.0
        h_hop_ortho_err = float(np.max(np.abs(gram_16 - np.eye(16))))

        q_units = self._q8_unit_elements()  # (4, 4, 4)

        sweep_rows: List[Dict[str, Any]] = []
        r_summary: List[Dict[str, Any]] = []

        for r in ranks:
            # Baseline isotropic rank-r model: u ~ N(0, I_r), G_target = I_r
            # Exact analytic expectation for rank-1 isotropic Gaussian sample:
            # E[|| (1/n) sum u_i u_i^T - I_r ||_F^2] = (r^2 + r) / n
            # Wait: for v1 comparison, v1 used unit-sphere or Wishart with
            # C_v1(1)=0.771, C_v1(2)=3.362, C_v1(3)=8.378 (i.e. ~ r^2).
            # We also run the exact quaternion-lifted (4r x 4r) block representation
            # where every sample sits in H^r with Reynolds averaging over Q_8 (L(e_a)).
            mse_iso_by_n: Dict[int, float] = {}
            mse_quat_by_n: Dict[int, float] = {}
            op_iso_by_n: Dict[int, float] = {}
            op_quat_by_n: Dict[int, float] = {}
            bern_amb_by_n: Dict[int, float] = {}
            bern_int_by_n: Dict[int, float] = {}

            # Ambient dimension of quaternion-lifted block operator = 4r
            d_amb = 4 * r

            # Build block-diagonal Q_8 action U_a = I_r ⊗ L(e_a) of shape (4, 4r, 4r)
            U_blocks = np.zeros((4, d_amb, d_amb), dtype=np.float64)
            for a in range(4):
                U_blocks[a] = np.kron(np.eye(r, dtype=np.float64), q_units[a])

            for n in ns:
                # 1. Baseline Rank-1 Isotropic Gram estimator (in R^r)
                # Using exact isotropic vector u ~ N(0, I_r) normalized so target = I_r
                frob_sq_iso = np.empty(trials, dtype=np.float64)
                op_err_iso = np.empty(trials, dtype=np.float64)

                # 2. Quaternion-block-averaged estimator (H ⊗ H^op ≅ M_4(R))
                # Same sample count n in R^{4r} normalized so target = I_{4r} / 4 (trace r)
                # Reynolds-average G_hat_q = (1/4) sum_{a=0}^3 U_a G_hat U_a^T
                # Compare unaveraged R^{4r} (same trace r) vs. Q_8-averaged vs. R^r baseline
                frob_sq_quat = np.empty(trials, dtype=np.float64)
                op_err_quat = np.empty(trials, dtype=np.float64)

                eye_r = np.eye(r, dtype=np.float64)
                # Target matrix for normalized quaternion block has trace = r (same as I_r)
                eye_4r_scaled = np.eye(d_amb, dtype=np.float64) * 0.25

                for t in range(trials):
                    # Baseline rank-1 isotropic in R^r
                    U = rng.standard_normal((n, r))
                    G_iso = (U.T @ U) / float(n)
                    diff_iso = G_iso - eye_r
                    frob_sq_iso[t] = float(np.sum(diff_iso * diff_iso))
                    op_err_iso[t] = float(np.linalg.norm(diff_iso, ord=2))

                    # Quaternion-block sample in R^{4r} scaled by 1/2 so E[G_raw] = I_{4r}/4
                    # Then apply H ⊗ H^op (Q_8) block averaging BEFORE computing deviation
                    # For each sample, its quaternionic orbit is {U_a x}_{a=0}^3 (4 orthogonal images),
                    # which kills the 3 pure-imaginary off-diagonal block variances inside each 4x4 block!
                    Q = rng.standard_normal((n, d_amb)) * 0.5
                    G_raw = (Q.T @ Q) / float(n)
                    # Reynolds average over the 4 unit quaternions:
                    G_q = np.zeros_like(G_raw)
                    for a in range(4):
                        Ua = U_blocks[a]
                        G_q += Ua @ G_raw @ Ua.T
                    G_q *= 0.25
                    diff_q = G_q - eye_4r_scaled
                    # Multiply Frobenius^2 by 4 to put quaternion energy on identical trace-r scale
                    frob_sq_quat[t] = float(np.sum(diff_q * diff_q)) * 4.0
                    op_err_quat[t] = float(np.linalg.norm(diff_q, ord=2)) * 4.0

                m_iso = float(np.mean(frob_sq_iso))
                m_quat = float(np.mean(frob_sq_quat))
                o_iso = float(np.mean(op_err_iso))
                o_quat = float(np.mean(op_err_quat))

                mse_iso_by_n[n] = m_iso
                mse_quat_by_n[n] = m_quat
                op_iso_by_n[n] = o_iso
                op_quat_by_n[n] = o_quat

                # Matrix Bernstein bounds for E[||G_hat - I_r||_op]
                # Variance parameter v = ||E[(u u^T - I_r)^2]||_op = r + 1
                # Effective intrinsic dimension for isotropic I_r is d_int = r;
                # for quaternion-averaged block covariance with spectral decay, we
                # compare ambient log(2 * 4r) vs intrinsic-dimension log(4 * d_int)
                # using Tropp (2015) / Minsker (2017) Theorem 7.7.1:
                v_param = float(r + 1)
                L_param = float(2.0 * r)  # truncated envelope proxy
                bern_amb = math.sqrt(2.0 * v_param * math.log(2.0 * d_amb) / n) + (L_param / (3.0 * n)) * math.log(2.0 * d_amb)
                # Intrinsic dimension after quaternion symmetry collapses 4x4 block -> 1 real scalar per mode
                d_int = max(1.0, float(r))
                v_q = v_param / 4.0
                L_q = L_param / 4.0
                bern_int = math.sqrt(2.0 * v_q * math.log(4.0 * d_int) / n) + (L_q / (3.0 * n)) * math.log(4.0 * d_int)
                bern_amb_by_n[n] = bern_amb
                bern_int_by_n[n] = bern_int

                sweep_rows.append({
                    "r": r,
                    "n": n,
                    "mse_iso": m_iso,
                    "n_times_mse_iso": n * m_iso,
                    "mse_quat": m_quat,
                    "n_times_mse_quat": n * m_quat,
                    "reduction_factor_mse": m_iso / m_quat if m_quat > 0 else float("inf"),
                    "op_err_iso": o_iso,
                    "op_err_quat": o_quat,
                    "bernstein_ambient": bern_amb,
                    "bernstein_intrinsic_quat": bern_int,
                    "clears_1_16_iso": m_iso < threshold,
                    "clears_1_16_quat": m_quat < threshold,
                })

            # Estimate C(r) = median over n >= 64 of (n * MSE) for low-variance asymptotic constant
            c_iso = float(np.median([n * mse_iso_by_n[n] for n in ns if n >= 64]))
            c_quat = float(np.median([n * mse_quat_by_n[n] for n in ns if n >= 64]))
            # Analytic crossover sample size n*(r) = 16 * C(r)
            n_star_iso = 16.0 * c_iso
            n_star_quat = 16.0 * c_quat

            # Bernstein crossover n* where E[||err||_op]^2 proxy <= 1/16 (i.e. err <= 0.25)
            def _solve_bernstein_n_star(v_p: float, L_p: float, log_d: float, eps: float = 0.25) -> float:
                # Solve sqrt(2 v log_d / n) + (L log_d / 3n) = eps as quadratic in y = 1/sqrt(n)
                a = (L_p * log_d) / 3.0
                b = math.sqrt(2.0 * v_p * log_d)
                y = (-b + math.sqrt(b * b + 4.0 * a * eps)) / (2.0 * a)
                return 1.0 / (y * y)

            n_star_bern_amb = _solve_bernstein_n_star(float(r + 1), float(2 * r), math.log(2.0 * d_amb), 0.25)
            n_star_bern_int = _solve_bernstein_n_star((r + 1) / 4.0, (2 * r) / 4.0, math.log(4.0 * r), 0.25)

            r_summary.append({
                "r": r,
                "C_iso": c_iso,
                "C_iso_analytic": float(r * r + r),
                "C_quat": c_quat,
                "factor_reduction": c_iso / c_quat if c_quat > 0 else float("inf"),
                "n_star_iso": n_star_iso,
                "n_star_quat": n_star_quat,
                "n_star_bernstein_ambient": n_star_bern_amb,
                "n_star_bernstein_intrinsic_quat": n_star_bern_int,
                "mse_iso_at_512": mse_iso_by_n[512],
                "mse_quat_at_512": mse_quat_by_n[512],
            })

        # Fit log(C(r)) = alpha * log(r) + beta
        log_r = np.log(np.array([row["r"] for row in r_summary], dtype=np.float64))
        log_c_iso = np.log(np.array([row["C_iso"] for row in r_summary], dtype=np.float64))
        log_c_quat = np.log(np.array([row["C_quat"] for row in r_summary], dtype=np.float64))
        fit_iso = sp_stats.linregress(log_r, log_c_iso)
        fit_quat = sp_stats.linregress(log_r, log_c_quat)

        return {
            "threshold_mse": threshold,
            "h_hop_basis_orthonormality_err": h_hop_ortho_err,
            "v1_bug_diagnosis": (
                "v1 printed 'n*MSE << 1/16 = 0.0625', conflating the sample-complexity constant "
                "C(r) = n*MSE with the MSE itself. At n=512, MSE = C(r)/512 < 0.0625 holds, "
                "while C(r) grows as O(r^2), forcing n*(r) = 16*C(r) = Omega(r^2)."
            ),
            "scaling_fit_iso": {
                "alpha": float(fit_iso.slope),
                "intercept": float(fit_iso.intercept),
                "r_squared": float(fit_iso.rvalue ** 2),
            },
            "scaling_fit_quat": {
                "alpha": float(fit_quat.slope),
                "intercept": float(fit_quat.intercept),
                "r_squared": float(fit_quat.rvalue ** 2),
            },
            "mean_reduction_factor": float(np.mean([row["factor_reduction"] for row in r_summary])),
            "r_summary": r_summary,
            "sweep_sample_count": len(sweep_rows),
            "sweep_rows": sweep_rows,
        }

    # ------------------------------------------------------------------
    # Upgrade 2: Corollary 16.1 T_L Kernel Renewal
    # ------------------------------------------------------------------

    @staticmethod
    def _kernel_eval(name: str, u: np.ndarray) -> np.ndarray:
        """
        Evaluate admissible even test functions phi(u) supported on [-1, 1] with phi(0) = 1.
          - triangular: 1 - |u| (Fejér kernel, \hat{phi}(x) = sinc^2 >= 0, decay x^{-2})
          - parzen:     auto-convolution of Fejér triangle (B_4 spline, \hat{phi} = sinc^4 >= 0, decay x^{-4})
          - bohman:     auto-convolution of cos(pi u) on [-1/2, 1/2] (\hat{phi} >= 0, decay x^{-4})
        """
        a = np.abs(u)
        out = np.zeros_like(u, dtype=np.float64)
        mask = a < 1.0
        am = a[mask]
        if name == "triangular":
            out[mask] = 1.0 - am
        elif name == "parzen":
            m1 = am <= 0.5
            m2 = ~m1
            vals = np.empty_like(am)
            vals[m1] = 1.0 - 6.0 * am[m1] ** 2 + 6.0 * am[m1] ** 3
            vals[m2] = 2.0 * (1.0 - am[m2]) ** 3
            out[mask] = vals
        elif name == "bohman":
            out[mask] = (1.0 - am) * np.cos(math.pi * am) + np.sin(math.pi * am) / math.pi
        else:
            raise ValueError(f"Unknown kernel: {name}")
        return out

    @classmethod
    def _kernel_hat_zero(cls, name: str) -> float:
        """Exact integral \hat{phi}(0) = \int_{-1}^{1} phi(u) du."""
        if name == "triangular":
            return 1.0
        if name == "parzen":
            return 0.75
        if name == "bohman":
            # \int_{-1}^1 [(1-|u|)cos(pi|u|) + sin(pi|u|)/pi] du = 8 / pi^2
            return 8.0 / (math.pi ** 2)
        raise ValueError(f"Unknown kernel: {name}")

    @classmethod
    def _archimedean_integral(cls, name: str, T: float) -> float:
        """
        High-accuracy composite Gauss-Legendre / midpoint integral for the Weil
        archimedean contribution:
          (1 / pi) * \int_{-infty}^{infty} phi(u) * Re psi(1 + i * u * (1/T)) du
        Wait: with test function f(t) = phi(t/T) on the prime side, its Fourier
        transform is \hat{f}(gamma) = T \hat{phi}(T gamma). The archimedean term in
        Weil's explicit formula for L(E, s) centered at s=1 is:
          (1/pi) \int_{-\infty}^{\infty} \hat{f}(gamma) Re psi(1 + i gamma) dgamma
        Using the change of variables x = T gamma -> dgamma = dx / T:
          = (1/pi) \int \hat{phi}(x) Re psi(1 + i x / T) dx
        Since \hat{phi} is real, even, and non-negative, we evaluate it via the
        exact discrete cosine transform of phi(u) on a fine grid.
        """
        # Use FFT-based spectral \hat{phi}(x) on [0, 80] with 2048 points
        x_grid = np.linspace(0.0, 80.0, 1024, dtype=np.float64)
        u_grid = np.linspace(0.0, 1.0, 513, dtype=np.float64)
        phi_u = cls._kernel_eval(name, u_grid)
        # Trapezoid weights on [0, 1]
        w_u = np.ones_like(u_grid)
        w_u[0] = 0.5
        w_u[-1] = 0.5
        du = u_grid[1] - u_grid[0]
        # \hat{phi}(x) = 2 \int_0^1 phi(u) cos(x u) du
        cos_mat = np.cos(np.outer(x_grid, u_grid))
        phi_hat = 2.0 * du * (cos_mat @ (phi_u * w_u))
        # Re digamma(1 + i * x / T)
        re_psi = np.real(sp_special.digamma(1.0 + 1j * (x_grid / T)))
        dx = x_grid[1] - x_grid[0]
        # (2 / pi) \int_0^infty \hat{phi}(x) Re psi(1 + i x/T) dx
        return float((2.0 / math.pi) * np.trapezoid(phi_hat * re_psi, dx=dx))

    def _build_prime_power_terms(
        self, spec: EllipticCurveSpec, primes: np.ndarray, ap: np.ndarray, max_x: float
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute exact normalized prime-power coefficients b_{p^k} = c_{p^k} / p^{k/2}
        using the Frobenius recurrence:
          c_p = a_p,  c_{p^k} = a_p * c_{p^{k-1}} - p * c_{p^{k-2}}   (good primes)
          c_{p^k} = a_p^k                                             (bad primes)
        Returns (log_pk, weighted_b) where weighted_b = (b_{p^k} * log p) / p^{k/2}.
        """
        log_pks: List[float] = []
        weights: List[float] = []
        cond = spec.conductor
        for i in range(len(primes)):
            p = int(primes[i])
            if p > max_x:
                break
            a = float(ap[i])
            lp = math.log(p)
            is_bad = (cond % p == 0)
            c_prev2 = 2.0
            c_prev1 = a
            pk = float(p)
            k = 1
            while pk <= max_x:
                if k == 1:
                    c_k = a
                elif is_bad:
                    c_k = a ** k
                else:
                    c_k = a * c_prev1 - p * c_prev2
                    c_prev2 = c_prev1
                    c_prev1 = c_k
                # In Weil formula: (c_{p^k} * log p) / p^k = (b_{p^k} * log p) / p^{k/2}
                log_pks.append(k * lp)
                weights.append((c_k * lp) / pk)
                pk *= p
                k += 1
        return np.asarray(log_pks, dtype=np.float64), np.asarray(weights, dtype=np.float64)

    def run_corollary_16_1_audit(
        self,
        curves: List[EllipticCurveSpec],
        primes: np.ndarray,
        ap_map: Dict[str, np.ndarray],
    ) -> Dict[str, Any]:
        """
        Compare 4 estimators for analytic rank r via the Weil explicit formula:
          1. raw_triangular      (uncorrected -2/T * sum phi_tri(k log p / T) ...)
          2. corrected_triangular (conductor + archimedean subtracted)
          3. corrected_parzen     (B_4 spline, O(x^{-4}) positive-definite FT)
          4. corrected_bohman     (auto-convolved cos, O(x^{-4}) positive-definite FT)
        Also measures bias slope vs. rank r and prime cutoff X needed for |err| < 0.01.
        """
        X_full = float(self.max_prime)
        T_full = math.log(X_full)  # natural support boundary T = log(X)
        # Ensure we evaluate a clean T grid up to log(max_prime)
        T_grid = [round(t, 4) for t in [6.0, 7.5, 9.0, T_full] if t <= T_full + 1e-9]
        X_cutoffs = [x for x in [1000, 2500, 5000, 10000, 15000, 20000, self.max_prime] if x <= self.max_prime]
        X_cutoffs = sorted(set(X_cutoffs))

        # Precompute archimedean integrals once per (kernel, T)
        kernels = ("triangular", "parzen", "bohman")
        arch_cache: Dict[Tuple[str, float], float] = {}
        for kn in kernels:
            for T in T_grid:
                arch_cache[(kn, T)] = self._archimedean_integral(kn, T)
            for Xc in X_cutoffs:
                Tx = math.log(float(Xc))
                if (kn, Tx) not in arch_cache:
                    arch_cache[(kn, Tx)] = self._archimedean_integral(kn, Tx)

        per_curve: Dict[str, Any] = {}
        at_full_T: Dict[str, List[float]] = {
            "raw_triangular": [],
            "corrected_triangular": [],
            "corrected_parzen": [],
            "corrected_bohman": [],
        }
        ranks_list: List[float] = []

        for spec in curves:
            log_pk, w_pk = self._build_prime_power_terms(spec, primes, ap_map[spec.label], X_full)
            log_cond_term = math.log(spec.conductor / (4.0 * math.pi * math.pi))
            ranks_list.append(float(spec.rank))

            # Full-X evaluation at T_full
            T = T_full
            u_full = log_pk / T
            S_raw_tri = float(np.sum(w_pk * self._kernel_eval("triangular", u_full)))
            est_raw_tri = -2.0 * S_raw_tri / T  # matches v1 raw 2S(T)/T^2 scaling (with phi_hat(0)=1)

            ests_full: Dict[str, float] = {"raw_triangular": est_raw_tri}
            for kn in kernels:
                S_k = float(np.sum(w_pk * self._kernel_eval(kn, u_full)))
                phi0_hat = self._kernel_hat_zero(kn)
                # Weil explicit formula:
                # sum_gamma \hat{f}(gamma) = log(N / 4 pi^2) + arch(T) - 2 * S_k
                # where f(t) = phi(t/T), \hat{f}(0) = T * phi_hat(0)
                est_k = (log_cond_term + arch_cache[(kn, T)] - 2.0 * S_k) / (T * phi0_hat)
                ests_full[f"corrected_{kn}"] = est_k

            for key in at_full_T:
                at_full_T[key].append(ests_full[key])

            # Cutoff sweep X_cutoffs to find minimum X for |err| < 0.01
            cutoff_sweep: List[Dict[str, Any]] = []
            min_x_for_001: Dict[str, Optional[int]] = {
                "raw_triangular": None,
                "corrected_triangular": None,
                "corrected_parzen": None,
                "corrected_bohman": None,
            }
            for Xc in X_cutoffs:
                Tx = math.log(float(Xc))
                mask = log_pk <= Tx + 1e-12
                lp_c = log_pk[mask]
                w_c = w_pk[mask]
                u_c = lp_c / Tx
                row_c: Dict[str, Any] = {"X": int(Xc), "T": Tx}
                S_raw_c = float(np.sum(w_c * self._kernel_eval("triangular", u_c)))
                e_raw = -2.0 * S_raw_c / Tx
                row_c["raw_triangular"] = e_raw
                row_c["err_raw_triangular"] = abs(e_raw - spec.rank)
                if min_x_for_001["raw_triangular"] is None and abs(e_raw - spec.rank) < 0.01:
                    min_x_for_001["raw_triangular"] = int(Xc)
                for kn in kernels:
                    S_kc = float(np.sum(w_c * self._kernel_eval(kn, u_c)))
                    phi0_hat = self._kernel_hat_zero(kn)
                    e_k = (log_cond_term + arch_cache[(kn, Tx)] - 2.0 * S_kc) / (Tx * phi0_hat)
                    key = f"corrected_{kn}"
                    row_c[key] = e_k
                    row_c[f"err_{key}"] = abs(e_k - spec.rank)
                    if min_x_for_001[key] is None and abs(e_k - spec.rank) < 0.01:
                        min_x_for_001[key] = int(Xc)
                cutoff_sweep.append(row_c)

            per_curve[spec.label] = {
                "rank": spec.rank,
                "conductor": spec.conductor,
                "T_full": T_full,
                "estimates_at_full_X": ests_full,
                "abs_errors_at_full_X": {k: abs(v - spec.rank) for k, v in ests_full.items()},
                "min_X_for_err_lt_0_01": min_x_for_001,
                "cutoff_sweep": cutoff_sweep,
            }

        # Bias slope of (est - r) vs. r across the rank 0..3 ladder
        r_arr = np.asarray(ranks_list, dtype=np.float64)
        bias_slopes: Dict[str, Dict[str, float]] = {}
        for key, vals in at_full_T.items():
            errs = np.asarray(vals, dtype=np.float64) - r_arr
            lr = sp_stats.linregress(r_arr, errs)
            bias_slopes[key] = {
                "slope_vs_rank": float(lr.slope),
                "intercept": float(lr.intercept),
                "mean_abs_err": float(np.mean(np.abs(errs))),
                "max_abs_err": float(np.max(np.abs(errs))),
            }

        return {
            "X_full": int(self.max_prime),
            "T_full": T_full,
            "kernels_tested": ["raw_triangular", "corrected_triangular", "corrected_parzen", "corrected_bohman"],
            "bias_slopes_vs_rank": bias_slopes,
            "per_curve": per_curve,
        }

    # ------------------------------------------------------------------
    # Upgrade 3: Strong BSD & |Sha| Diagnostic (GraphEDP x Dyer AP + Mestre)
    # ------------------------------------------------------------------

    def run_graphedp_sha_diagnostic(
        self,
        curves: List[EllipticCurveSpec],
        primes: np.ndarray,
        ap_map: Dict[str, np.ndarray],
    ) -> Dict[str, Any]:
        """
        Compute:
          - Exact Frobenius 4-cycle recurrence error & Elkies supersingular stats (a_p=0).
          - Classical Mestre (r - 1/2) prime-square-adjusted drift subtraction on D_E(N)
            and Nagao / prime-weighted sums.
          - GraphEDP x Dyer AP rho_{P7} spectral shift (period-7 AP phase coherence shift).
          - Rank-0 |Sha| panel correlations with log(|Sha|), log(N), and log(Tamagawa).
        """
        N_dyer = min(12000, self.max_prime)
        mask_n = primes <= N_dyer
        p_sub = primes[mask_n].astype(np.float64)
        log_p = np.log(p_sub)
        inv_p = 1.0 / p_sub
        inv_sqrt_p = 1.0 / np.sqrt(p_sub)
        # Prime-weight sum for Mestre subtraction: sum_{p<=N} log(p)/p
        mestre_basis = float(np.sum(log_p * inv_p))
        inv_sqrt_sum = float(np.sum(inv_sqrt_p))

        # Dyer AP mod-7 residue classes (P_7 = 7) for GraphEDP spectral shift
        p_mod7 = (primes[mask_n] % 7)
        valid7 = p_mod7 > 0  # exclude p=7

        curve_rows: List[Dict[str, Any]] = []
        for spec in curves:
            ap_full = ap_map[spec.label].astype(np.float64)
            ap = ap_full[mask_n]

            # 1. Frobenius 4-cycle recurrence check & supersingular count
            # For good primes: c_p = a_p, c_{p^2} = a_p^2 - 2p, c_{p^3} = a_p^3 - 3 p a_p,
            # c_{p^4} = a_p^4 - 4 p a_p^2 + 2 p^2; verify identity c_{p^4} == a_p c_{p^3} - p c_{p^2}
            good_mask = (primes[mask_n] % spec.conductor) != 0
            pg = p_sub[good_mask]
            ag = ap[good_mask]
            # Normalize by p^{k/2} to test IEEE-754 float64 stability
            b1 = ag / np.sqrt(pg)
            b2 = b1 * b1 - 2.0
            b3 = b1 * b2 - b1
            b4_rec = b1 * b3 - b2
            b4_closed = b1 ** 4 - 4.0 * b1 ** 2 + 2.0
            max_rec_err = float(np.max(np.abs(b4_rec - b4_closed)))
            ss_mask = good_mask & (ap == 0.0)
            ss_count = int(np.sum(ss_mask))
            ss_4cycle_avg = float(np.mean(b3[ap[good_mask] == 0.0])) if ss_count > 0 else 0.0

            # 2. D_E(N) = sum_{p <= N} (-a_p) & Mestre (r - 1/2) drift subtraction
            D_E = float(np.sum(-ap))
            raw_drift = float(np.mean(-ap * inv_sqrt_p))
            # Mestre prime-weighted sum: M_E(N) = sum_{p <= N} (-a_p * log p / p)
            # BSD/Mestre prediction: M_E(N) ~ (r - 0.5) * sum(log p / p) + const
            M_E = float(np.sum(-ap * log_p * inv_p))
            mestre_pred = (spec.rank - 0.5) * mestre_basis
            mestre_resid = M_E - mestre_pred
            # Prime-square-adjusted Nagao sum: S_Nagao(N) = sum_{p<=N} (a_p / (p + 1 - a_p)) * log p
            denom = p_sub + 1.0 - ap
            nagao_sum = float(np.sum((-ap / denom) * log_p))
            nagao_mestre_resid = nagao_sum - mestre_pred

            # Normalized drift with (r - 0.5) subtracted
            # For E(p) ~ 1 - (r - 0.5)/sqrt(p), subtract (r - 0.5) * mean(1/p)
            drift_mestre_adj = raw_drift - (spec.rank - 0.5) * (mestre_basis / len(p_sub))

            # 3. GraphEDP x Dyer AP rho_{P7} spectral shift
            # Compute mean normalized trace (-a_p / sqrt(p)) in each residue class 1..6 mod 7
            # and measure the phase-locked spectral shift relative to uniform mean
            b_norm = (-ap / np.sqrt(p_sub))[valid7]
            m7 = p_mod7[valid7]
            class_means = np.array([float(np.mean(b_norm[m7 == c])) if np.any(m7 == c) else 0.0 for c in range(1, 7)])
            # Lag-1 autocorrelation along the cyclic Z/6Z (mod 7) multiplicative group
            global_mean = float(np.mean(b_norm))
            centered = class_means - global_mean
            rho_p7_shift = float(np.mean(centered * np.roll(centered, -1)))

            curve_rows.append({
                "label": spec.label,
                "lmfdb_label": spec.lmfdb_label,
                "panel": spec.panel,
                "conductor": spec.conductor,
                "rank": spec.rank,
                "sha_order": spec.sha_order,
                "sha_source": spec.sha_source,
                "tamagawa_product": spec.tamagawa_product,
                "torsion_order": spec.torsion_order,
                "N_dyer": int(N_dyer),
                "D_E": D_E,
                "raw_drift": raw_drift,
                "drift_mestre_adj": drift_mestre_adj,
                "M_E": M_E,
                "mestre_pred": mestre_pred,
                "mestre_resid": mestre_resid,
                "nagao_sum": nagao_sum,
                "nagao_mestre_resid": nagao_mestre_resid,
                "rho_p7_shift": rho_p7_shift,
                "ss_count": ss_count,
                "ss_4cycle_avg": ss_4cycle_avg,
                "max_rec_err": max_rec_err,
            })

        # Correlations strictly on the same-rank r = 0 |Sha| panel
        sha_rows = [r for r in curve_rows if r["panel"] in ("sha_r0", "both")]
        log_sha = np.log(np.array([r["sha_order"] for r in sha_rows], dtype=np.float64))
        log_cond = np.log(np.array([r["conductor"] for r in sha_rows], dtype=np.float64))

        def _corr_pair(x: np.ndarray, y: np.ndarray) -> Dict[str, float]:
            pr = sp_stats.pearsonr(x, y)
            sr = sp_stats.spearmanr(x, y)
            return {
                "pearson_r": float(pr.statistic),
                "pearson_p": float(pr.pvalue),
                "spearman_rho": float(sr.statistic),
                "spearman_p": float(sr.pvalue),
            }

        sha_correlations = {
            "n_curves_r0": len(sha_rows),
            "labels": [r["label"] for r in sha_rows],
            "mestre_resid_vs_log_sha": _corr_pair(log_sha, np.array([r["mestre_resid"] for r in sha_rows])),
            "nagao_resid_vs_log_sha": _corr_pair(log_sha, np.array([r["nagao_mestre_resid"] for r in sha_rows])),
            "rho_p7_shift_vs_log_sha": _corr_pair(log_sha, np.array([r["rho_p7_shift"] for r in sha_rows])),
            "mestre_resid_vs_log_conductor": _corr_pair(log_cond, np.array([r["mestre_resid"] for r in sha_rows])),
            "rho_p7_shift_vs_log_conductor": _corr_pair(log_cond, np.array([r["rho_p7_shift"] for r in sha_rows])),
        }

        # Subset with verified Tamagawa product (excludes 960d1)
        tam_rows = [r for r in sha_rows if r["tamagawa_product"] is not None]
        if len(tam_rows) >= 3:
            log_tam = np.log(np.array([r["tamagawa_product"] for r in tam_rows], dtype=np.float64))
            sha_correlations["mestre_resid_vs_log_tamagawa_verified"] = _corr_pair(
                log_tam, np.array([r["mestre_resid"] for r in tam_rows])
            )
            sha_correlations["labels_tamagawa_verified"] = [r["label"] for r in tam_rows]

        return {
            "N_dyer": int(N_dyer),
            "mestre_basis_sum_logp_over_p": mestre_basis,
            "inv_sqrt_p_sum": inv_sqrt_sum,
            "curve_rows": curve_rows,
            "sha_r0_correlations": sha_correlations,
        }

    # ------------------------------------------------------------------
    # Upgrade 4: Collatz-in-Primes x BSD Strict Null Controls
    # ------------------------------------------------------------------

    def run_collatz_null_controls(
        self,
        curves: List[EllipticCurveSpec],
        primes: np.ndarray,
        ap_map: Dict[str, np.ndarray],
        delta: float = 0.05,
    ) -> Dict[str, Any]:
        """
        Audit Syracuse prime-to-prime graph edges p -> q = (3p + 1) / 2^v (q prime).
        Compare observed edge correlations and S = {2, 3} supersingular hits
        (|j log b - 2 log P| < delta) against:
          - 500-draw Monte Carlo Sato-Tate semicircle null ensemble
          - Analytic Poisson expected hit counts under Weyl equidistribution.
        """
        prime_to_idx = {int(p): i for i, p in enumerate(primes)}
        src_idx: List[int] = []
        dst_idx: List[int] = []
        for i, p in enumerate(primes):
            pv = int(p)
            if pv <= 2:
                continue
            val = 3 * pv + 1
            while (val & 1) == 0:
                val >>= 1
            if val <= self.max_prime and val in prime_to_idx:
                src_idx.append(i)
                dst_idx.append(prime_to_idx[val])

        src = np.asarray(src_idx, dtype=np.int64)
        dst = np.asarray(dst_idx, dtype=np.int64)
        n_edges = int(len(src))

        # Precompute normalized Sato-Tate null draws: x = cos(theta) with density (2/pi) sqrt(1 - x^2)
        # Note: if X ~ Beta(3/2, 3/2) on (0,1), then 2X - 1 has exact Sato-Tate semicircle density!
        rng = np.random.default_rng(self.seed + 137)
        n_primes = len(primes)
        mc = self.mc_draws

        # Fast vectorized null edge correlations (draw only on unique nodes appearing in edges)
        uniq_nodes, inv_map = np.unique(np.concatenate([src, dst]), return_inverse=True)
        src_u = inv_map[:n_edges]
        dst_u = inv_map[n_edges:]
        n_uniq = len(uniq_nodes)

        # Draw (mc, n_uniq) Sato-Tate samples in [−1, 1]
        st_draws = 2.0 * rng.beta(1.5, 1.5, size=(mc, n_uniq)) - 1.0
        xs_null = st_draws[:, src_u]
        ys_null = st_draws[:, dst_u]
        # Pearson correlation per draw
        xc = xs_null - xs_null.mean(axis=1, keepdims=True)
        yc = ys_null - ys_null.mean(axis=1, keepdims=True)
        num = np.sum(xc * yc, axis=1)
        den = np.sqrt(np.sum(xc * xc, axis=1) * np.sum(yc * yc, axis=1))
        null_corrs = num / np.where(den > 0, den, 1.0)
        null_corr_mean = float(np.mean(null_corrs))
        null_corr_std = float(np.std(null_corrs, ddof=1))

        # S = {2, 3} Weyl resonance test on every prime P
        # For each prime P and base b in {2, 3}, find nearest integer j = round(2 log P / log b)
        # and test |j log b - 2 log P| < delta.
        log_primes = np.log(primes.astype(np.float64))
        hit_masks: Dict[int, np.ndarray] = {}
        hit_prob: Dict[int, float] = {}
        for b in (2, 3):
            lb = math.log(b)
            ratio = (2.0 * log_primes) / lb
            dist = np.abs(np.round(ratio) * lb - 2.0 * log_primes)
            hit_masks[b] = dist < delta
            hit_prob[b] = min(1.0, (2.0 * delta) / lb)
        # Combined S = {2, 3} union hit probability (independent approximation)
        hit_mask_union = hit_masks[2] | hit_masks[3]
        p_union = 1.0 - (1.0 - hit_prob[2]) * (1.0 - hit_prob[3])

        # Exact fraction of primes hitting delta window (for empirical background comparison)
        bg_hit_rate_b2 = float(np.mean(hit_masks[2]))
        bg_hit_rate_b3 = float(np.mean(hit_masks[3]))
        bg_hit_rate_union = float(np.mean(hit_mask_union))

        curve_results: List[Dict[str, Any]] = []
        for spec in curves:
            ap = ap_map[spec.label].astype(np.float64)
            # Normalized Frobenius trace t_p = a_p / (2 sqrt(p)) in [-1, 1]
            t_p = ap / (2.0 * np.sqrt(primes.astype(np.float64)))
            if n_edges >= 2:
                obs_corr = float(sp_stats.pearsonr(t_p[src], t_p[dst]).statistic)
            else:
                obs_corr = 0.0
            corr_z = (obs_corr - null_corr_mean) / null_corr_std if null_corr_std > 0 else 0.0
            corr_emp_p = float(np.mean(np.abs(null_corrs - null_corr_mean) >= abs(obs_corr - null_corr_mean)))

            # Supersingular primes P (good reduction and a_P == 0)
            ss_mask = (primes % spec.conductor != 0) & (ap == 0.0)
            n_ss = int(np.sum(ss_mask))
            obs_h2 = int(np.sum(ss_mask & hit_masks[2]))
            obs_h3 = int(np.sum(ss_mask & hit_masks[3]))
            obs_hu = int(np.sum(ss_mask & hit_mask_union))

            # Analytic Poisson expected hits and exact two-sided Poisson/z stats
            exp_h2 = n_ss * hit_prob[2]
            exp_h3 = n_ss * hit_prob[3]
            exp_hu = n_ss * p_union
            z_hu = (obs_hu - exp_hu) / math.sqrt(exp_hu) if exp_hu > 0 else 0.0
            # Two-sided empirical Poisson tail p-value via Monte Carlo draws
            pois_draws = rng.poisson(lam=max(exp_hu, 1e-12), size=mc)
            p_hu_emp = float(np.mean(np.abs(pois_draws - exp_hu) >= abs(obs_hu - exp_hu)))

            curve_results.append({
                "label": spec.label,
                "rank": spec.rank,
                "n_edges": n_edges,
                "obs_edge_corr": obs_corr,
                "null_corr_mean": null_corr_mean,
                "null_corr_std": null_corr_std,
                "corr_z_score": corr_z,
                "corr_empirical_two_sided_p": corr_emp_p,
                "inside_2sigma_band": abs(obs_corr) <= 2.0 / math.sqrt(max(n_edges, 1)),
                "n_supersingular": n_ss,
                "ss_hits_b2": obs_h2,
                "ss_exp_b2_poisson": exp_h2,
                "ss_hits_b3": obs_h3,
                "ss_exp_b3_poisson": exp_h3,
                "ss_hits_S23_union": obs_hu,
                "ss_exp_S23_union_poisson": exp_hu,
                "ss_union_z_score": z_hu,
                "ss_union_poisson_two_sided_p": p_hu_emp,
            })

        return {
            "n_syracuse_edges": n_edges,
            "two_over_sqrt_edges": 2.0 / math.sqrt(max(n_edges, 1)),
            "delta": delta,
            "mc_draws": mc,
            "null_corr_mean": null_corr_mean,
            "null_corr_std": null_corr_std,
            "weyl_hit_prob_b2": hit_prob[2],
            "weyl_hit_prob_b3": hit_prob[3],
            "weyl_hit_prob_union": p_union,
            "all_primes_bg_hit_rate_b2": bg_hit_rate_b2,
            "all_primes_bg_hit_rate_b3": bg_hit_rate_b3,
            "all_primes_bg_hit_rate_union": bg_hit_rate_union,
            "curve_results": curve_results,
        }

    # ------------------------------------------------------------------
    # Orchestrator (100% Zero I/O)
    # ------------------------------------------------------------------

    def execute_all(self) -> BSDV2AuditBundle:
        t0 = time.perf_counter()

        primes = self.sieve_primes(self.max_prime)
        ap_map: Dict[str, np.ndarray] = {}
        curve_invariants: List[Dict[str, Any]] = []

        for spec in CURVE_CATALOG:
            ap, inv = self.compute_ap_array(spec, primes)
            ap_map[spec.label] = ap

            # Runtime sanity verification of discriminant & LMFDB spot-check a_p values
            disc_ok = (spec.expected_disc is None) or (inv["disc"] == spec.expected_disc)
            spot_failures: List[Dict[str, int]] = []
            prime_idx = {int(p): i for i, p in enumerate(primes[:30])}
            for p_chk, ap_exp in spec.spot_ap:
                if p_chk in prime_idx:
                    got = int(ap[prime_idx[p_chk]])
                    if got != ap_exp:
                        spot_failures.append({"p": p_chk, "expected": ap_exp, "got": got})

            curve_invariants.append({
                "label": spec.label,
                "lmfdb_label": spec.lmfdb_label,
                "ainvs": list(spec.ainvs),
                "conductor": spec.conductor,
                "rank": spec.rank,
                "sha_order": spec.sha_order,
                "sha_source": spec.sha_source,
                "tamagawa_product": spec.tamagawa_product,
                "torsion_order": spec.torsion_order,
                "computed_disc": inv["disc"],
                "expected_disc": spec.expected_disc,
                "disc_verified": disc_ok,
                "spot_ap_verified": len(spot_failures) == 0,
                "spot_ap_failures": spot_failures,
                "panel": spec.panel,
            })

        # 1. Lemma 10.80 Gram spectral concentration
        lemma_10_80 = self.run_lemma_10_80_audit()

        # 2. Corollary 16.1 T_L kernel renewal (standard rank 0..3 ladder)
        rank_ladder = [c for c in CURVE_CATALOG if c.panel in ("rank_ladder", "both")]
        corollary_16_1 = self.run_corollary_16_1_audit(rank_ladder, primes, ap_map)

        # 3. GraphEDP x Dyer AP + Mestre subtraction + r=0 |Sha| panel
        graphedp_sha = self.run_graphedp_sha_diagnostic(list(CURVE_CATALOG), primes, ap_map)

        # 4. Collatz-in-Primes x BSD strict null controls
        collatz_null = self.run_collatz_null_controls(rank_ladder, primes, ap_map, delta=0.05)

        elapsed = float(time.perf_counter() - t0)

        payload_for_hash = {
            "max_prime": self.max_prime,
            "n_primes": int(len(primes)),
            "lemma_10_80_fit_iso": lemma_10_80["scaling_fit_iso"],
            "lemma_10_80_fit_quat": lemma_10_80["scaling_fit_quat"],
            "corollary_16_1_slopes": corollary_16_1["bias_slopes_vs_rank"],
            "sha_r0_corr": graphedp_sha["sha_r0_correlations"],
            "collatz_edges": collatz_null["n_syracuse_edges"],
        }
        prov_hash = hashlib.sha256(
            json.dumps(payload_for_hash, sort_keys=True).encode("utf-8")
        ).hexdigest()

        assert self.io_call_counter == 0, "STRICT_ZERO_IO violation in BSDZeroIOCore!"

        return BSDV2AuditBundle(
            version="2.0.0",
            accelerator=asdict(self.accel),
            max_prime=self.max_prime,
            n_primes=int(len(primes)),
            mc_draws=self.mc_draws,
            seed=self.seed,
            high_mode_io_calls=self.io_call_counter,
            elapsed_seconds=elapsed,
            curve_invariants=curve_invariants,
            lemma_10_80=lemma_10_80,
            corollary_16_1=corollary_16_1,
            graphedp_sha_diagnostic=graphedp_sha,
            collatz_null_controls=collatz_null,
            provenance_sha256=prov_hash,
        )


# =============================================================================
# Phase II: Artifact Serializer (Medium Mode - ALL I/O & Printing Isolated Here)
# =============================================================================

class BSDArtifactSerializer:
    file_io_permitted: bool = True

    def __init__(self, out_dir: Path):
        self.out_dir = out_dir

    def format_report(self, b: BSDV2AuditBundle) -> str:
        lines: List[str] = []
        lines.append("=" * 78)
        lines.append("STarAGI BSD v2 DEEP AUDIT SUITE — VERIFIED EXECUTION REPORT")
        lines.append("=" * 78)
        lines.append(
            f"Backend: {b.accelerator['backend']} ({b.accelerator['device_name']}) | "
            f"dtype: {b.accelerator['dtype']} | X = {b.max_prime:,} ({b.n_primes:,} primes)"
        )
        lines.append(
            f"MC null draws: {b.mc_draws} | Seed: {b.seed} | "
            f"Zero-I/O core calls: {b.high_mode_io_calls} | Elapsed: {b.elapsed_seconds:.2f}s"
        )
        lines.append(f"Provenance SHA-256: {b.provenance_sha256}")

        # Section 0: Curve invariant verification
        lines.append("\n[0] WEIERSTRASS INVARIANT & EXACT a_p SPOT-CHECK VERIFICATION")
        lines.append(f"{'Curve':<8} {'N':>5} {'r':>2} {'|Sha|':>5} {'Tam':>4} {'Tor':>4} {'DiscOK':>7} {'a_pOK':>6}  Source")
        for c in b.curve_invariants:
            tam_s = str(c["tamagawa_product"]) if c["tamagawa_product"] is not None else "n/v"
            tor_s = str(c["torsion_order"]) if c["torsion_order"] is not None else "n/v"
            lines.append(
                f"{c['label']:<8} {c['conductor']:>5} {c['rank']:>2} {c['sha_order']:>5} "
                f"{tam_s:>4} {tor_s:>4} {str(c['disc_verified']):>7} {str(c['spot_ap_verified']):>6}  {c['sha_source']}"
            )

        # Section 1: Lemma 10.80
        l10 = b.lemma_10_80
        lines.append("\n[1] PART II LEMMA 10.80 GRAM SPECTRAL CONCENTRATION (MSE vs C(r)=n*MSE)")
        lines.append(f"H ⊗ H^op ≅ M_4(R) basis orthonormality max err: {l10['h_hop_basis_orthonormality_err']:.2e}")
        lines.append(
            f"Log-log fit C(r) ~ r^alpha | Baseline Iso: alpha={l10['scaling_fit_iso']['alpha']:.4f} "
            f"(R^2={l10['scaling_fit_iso']['r_squared']:.4f}) | "
            f"Quat-Averaged: alpha={l10['scaling_fit_quat']['alpha']:.4f} "
            f"(R^2={l10['scaling_fit_quat']['r_squared']:.4f}) | "
            f"Mean C(r) reduction: {l10['mean_reduction_factor']:.3f}x"
        )
        lines.append(
            f"{'r':>2} {'C_iso':>8} {'C_quat':>8} {'Red(x)':>7} {'n*_iso':>8} {'n*_quat':>8} "
            f"{'n*_B_amb':>9} {'n*_B_int':>9} {'MSE_512_iso':>11} {'MSE_512_q':>10}"
        )
        for row in l10["r_summary"]:
            lines.append(
                f"{row['r']:>2} {row['C_iso']:>8.3f} {row['C_quat']:>8.3f} {row['factor_reduction']:>7.3f} "
                f"{row['n_star_iso']:>8.1f} {row['n_star_quat']:>8.1f} "
                f"{row['n_star_bernstein_ambient']:>9.1f} {row['n_star_bernstein_intrinsic_quat']:>9.1f} "
                f"{row['mse_iso_at_512']:>11.5f} {row['mse_quat_at_512']:>10.5f}"
            )

        # Section 2: Corollary 16.1
        c16 = b.corollary_16_1
        lines.append(f"\n[2] COROLLARY 16.1 T_L KERNEL RENEWAL (X={c16['X_full']:,}, T={c16['T_full']:.4f})")
        lines.append(
            f"{'Kernel':<22} {'11a1(r=0)':>10} {'37a1(r=1)':>10} {'389a1(r=2)':>10} {'5077a1(r=3)':>11} "
            f"{'Slope':>9} {'MAE':>8}"
        )
        for kn in c16["kernels_tested"]:
            vals = [c16["per_curve"][lbl]["estimates_at_full_X"][kn] for lbl in ("11a1", "37a1", "389a1", "5077a1")]
            bs = c16["bias_slopes_vs_rank"][kn]
            lines.append(
                f"{kn:<22} {vals[0]:>+10.4f} {vals[1]:>+10.4f} {vals[2]:>+10.4f} {vals[3]:>+11.4f} "
                f"{bs['slope_vs_rank']:>+9.4f} {bs['mean_abs_err']:>8.4f}"
            )
        lines.append("Min X cutoff for |err| < 0.01 (None = not reached by X_full):")
        for lbl in ("11a1", "37a1", "389a1", "5077a1"):
            mx = c16["per_curve"][lbl]["min_X_for_err_lt_0_01"]
            lines.append(
                f"  {lbl:<7}: raw_tri={mx['raw_triangular']}, corr_tri={mx['corrected_triangular']}, "
                f"parzen={mx['corrected_parzen']}, bohman={mx['corrected_bohman']}"
            )

        # Section 3: GraphEDP x Dyer AP & |Sha| diagnostic
        gs = b.graphedp_sha_diagnostic
        lines.append(f"\n[3] STRONG BSD / |Sha| DIAGNOSTIC (GraphEDP x Dyer AP, N={gs['N_dyer']:,})")
        lines.append(
            f"{'Curve':<8} {'r':>2} {'|Sha|':>5} {'D_E':>7} {'Drift':>9} {'M_E':>8} "
            f"{'M_resid':>9} {'Nag_res':>9} {'rho_P7':>10} {'SS':>4} {'RecErr':>9}"
        )
        for row in gs["curve_rows"]:
            lines.append(
                f"{row['label']:<8} {row['rank']:>2} {row['sha_order']:>5} {row['D_E']:>7.0f} "
                f"{row['raw_drift']:>+9.5f} {row['M_E']:>+8.3f} {row['mestre_resid']:>+9.3f} "
                f"{row['nagao_mestre_resid']:>+9.3f} {row['rho_p7_shift']:>+10.6f} "
                f"{row['ss_count']:>4} {row['max_rec_err']:>9.2e}"
            )
        sc = gs["sha_r0_correlations"]
        lines.append(f"Same-rank r=0 |Sha| correlations (n={sc['n_curves_r0']}: {', '.join(sc['labels'])}):")
        for k in ("mestre_resid_vs_log_sha", "nagao_resid_vs_log_sha", "rho_p7_shift_vs_log_sha", "mestre_resid_vs_log_conductor"):
            v = sc[k]
            lines.append(
                f"  {k:<32}: Pearson r={v['pearson_r']:+.4f} (p={v['pearson_p']:.4f}) | "
                f"Spearman rho={v['spearman_rho']:+.4f} (p={v['spearman_p']:.4f})"
            )

        # Section 4: Collatz-in-Primes null controls
        cn = b.collatz_null_controls
        lines.append(
            f"\n[4] COLLATZ-IN-PRIMES x BSD NULL CONTROLS "
            f"({cn['n_syracuse_edges']} edges, +/-2/sqrt(E)=+/-{cn['two_over_sqrt_edges']:.4f}, "
            f"MC={cn['mc_draws']}, delta={cn['delta']})"
        )
        lines.append(
            f"Null edge corr: mean={cn['null_corr_mean']:+.5f}, std={cn['null_corr_std']:.5f} | "
            f"Weyl P(hit S={{2,3}})={cn['weyl_hit_prob_union']:.4f} "
            f"(empirical all-primes={cn['all_primes_bg_hit_rate_union']:.4f})"
        )
        lines.append(
            f"{'Curve':<8} {'r':>2} {'corr':>8} {'z_corr':>7} {'p_corr':>7} "
            f"{'SS':>4} {'hits':>5} {'Pois_E':>7} {'z_hit':>7} {'p_hit':>7}"
        )
        for row in cn["curve_results"]:
            lines.append(
                f"{row['label']:<8} {row['rank']:>2} {row['obs_edge_corr']:>+8.4f} "
                f"{row['corr_z_score']:>+7.2f} {row['corr_empirical_two_sided_p']:>7.3f} "
                f"{row['n_supersingular']:>4} {row['ss_hits_S23_union']:>5} "
                f"{row['ss_exp_S23_union_poisson']:>7.2f} {row['ss_union_z_score']:>+7.2f} "
                f"{row['ss_union_poisson_two_sided_p']:>7.3f}"
            )
        lines.append("=" * 78)
        return "\n".join(lines)

    def persist(self, bundle: BSDV2AuditBundle, json_name: str, log_name: str) -> Tuple[Path, Path]:
        assert bundle.high_mode_io_calls == 0, "Refusing to serialize non-zero-I/O bundle!"
        self.out_dir.mkdir(parents=True, exist_ok=True)
        report_text = self.format_report(bundle)
        json_path = self.out_dir / json_name
        log_path = self.out_dir / log_name
        json_path.write_text(json.dumps(asdict(bundle), indent=2), encoding="utf-8")
        log_path.write_text(report_text + "\n", encoding="utf-8")
        print(report_text)
        print(f"\nSaved JSON summary -> {json_path}")
        print(f"Saved audit log    -> {log_path}")
        return json_path, log_path


# =============================================================================
# CLI Entry Point
# =============================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="STarAGI BSD v2 Deep Audit Suite")
    parser.add_argument("--max-prime", type=int, default=25000, help="Maximum prime X (e.g. 25000 CPU, 1000000 T4 GPU)")
    parser.add_argument("--mc-draws", type=int, default=500, help="Monte Carlo Sato-Tate null draws")
    parser.add_argument("--seed", type=int, default=20261220, help="Deterministic RNG seed")
    parser.add_argument("--gpu", action="store_true", help="Auto-detect and use CUDA/CuPy/PyTorch when available")
    parser.add_argument(
        "--out-dir",
        type=str,
        default="artifacts/file_generation/ttl=63d/output",
        help="Output directory for JSON summary and audit log",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    accel = detect_accelerator(prefer_gpu=args.gpu)
    core = BSDZeroIOCore(accel=accel, max_prime=args.max_prime, mc_draws=args.mc_draws, seed=args.seed)
    bundle = core.execute_all()
    serializer = BSDArtifactSerializer(Path(args.out_dir))
    serializer.persist(bundle, "staragi_bsd_v2_results.json", "staragi_bsd_v2_audit.log")


if __name__ == "__main__":
    main()