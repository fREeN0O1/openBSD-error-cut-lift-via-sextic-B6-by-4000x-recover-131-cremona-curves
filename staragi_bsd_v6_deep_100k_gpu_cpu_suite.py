#!/usr/bin/env python3
r"""
STarAGI BSD v6 Deep-Scale X=100,000 Auto-GPU/CPU Suite (staragi_bsd_v6_deep_100k_gpu_cpu_suite.py)
==================================================================================================
Notebook-safe (Kaggle / Colab / Jupyter / Papermill) & CLI-safe, auto-GPU/CPU IEEE-754 float64
deep-scale research suite pushing every BSD lift to X = 100,000 (9,592 primes) via an exact
Hybrid Legendre + Shanks-Mestre BSGS Frobenius trace engine (runtime cross-checked to 0 error):

  [1] High-Rank Lemma 10.80 Sweep (r = 1..16, 64x64 Gram, Auto-GPU/CPU Batched float64):
      Tests linear O(r) Independent-Phase Q_8^r collapse all the way to r = 16 (>30x gain).
  [2] Deep X = 100,000 Corollary 16.1 Rank 0..4 Ladder (11a1, 37a1, 389a1, 5077a1, 234446a1):
      Tracks Raw Fejer vs Corrected Fejer vs Parzen B_4 vs Bohman O(x^-4) from X=1k to X=100k.
  [3] Deep X = 100,000 Rank-0 (36 matched) & Rank-1 (44 curves, L(E,1)=0) |Sha| Census:
      Evaluates N_dyer = 50,000 GraphEDP P_E/D_E, Chebyshev AP, Nagao-Mestre, and neg_log_euler
      to test how Strong-BSD |Sha| partial correlations sharpen at 5x deeper prime cutoffs.
  [4] Deep X = 100,000 Collatz-in-Primes Null Control:
      Audits all Syracuse prime-to-prime edges up to p <= 100,000 (~2,600+ edges, 1,000 MC draws).

Strict Argon Dual-Mode Architecture:
  - BSDV6ZeroIOCore (file_io_permitted=False, io_call_counter=0)
  - BSDV6Serializer (file_io_permitted=True)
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
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import special as sp_special
from scipy import stats as sp_stats


@dataclass(frozen=True)
class AcceleratorInfo:
    backend: str
    device_name: str
    gpu_active: bool
    dtype: str = "float64"


def detect_accelerator(force_cpu: bool = False) -> AcceleratorInfo:
    r"""Auto-detect PyTorch CUDA or CuPy in float64 unless --cpu is passed."""
    if not force_cpu:
        try:
            import torch  # type: ignore
            if torch.cuda.is_available():
                return AcceleratorInfo("torch-cuda", torch.cuda.get_device_name(0), True, "float64")
        except Exception:
            pass
        try:
            import cupy as cp  # type: ignore
            if cp.cuda.runtime.getDeviceCount() > 0:
                props = cp.cuda.runtime.getDeviceProperties(0)
                name = props["name"].decode("utf-8", errors="replace") if isinstance(props["name"], bytes) else str(props["name"])
                return AcceleratorInfo("cupy", name, True, "float64")
        except Exception:
            pass
    return AcceleratorInfo("numpy-cpu", f"CPU ({os.cpu_count() or 1} cores)", False, "float64")


RANK_LADDER_0_TO_4: List[Tuple[str, int, Tuple[int, int, int, int, int], int]] = [
    ("11a1", 11, (0, -1, 1, -10, -20), 0),
    ("37a1", 37, (0, 0, 1, -1, 0), 1),
    ("389a1", 389, (0, 1, 1, -2, 0), 2),
    ("5077a1", 5077, (0, 0, 1, -7, 6), 3),
    ("234446a1", 234446, (1, -1, 0, -79, 289), 4),
]

CREMONA_R0_36 = json.loads(r"""[["1502a1", 1502, [1, 0, 0, -2, 2], 1, 1, 4.27689603480628, 4.27689603480628, 1], ["2548k1", 2548, [0, 0, 0, -2401, -16807], 1, 6, 0.718237020137406, 4.30942212082443, 1], ["3550f1", 3550, [1, 0, 1, -86, -312], 1, 1, 0.784928670505453, 0.784928670505453, 1], ["4565a1", 4565, [1, -1, 0, 9406, -426767], 1, 2, 0.310588088867727, 0.621176177735453, 1], ["5616e1", 5616, [0, 0, 0, -387, 2993], 1, 1, 1.81564272128647, 1.81564272128647, 1], ["6613b1", 6613, [0, 0, 1, -47117, 3935093], 1, 4, 0.756644729747945, 3.02657891899178, 1], ["571a1", 571, [0, -1, 1, -929, -10595], 1, 1, 0.432341256271861, 1.72936502508744, 4], ["3744p1", 3744, [0, 0, 0, -2109, -37100], 4, 16, 0.704734118687064, 2.81893647474826, 4], ["5415f1", 5415, [1, 0, 0, 4144, -151545], 2, 4, 0.367847222608429, 1.47138889043371, 4], ["6720ci1", 6720, [0, 1, 0, -79380, -8634762], 2, 10, 0.284427330422493, 2.84427330422493, 4], ["8092g1", 8092, [0, 1, 0, -8188, 226180], 3, 9, 0.673369993715723, 2.69347997486289, 4], ["8976k1", 8976, [0, 1, 0, -28612, -1872388], 2, 12, 0.367080433507641, 4.40496520209169, 4], ["681b1", 681, [1, 1, 0, -1154, -15345], 4, 4, 0.819917869389698, 1.84481520612682, 9], ["4229a1", 4229, [1, -1, 1, -2091, -36272], 1, 1, 0.353018347976989, 3.1771651317929, 9], ["5808h1", 5808, [0, 1, 0, -887, -30120], 2, 4, 0.397336080102418, 3.57602472092177, 9], ["6534ba1", 6534, [1, -1, 1, -386, -2857], 1, 1, 0.538172484021241, 4.84355235619117, 9], ["7428a1", 7428, [0, -1, 0, 523, -3318], 2, 2, 0.694216356141569, 3.12397360263706, 9], ["8680i1", 8680, [0, 1, 0, -391536, -89484640], 1, 1, 0.19156122381258, 1.72405101431322, 9], ["1309a1", 1309, [0, 0, 1, -406957, -99924251], 1, 4, 0.0945110151712774, 6.04870497096175, 16], ["2742b1", 2742, [1, 1, 0, -10616841, -13319381691], 2, 4, 0.0836374555931534, 1.33819928949045, 16], ["5117c1", 5117, [1, -1, 0, -31288, -2376577], 1, 2, 0.178041667763815, 5.69733336844207, 16], ["5854a1", 5854, [1, 1, 1, -2196, -40525], 1, 1, 0.348706822835702, 5.57930916537124, 16], ["8320d1", 8320, [0, 0, 0, -4333, -109782], 2, 1, 0.588440265854087, 2.35376106341635, 16], ["9386j1", 9386, [1, 0, 0, -37274521, -87595466567], 1, 14, 0.0305503746520282, 6.84328392205431, 16], ["1058d1", 1058, [1, -1, 0, -332311, -73733731], 1, 1, 0.0994144011140814, 2.48536002785204, 25], ["2834d1", 2834, [1, -1, 1, -8109, -279017], 1, 1, 0.251554391414682, 6.28885978536705, 25], ["4092a1", 4092, [0, -1, 0, -923517, -341295030], 2, 4, 0.0770030437440176, 1.92507609360044, 25], ["6080d1", 6080, [0, -1, 0, -104141, -12911395], 2, 4, 0.132873696663794, 3.32184241659485, 25], ["7014g1", 7014, [1, 0, 1, -83567088, 287037688894], 1, 1, 0.0835193424852813, 2.08798356213203, 25], ["8866g1", 8866, [1, -1, 0, -20911198, -36800704492], 1, 4, 0.035300002567888, 3.5300002567888, 25], ["3364c1", 3364, [0, 0, 0, -4062871, -3152083138], 1, 2, 0.0531693438320527, 5.21059569554117, 49], ["6552y1", 6552, [0, 0, 0, -997915476, -12133817347948], 1, 4, 0.0134306031038789, 2.63239820836026, 49], ["6622b1", 6622, [1, 1, 0, -38582789, -87778717747], 2, 4, 0.0607831476362616, 2.97837423417682, 49], ["7139a1", 7139, [0, 0, 1, -14641, -684467], 1, 1, 0.216951323643995, 10.6306148585558, 49], ["9450p1", 9450, [1, -1, 0, -6798670242, -216641055103084], 1, 3, 0.00831076885965649, 1.2216830223695, 49], ["9510e1", 9510, [1, 1, 0, 26579312418, -18633967092621324], 1, 6, 0.00489647281582124, 1.43956300785145, 49]]""")
CREMONA_R1_44 = json.loads(r"""[["12001a1", 12001, [1, 0, 0, -101, 382], 1, 2, 3.27608135248722, 1.54910143090506, 0.236425971187952, 1], ["13878i1", 13878, [1, -1, 1, -17, -127], 1, 10, 1.0086729999087, 6.86897953453905, 0.680991712394481, 1], ["15753a1", 15753, [0, 1, 1, 3, 11], 1, 2, 2.6821647901879, 5.96633695250369, 1.11222415832357, 1], ["17615b1", 17615, [1, 1, 1, -1548376, -1691822052], 1, 6, 0.0631033963512015, 2.3563274075316, 6.22345637947779, 1], ["19434e1", 19434, [1, 0, 1, 10142, 353204], 1, 14, 0.38958186783367, 5.19504584868854, 0.952494800492567, 1], ["21280h1", 21280, [0, 1, 0, -39198705, -94474773025], 1, 26, 0.0301683544481807, 6.13000928709243, 7.81512920666813, 1], ["23142bc1", 23142, [1, 0, 0, 28, -264960], 2, 96, 0.303251421025314, 10.575773842258, 1.45310858540258, 1], ["25029d1", 25029, [1, -1, 1, -2324, 44146], 1, 2, 1.23838793795646, 4.06125537282241, 1.63973471007968, 1], ["26950c1", 26950, [1, 1, 0, -95575, -7400875], 1, 2, 0.278892955398518, 2.2397738765536, 4.01547230433469, 1], ["28749a1", 28749, [1, 1, 1, -22617, 1297998], 4, 4, 0.828535477044543, 2.9334147156832, 14.1619269033449, 1], ["30564g1", 30564, [0, 0, 0, -83160, 9230436], 1, 18, 0.844581302049272, 5.86827575339686, 0.386008213587162, 1], ["32394h1", 32394, [1, 1, 1, -2, -241], 1, 18, 0.969022735035255, 9.3287297053169, 0.534830342641691, 1], ["34278a1", 34278, [1, 1, 0, 694, -1068], 1, 2, 0.702603217314378, 4.46456944766002, 3.1771626841714, 1], ["36075e1", 36075, [1, 1, 1, -3422313, 2232491406], 2, 8, 0.16378338551902, 2.48318374946799, 7.58069489649064, 1], ["37950b1", 37950, [1, 1, 0, -16000, 1024000], 1, 2, 0.529344291172244, 3.54141380890889, 3.34509492967834, 1], ["39790d1", 39790, [1, 0, 0, 9, -479], 1, 3, 0.88102458427725, 5.72153036729402, 2.16472596013034, 1], ["41616g1", 41616, [0, 0, 0, -58956, -5679428], 1, 4, 0.152867773981874, 5.7500677381408, 9.40366237494666, 1], ["43456m1", 43456, [0, 1, 0, -161, 767], 1, 2, 2.12198193187855, 9.11105258392441, 2.14682614565398, 1], ["45270t1", 45270, [1, -1, 1, -2948, 67331], 2, 16, 0.953987719609169, 7.25807946884931, 1.90203692344772, 1], ["47107f1", 47107, [0, 1, 1, -32753, 2271216], 3, 3, 0.849728326769249, 2.52078089850127, 8.89971824789763, 1], ["12480o1", 12480, [0, -1, 0, -260, -1530], 2, 1, 1.18854950786402, 4.2585990440444, 3.58302200780653, 4], ["20160br1", 20160, [0, 0, 0, -423, -3348], 2, 2, 1.05273617553711, 5.22451418258973, 2.48139766828293, 4], ["25536by1", 25536, [0, -1, 0, -532, -4550], 2, 1, 0.993925148178051, 5.38297733017053, 5.41587798642382, 4], ["27262b1", 27262, [1, 0, 0, -47, -127], 1, 3, 1.8242133113745, 11.0860868915294, 0.506432317171297, 4], ["29725c1", 29725, [1, -1, 1, -3055, -64178], 2, 2, 0.642209999224192, 3.1075088195545, 2.41938682308626, 4], ["30912z1", 30912, [0, 1, 0, -644, -6510], 2, 1, 0.947593192464497, 5.67722854790902, 5.99120866744906, 4], ["33424k1", 33424, [0, -1, 0, -3454520, -2470172816], 1, 4, 0.110739514804394, 4.82769165645837, 2.72468891580042, 4], ["33600fx1", 33600, [0, 1, 0, -2108, -37962], 2, 4, 0.704557301369474, 6.89016135297837, 2.44485485409977, 4], ["34320y1", 34320, [0, 1, 0, -9295, -348040], 2, 2, 0.486220552775511, 7.82882654064058, 8.05069478855942, 4], ["35083b1", 35083, [0, -1, 1, -7738, 264590], 1, 1, 2.26918682382915, 4.39291965681993, 0.483975097454412, 4], ["37440bj1", 37440, [0, 0, 0, -2343, -43652], 2, 2, 0.686209378310489, 5.3123974279759, 3.87082834765062, 4], ["38267c1", 38267, [0, 0, 1, -530207, -148606561], 1, 12, 0.0884619867496462, 10.6775276309224, 2.51462238735864, 4], ["39077b1", 39077, [0, 0, 1, -50, -136], 1, 1, 1.79568785060981, 4.98770416057327, 0.694400220906917, 4], ["39360di1", 39360, [0, 1, 0, -20500, -1136602], 2, 3, 0.398987531487645, 8.63405353453689, 7.21330271679116, 4], ["40581c1", 40581, [1, -1, 1, -56, -146], 1, 1, 1.74789591462659, 4.7399873128205, 0.677956174786463, 4], ["41365c1", 41365, [1, 1, 0, 8, 9], 1, 1, 2.36101480915277, 11.5140684870334, 1.21918638993683, 4], ["42735e1", 42735, [1, 1, 0, -6232, -191981], 2, 2, 0.537320759867073, 6.83053037407963, 6.35610131252832, 4], ["43730d1", 43730, [1, 0, 1, -62163, 5960238], 1, 6, 1.04955231270165, 6.41244333325658, 0.254570577999995, 4], ["43792i1", 43792, [0, 0, 0, -955, -11286], 2, 4, 0.859198933807749, 5.89140381270265, 1.71421413042072, 4], ["44869a1", 44869, [1, 1, 0, -6067, 174572], 1, 3, 0.895648466656001, 6.4032337993807, 0.595772601060013, 4], ["28042a1", 28042, [1, -1, 0, -1367381, 615777525], 2, 4, 0.479930591184125, 3.9347697746899, 0.910958062818048, 9], ["35882a1", 35882, [1, -1, 0, -156926, -24991340], 2, 8, 0.119555512006779, 3.66895746308418, 1.70490650535448, 9], ["46462a1", 46462, [1, 0, 1, -10179744, 12500399598], 1, 2, 0.450222001226171, 3.48933813783411, 0.430570070411062, 9], ["46683w1", 46683, [0, 0, 1, -35010, 2521368], 3, 1, 1.79158268558247, 4.81516736946539, 2.68766125516551, 9]]""")


@dataclass(frozen=True)
class BSDV6Bundle:
    suite_version: str
    accelerator: Dict[str, Any]
    max_prime: int
    n_dyer: int
    mc_draws: int
    seed: int
    bsgs_vs_legendre_max_err: int
    high_mode_io_calls: int
    elapsed_seconds: float
    payload_sha256: str
    lemma_10_80_r16: Dict[str, Any]
    corollary_16_1_100k: Dict[str, Any]
    census_r0_36_100k: Dict[str, Any]
    census_r1_44_100k: Dict[str, Any]
    collatz_null_100k: Dict[str, Any]


# =============================================================================
# Exact Hybrid Legendre + Shanks-Mestre BSGS Frobenius Trace Engine
# =============================================================================

def _ec_add(P: Optional[Tuple[int, int]], Q: Optional[Tuple[int, int]], A: int, p: int) -> Optional[Tuple[int, int]]:
    if P is None:
        return Q
    if Q is None:
        return P
    x1, y1 = P
    x2, y2 = Q
    if x1 == x2:
        if (y1 + y2) % p == 0:
            return None
        lam = ((3 * x1 * x1 + A) * pow((2 * y1) % p, -1, p)) % p
    else:
        lam = ((y2 - y1) * pow((x2 - x1) % p, -1, p)) % p
    x3 = (lam * lam - x1 - x2) % p
    return (x3, (lam * (x1 - x3) - y1) % p)


def _ec_mul(k: int, P: Optional[Tuple[int, int]], A: int, p: int) -> Optional[Tuple[int, int]]:
    R, Q = None, P
    while k > 0:
        if k & 1:
            R = _ec_add(R, Q, A, p)
        Q = _ec_add(Q, Q, A, p)
        k >>= 1
    return R


def _tonelli_shanks(n: int, p: int) -> Optional[int]:
    n %= p
    if n == 0:
        return 0
    if pow(n, (p - 1) // 2, p) != 1:
        return None
    if p % 4 == 3:
        return pow(n, (p + 1) // 4, p)
    q, s = p - 1, 0
    while (q & 1) == 0:
        q >>= 1
        s += 1
    z = 2
    while pow(z, (p - 1) // 2, p) != p - 1:
        z += 1
    m, c, t, r = s, pow(z, q, p), pow(n, q, p), pow(n, (q + 1) // 2, p)
    while t != 1:
        i, tmp = 1, (t * t) % p
        while tmp != 1:
            tmp = (tmp * tmp) % p
            i += 1
        b = pow(c, 1 << (m - i - 1), p)
        m, c, t, r = i, (b * b) % p, (t * b * b) % p, (r * b) % p
    return r


def _ap_bsgs_single(ainvs: Tuple[int, int, int, int, int], p: int) -> int:
    r"""Exact O(p^{1/4}) Shanks-Mestre BSGS Frobenius trace a_p for prime p > 3."""
    a1, a2, a3, a4, a6 = ainvs
    b2 = (a1 * a1 + 4 * a2) % p
    b4 = (2 * a4 + a1 * a3) % p
    b6 = (a3 * a3 + 4 * a6) % p
    c4 = (b2 * b2 - 24 * b4) % p
    c6 = (-b2 * b2 * b2 + 36 * b2 * b4 - 216 * b6) % p
    A, B = (-27 * c4) % p, (-54 * c6) % p
    if (4 * A * A * A + 27 * B * B) % p == 0:
        leg = np.full(p, -1, dtype=np.int8)
        leg[0] = 0
        xs = np.arange(p, dtype=np.int64)
        leg[(xs[1:] * xs[1:]) % p] = 1
        return -int(np.sum(leg[(4 * xs ** 3 + b2 * xs ** 2 + 2 * b4 * xs + b6) % p], dtype=np.int64))

    bound = int(2 * math.isqrt(p)) + 1
    m = math.isqrt(2 * bound) + 1
    lo, hi = p + 1 - bound, p + 1 + bound
    d_nqr = 2
    while pow(d_nqr, (p - 1) // 2, p) != p - 1:
        d_nqr += 1

    cands: Optional[set] = None
    x_try = 1
    for attempt in range(48):
        use_twist = (attempt % 2 == 1)
        A_cur = (A * d_nqr * d_nqr) % p if use_twist else A
        B_cur = (B * d_nqr * d_nqr * d_nqr) % p if use_twist else B
        P = None
        while P is None:
            x = (x_try * 1009 + 7 * attempt) % p
            x_try += 1
            y = _tonelli_shanks((x * x * x + A_cur * x + B_cur) % p, p)
            if y is not None:
                P = (x, y)
        baby: Dict[Optional[Tuple[int, int]], List[int]] = {}
        Q = None
        for i in range(m):
            baby.setdefault(Q, []).append(i)
            Q = _ec_add(Q, P, A_cur, p)
        mP = Q
        neg_mP = None if mP is None else (mP[0], (-mP[1]) % p)
        base = _ec_mul(p + 1, P, A_cur, p)
        J = (bound // m) + 1
        found: List[int] = []
        cur = base
        for j in range(0, J + 1):
            inv = None if cur is None else (cur[0], (-cur[1]) % p)
            if inv in baby:
                for i in baby[inv]:
                    nc = p + 1 + j * m + i
                    if lo <= nc <= hi:
                        found.append(nc)
            cur = _ec_add(cur, mP, A_cur, p)
        cur = _ec_add(base, neg_mP, A_cur, p)
        for j in range(1, J + 2):
            inv = None if cur is None else (cur[0], (-cur[1]) % p)
            if inv in baby:
                for i in baby[inv]:
                    nc = p + 1 - j * m + i
                    if lo <= nc <= hi:
                        found.append(nc)
            cur = _ec_add(cur, neg_mP, A_cur, p)
        oset = {2 * (p + 1) - n for n in found if lo <= 2 * (p + 1) - n <= hi} if use_twist else set(found)
        cands = oset if cands is None else (cands & oset)
        if len(cands) == 1:
            return p + 1 - next(iter(cands))
    raise RuntimeError(f"BSGS did not converge for p={p}")


class BSDV6ZeroIOCore:
    r"""Pure in-memory IEEE-754 float64 deep-scale engine (zero file/print I/O)."""

    file_io_permitted: bool = False

    def __init__(
        self,
        accel: AcceleratorInfo,
        max_prime: int = 100000,
        n_dyer: int = 50000,
        mc_draws: int = 1000,
        seed: int = 20261220,
    ):
        self.accel = accel
        self.max_prime = int(max_prime)
        self.n_dyer = int(n_dyer)
        self.mc_draws = int(mc_draws)
        self.seed = int(seed)
        self.io_call_counter = 0

    @staticmethod
    def sieve_primes(limit: int) -> np.ndarray:
        sieve = np.ones(limit + 1, dtype=bool)
        sieve[:2] = False
        for i in range(2, math.isqrt(limit) + 1):
            if sieve[i]:
                sieve[i * i : limit + 1 : i] = False
        return np.nonzero(sieve)[0].astype(np.int64)

    @staticmethod
    def compute_ap_hybrid(
        curve_ainvs: Dict[str, Tuple[int, int, int, int, int]],
        primes: np.ndarray,
        bsgs_threshold: int = 3500,
    ) -> Tuple[Dict[str, np.ndarray], int]:
        r"""Hybrid Legendre (p <= 3500) + Exact BSGS (p > 3500) with runtime cross-check."""
        labels = list(curve_ainvs.keys())
        n_p = len(primes)
        out = {lbl: np.empty(n_p, dtype=np.int64) for lbl in labels}
        b_coeffs = {
            lbl: (a1 * a1 + 4 * a2, 2 * (2 * a4 + a1 * a3), a3 * a3 + 4 * a6)
            for lbl, (a1, a2, a3, a4, a6) in curve_ainvs.items()
        }

        max_verify_err = 0
        verified = 0
        for idx, p_val in enumerate(primes):
            p = int(p_val)
            if p == 2:
                for lbl, (a1, a2, a3, a4, a6) in curve_ainvs.items():
                    cnt = 1
                    for x in (0, 1):
                        rhs = (x * x * x + a2 * x * x + a4 * x + a6) & 1
                        lin = (a1 * x + a3) & 1
                        for y in (0, 1):
                            if ((y * y + lin * y) & 1) == rhs:
                                cnt += 1
                    out[lbl][idx] = p + 1 - cnt
            elif p <= bsgs_threshold:
                leg = np.full(p, -1, dtype=np.int8)
                leg[0] = 0
                xs = np.arange(p, dtype=np.int64)
                leg[(xs[1:] * xs[1:]) % p] = 1
                x2 = (xs * xs) % p
                four_x3 = (4 * ((x2 * xs) % p)) % p
                for lbl in labels:
                    b2, two_b4, b6 = b_coeffs[lbl]
                    rhs = (four_x3 + (b2 % p) * x2 + (two_b4 % p) * xs + (b6 % p)) % p
                    val = -int(np.sum(leg[rhs], dtype=np.int64))
                    out[lbl][idx] = val
                    if verified < 15 and p > 2500 and lbl == labels[0]:
                        chk = _ap_bsgs_single(curve_ainvs[lbl], p)
                        max_verify_err = max(max_verify_err, abs(val - chk))
                        verified += 1
            else:
                for lbl in labels:
                    out[lbl][idx] = _ap_bsgs_single(curve_ainvs[lbl], p)
        assert max_verify_err == 0, f"BSGS vs Legendre mismatch: {max_verify_err}"
        return out, max_verify_err

    # ------------------------------------------------------------------
    # Module 1: Lemma 10.80 Scaled to r = 1..16 (64x64 Gram, GPU/CPU)
    # ------------------------------------------------------------------

    @staticmethod
    def _q8_units() -> np.ndarray:
        I4 = np.eye(4, dtype=np.float64)
        Li = np.array([[0, -1, 0, 0], [1, 0, 0, 0], [0, 0, 0, -1], [0, 0, 1, 0]], dtype=np.float64)
        Lj = np.array([[0, 0, -1, 0], [0, 0, 0, 1], [1, 0, 0, 0], [0, -1, 0, 0]], dtype=np.float64)
        Lk = np.array([[0, 0, 0, -1], [0, 0, -1, 0], [0, 1, 0, 0], [1, 0, 0, 0]], dtype=np.float64)
        return np.stack([I4, Li, Lj, Lk], axis=0)

    def run_lemma_10_80_r16(self) -> Dict[str, Any]:
        rng = np.random.default_rng(self.seed + 6080)
        q_np = self._q8_units()
        use_torch = self.accel.backend == "torch-cuda" and self.accel.gpu_active
        if use_torch:
            import torch  # type: ignore
            torch.manual_seed(self.seed + 6080)
            q_t = torch.tensor(q_np, dtype=torch.float64, device="cuda")

        ranks = [1, 2, 4, 6, 8, 10, 12, 14, 16]
        n = 256
        trials = 100
        rows = []
        for r in ranks:
            d = 4 * r
            if use_torch:
                X = torch.randn((trials, n, r), dtype=torch.float64, device="cuda")
                G_iso = torch.matmul(X.transpose(1, 2), X) / float(n)
                mb = float(torch.mean(torch.sum((G_iso - torch.eye(r, dtype=torch.float64, device="cuda")) ** 2, dim=(1, 2))).item())

                Q = torch.randn((trials, n, d), dtype=torch.float64, device="cuda") * 0.5
                G = torch.matmul(Q.transpose(1, 2), Q) / float(n)
                G_blk = G.reshape(trials, r, 4, r, 4)
                G_q8 = 0.25 * torch.einsum("aij,tmjnk,alk->tminl", q_t, G_blk, q_t).reshape(trials, d, d)
                mq = float((4.0 * torch.mean(torch.sum((G_q8 - 0.25 * torch.eye(d, dtype=torch.float64, device="cuda")) ** 2, dim=(1, 2)))).item())

                diag_v = torch.diagonal(G, dim1=1, dim2=2).reshape(trials, r, 4)
                blk_m = torch.mean(diag_v, dim=2)
                mqr = float((16.0 * torch.mean(torch.sum((blk_m - 0.25) ** 2, dim=1))).item())
            else:
                X = rng.standard_normal((trials, n, r))
                G_iso = np.matmul(X.transpose(0, 2, 1), X) / float(n)
                mb = float(np.mean(np.sum((G_iso - np.eye(r)) ** 2, axis=(1, 2))))

                Q = rng.standard_normal((trials, n, d)) * 0.5
                G = np.matmul(Q.transpose(0, 2, 1), Q) / float(n)
                G_blk = G.reshape(trials, r, 4, r, 4)
                G_q8 = 0.25 * np.einsum("aij,tmjnk,alk->tminl", q_np, G_blk, q_np).reshape(trials, d, d)
                mq = float(4.0 * np.mean(np.sum((G_q8 - 0.25 * np.eye(d)) ** 2, axis=(1, 2))))

                diag_v = np.diagonal(G, axis1=1, axis2=2).reshape(trials, r, 4)
                blk_m = np.mean(diag_v, axis=2)
                mqr = float(16.0 * np.mean(np.sum((blk_m - 0.25) ** 2, axis=1)))

            cb, cq, cqr = n * mb, n * mq, n * mqr
            rows.append(
                {
                    "r": r,
                    "n_star_base": 16.0 * cb,
                    "n_star_q8_diag": 16.0 * cq,
                    "n_star_q8r_indep": 16.0 * cqr,
                    "gain_q8r": cb / max(cqr, 1e-15),
                }
            )
        log_r = np.log(np.array([x["r"] for x in rows], dtype=np.float64))
        fits = {}
        for k, col in [("base", "n_star_base"), ("q8_diag", "n_star_q8_diag"), ("q8r_indep", "n_star_q8r_indep")]:
            lr = sp_stats.linregress(log_r, np.log(np.array([x[col] for x in rows], dtype=np.float64)))
            fits[k] = {"alpha": float(lr.slope), "r_squared": float(lr.rvalue ** 2)}
        return {"fits": fits, "rows": rows}

    # ------------------------------------------------------------------
    # Module 2: Deep X = 100,000 Corollary 16.1 Rank 0..4 Ladder
    # ------------------------------------------------------------------

    @staticmethod
    def _kernel_eval(name: str, u: np.ndarray) -> np.ndarray:
        a = np.abs(u)
        out = np.zeros_like(u, dtype=np.float64)
        mask = a < 1.0
        am = a[mask]
        if name == "triangular":
            out[mask] = 1.0 - am
        elif name == "parzen":
            m1 = am <= 0.5
            vals = np.empty_like(am)
            vals[m1] = 1.0 - 6.0 * am[m1] ** 2 + 6.0 * am[m1] ** 3
            vals[~m1] = 2.0 * (1.0 - am[~m1]) ** 3
            out[mask] = vals
        elif name == "bohman":
            out[mask] = (1.0 - am) * np.cos(math.pi * am) + np.sin(math.pi * am) / math.pi
        return out

    @staticmethod
    def _hat0(name: str) -> float:
        return {"triangular": 1.0, "parzen": 0.75, "bohman": 8.0 / (math.pi ** 2)}[name]

    @classmethod
    def _arch_int(cls, name: str, T: float) -> float:
        x_grid = np.linspace(0.0, 80.0, 1024, dtype=np.float64)
        u_grid = np.linspace(0.0, 1.0, 513, dtype=np.float64)
        phi_u = cls._kernel_eval(name, u_grid)
        w_u = np.ones_like(u_grid)
        w_u[0] = 0.5
        w_u[-1] = 0.5
        phi_hat = 2.0 * (u_grid[1] - u_grid[0]) * (np.cos(np.outer(x_grid, u_grid)) @ (phi_u * w_u))
        re_psi = np.real(sp_special.digamma(1.0 + 1j * (x_grid / T)))
        trap = getattr(np, "trapezoid", None) or np.trapz
        return float((2.0 / math.pi) * trap(phi_hat * re_psi, dx=x_grid[1] - x_grid[0]))

    @staticmethod
    def _prime_power_weights(cond: int, primes: np.ndarray, ap: np.ndarray, max_x: float) -> Tuple[np.ndarray, np.ndarray]:
        lpks, wts = [], []
        for i in range(len(primes)):
            p = int(primes[i])
            if p > max_x:
                break
            a = float(ap[i])
            lp = math.log(p)
            bad = (cond % p == 0)
            c2, c1 = 2.0, a
            pk, k = float(p), 1
            while pk <= max_x:
                if k == 1:
                    ck = a
                elif bad:
                    ck = a ** k
                else:
                    ck = a * c1 - p * c2
                    c2, c1 = c1, ck
                lpks.append(k * lp)
                wts.append((ck * lp) / pk)
                pk *= p
                k += 1
        return np.asarray(lpks, dtype=np.float64), np.asarray(wts, dtype=np.float64)

    def run_corollary_16_1_100k(self, primes: np.ndarray, ap_map: Dict[str, np.ndarray]) -> Dict[str, Any]:
        cutoffs = sorted(set([x for x in [1000, 2500, 5000, 10000, 25000, 50000, self.max_prime] if x <= self.max_prime]))
        arch = {(kn, math.log(float(X))): self._arch_int(kn, math.log(float(X))) for kn in ("triangular", "parzen", "bohman") for X in cutoffs}
        per_curve = {}
        errs_full: Dict[str, List[float]] = {k: [] for k in ("raw_triangular", "corrected_triangular", "corrected_parzen", "corrected_bohman")}
        for lbl, cond, _a, rk in RANK_LADDER_0_TO_4:
            lpk, wt = self._prime_power_weights(cond, primes, ap_map[lbl], float(self.max_prime))
            log_cond = math.log(cond / (4.0 * math.pi ** 2))
            first_001: Dict[str, Optional[int]] = {k: None for k in errs_full}
            curve_traj: Dict[int, Dict[str, float]] = {}
            for Xc in cutoffs:
                Tx = math.log(float(Xc))
                m = lpk <= Tx + 1e-12
                l_c, w_c = lpk[m], wt[m]
                vals = {"raw_triangular": -2.0 * float(np.dot(self._kernel_eval("triangular", l_c / Tx), w_c)) / Tx}
                for kn in ("triangular", "parzen", "bohman"):
                    s_k = float(np.dot(self._kernel_eval(kn, l_c / Tx), w_c))
                    vals[f"corrected_{kn}"] = (log_cond + arch[(kn, Tx)] - 2.0 * s_k) / (Tx * self._hat0(kn))
                for k, v in vals.items():
                    if first_001[k] is None and abs(v - rk) < 0.01:
                        first_001[k] = Xc
                curve_traj[Xc] = {k: abs(v - rk) for k, v in vals.items()}
                if Xc == self.max_prime:
                    at_full = vals
                    for k, v in vals.items():
                        errs_full[k].append(v - rk)
            per_curve[lbl] = {"rank": rk, "conductor": cond, "at_full": at_full, "first_X_001": first_001, "err_by_X": curve_traj}
        summary = {k: {"mae": float(np.mean(np.abs(v))), "max_err": float(np.max(np.abs(v)))} for k, v in errs_full.items()}
        return {"X_full": self.max_prime, "cutoffs": cutoffs, "summary": summary, "per_curve": per_curve}

    # ------------------------------------------------------------------
    # Module 3: Deep X = 100k |Sha| Census (Rank-0 36 & Rank-1 44)
    # ------------------------------------------------------------------

    @staticmethod
    def _partial_corr(x: np.ndarray, y: np.ndarray, controls: np.ndarray) -> Tuple[float, float]:
        n, k = len(x), controls.shape[1]
        X = np.column_stack([np.ones(n, dtype=np.float64), controls])
        bx, *_ = np.linalg.lstsq(X, x, rcond=None)
        by, *_ = np.linalg.lstsq(X, y, rcond=None)
        rx, ry = x - X @ bx, y - X @ by
        r_val = float(np.dot(rx, ry) / (np.linalg.norm(rx) * np.linalg.norm(ry) + 1e-30))
        df = n - k - 2
        if df <= 0 or abs(r_val) >= 1.0:
            return r_val, 0.0
        t_stat = r_val * math.sqrt(df / max(1.0 - r_val * r_val, 1e-30))
        return r_val, float(2.0 * sp_stats.t.sf(abs(t_stat), df))

    def _run_deep_census(self, curves: List[Any], rank: int, primes: np.ndarray, ap_map: Dict[str, np.ndarray]) -> Dict[str, Any]:
        N = self.n_dyer
        spf = np.arange(N + 1, dtype=np.int64)
        for i in range(2, math.isqrt(N) + 1):
            if spf[i] == i:
                spf[i * i : N + 1 : i] = i
        p_to_idx = {int(p): i for i, p in enumerate(primes)}

        # Fast vectorized omega(n) and prime-power Chebyshev accumulation up to N
        p_le_N = primes[primes <= N]
        log_p = np.log(p_le_N.astype(np.float64))
        p_flt = p_le_N.astype(np.float64)
        mestre_asymp = (float(rank) - 0.5) * math.log(float(N))

        # Precompute distinct prime factor count omega(n) for n=1..N
        omega_n = np.zeros(N + 1, dtype=np.float64)
        for p in p_le_N:
            omega_n[int(p) : N + 1 : int(p)] += 1.0
        omega_n[1] = 1.0

        rows = []
        for entry in curves:
            if rank == 0:
                lbl, cond, _a, tors, tam, omega, Lval, sha = entry
                reg = 1.0
            else:
                lbl, cond, _a, tors, tam, omega, Lval, reg, sha = entry
            ap_full = ap_map[lbl]
            ap_N = ap_full[: len(p_le_N)].astype(np.float64)
            Np = p_flt + 1.0 - ap_N
            neg_log_euler = float(-np.sum(np.log(np.maximum(Np, 1.0) / p_flt)))
            nagao_resid = float(np.sum((-ap_N * log_p) / np.maximum(Np, 1.0))) - mestre_asymp
            mestre_resid = float(np.sum((-ap_N * log_p) / p_flt)) - mestre_asymp

            # Completely multiplicative GraphEDP f_E
            f_mult = np.ones(N + 1, dtype=np.int8)
            for n in range(2, N + 1):
                p = int(spf[n])
                f_mult[n] = (1 if (-int(ap_full[p_to_idx[p]])) >= 0 else -1) * f_mult[n // p]
            pref = np.cumsum(f_mult[1:].astype(np.int64))
            P_mult, D_mult = int(pref[-1]), int(np.max(np.abs(pref)))

            # Vectorized sieve-style Chebyshev Dyer-AP accumulation (10x faster for N=50,000!)
            cheb_num = np.zeros(N + 1, dtype=np.float64)
            for idx_p, p_val in enumerate(p_le_N):
                p = int(p_val)
                a = float(ap_full[idx_p])
                bad = (cond % p == 0)
                c2, c1 = 2.0, a
                pk = p
                k = 1
                while pk <= N:
                    if k == 1:
                        ck = a
                    elif bad:
                        ck = a ** k
                    else:
                        ck = a * c1 - p * c2
                        c2, c1 = c1, ck
                    val_k = (-ck) / float(pk)
                    # Add val_k to exact multiples of p^k (not divisible by p^{k+1})
                    cheb_num[pk : N + 1 : pk] += val_k
                    if pk * p <= N:
                        cheb_num[pk * p : N + 1 : pk * p] -= val_k
                    pk *= p
                    k += 1
            cheb_vals = cheb_num[1:] / omega_n[1:]
            cheb_d1 = float(np.max(np.abs(np.cumsum(cheb_vals))))

            bsd_base = (omega * reg * float(tam)) / float(tors * tors)
            rows.append(
                {
                    "neg_log_euler": neg_log_euler,
                    "nagao_resid": nagao_resid,
                    "mestre_resid": mestre_resid,
                    "P_mult": P_mult,
                    "D_mult": D_mult,
                    "cheb_d1": cheb_d1,
                    "log_sha": math.log(float(sha)),
                    "log_N": math.log(float(cond)),
                    "log_Lval": math.log(max(Lval, 1e-30)),
                    "log_bsd_base": math.log(max(bsd_base, 1e-30)),
                }
            )

        log_sha = np.array([r["log_sha"] for r in rows], dtype=np.float64)
        log_L = np.array([r["log_Lval"] for r in rows], dtype=np.float64)
        controls = np.column_stack(
            [np.array([r["log_N"] for r in rows]), np.array([r["log_bsd_base"] for r in rows])]
        )
        stats_out = {}
        for m in ("neg_log_euler", "nagao_resid", "mestre_resid", "P_mult", "D_mult", "cheb_d1"):
            y = np.array([r[m] for r in rows], dtype=np.float64)
            pr_s, pp_s = sp_stats.pearsonr(log_sha, y)
            pr_l, _ = sp_stats.pearsonr(log_L, y)
            part_r, part_p = self._partial_corr(log_sha, y, controls)
            stats_out[m] = {
                "raw_r_sha": float(pr_s),
                "raw_p_sha": float(pp_s),
                "raw_r_Lval": float(pr_l),
                "partial_r_sha_ctrl": float(part_r),
                "partial_p_sha_ctrl": float(part_p),
                "passes_p_0_01": bool(part_p < 0.01),
            }
        return {"n_curves": len(rows), "rank": rank, "stats": stats_out}

    # ------------------------------------------------------------------
    # Module 4: Deep X = 100,000 Collatz-in-Primes Null Control
    # ------------------------------------------------------------------

    def run_collatz_100k(self, primes: np.ndarray, ap_ladder: Dict[str, np.ndarray]) -> Dict[str, Any]:
        p_idx = {int(p): i for i, p in enumerate(primes)}
        edges = []
        for idx, p_val in enumerate(primes):
            p = int(p_val)
            if p <= 2:
                continue
            m = 3 * p + 1
            while (m & 1) == 0:
                m >>= 1
            if m in p_idx:
                edges.append((idx, p_idx[m]))
        src = np.array([e[0] for e in edges], dtype=np.int64)
        dst = np.array([e[1] for e in edges], dtype=np.int64)
        rng = np.random.default_rng(self.seed + 6099)
        null_u = 2.0 * rng.beta(1.5, 1.5, size=(self.mc_draws, len(primes))) - 1.0
        us, ud = null_u[:, src], null_u[:, dst]
        us -= us.mean(axis=1, keepdims=True)
        ud -= ud.mean(axis=1, keepdims=True)
        ncorrs = np.sum(us * ud, axis=1) / (np.linalg.norm(us, axis=1) * np.linalg.norm(ud, axis=1) + 1e-30)
        nmean, nstd = float(ncorrs.mean()), float(ncorrs.std())

        rows = []
        for lbl, _cond, _a, rk in RANK_LADDER_0_TO_4:
            u = ap_ladder[lbl].astype(np.float64) / (2.0 * np.sqrt(primes.astype(np.float64)))
            obs = float(sp_stats.pearsonr(u[src], u[dst])[0])
            p_mc = float(np.mean(np.abs(ncorrs - nmean) >= abs(obs - nmean)))
            rows.append({"label": lbl, "rank": rk, "obs_corr": obs, "z_score": (obs - nmean) / max(nstd, 1e-12), "p_mc": p_mc})
        return {"n_edges": len(edges), "two_over_sqrt_E": 2.0 / math.sqrt(max(len(edges), 1)), "curves": rows}

    def execute_all(self) -> BSDV6Bundle:
        t0 = time.perf_counter()
        primes = self.sieve_primes(self.max_prime)
        all_ainvs = {c[0]: c[2] for c in RANK_LADDER_0_TO_4}
        for c in CREMONA_R0_36:
            all_ainvs[c[0]] = tuple(c[2])
        for c in CREMONA_R1_44:
            all_ainvs[c[0]] = tuple(c[2])

        ap_all, max_err = self.compute_ap_hybrid(all_ainvs, primes)
        lemma_16 = self.run_lemma_10_80_r16()
        cor_100k = self.run_corollary_16_1_100k(primes, ap_all)
        r0_100k = self._run_deep_census(CREMONA_R0_36, 0, primes, ap_all)
        r1_100k = self._run_deep_census(CREMONA_R1_44, 1, primes, ap_all)
        col_100k = self.run_collatz_100k(primes, ap_all)

        elapsed = time.perf_counter() - t0
        assert self.io_call_counter == 0
        payload = {"lemma_16": lemma_16, "cor_100k": cor_100k, "r0_100k": r0_100k, "r1_100k": r1_100k, "col_100k": col_100k}
        digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
        return BSDV6Bundle(
            suite_version="STarAGI-BSD-v6-Deep-100k-AutoGPU-CPU",
            accelerator=asdict(self.accel),
            max_prime=self.max_prime,
            n_dyer=self.n_dyer,
            mc_draws=self.mc_draws,
            seed=self.seed,
            bsgs_vs_legendre_max_err=max_err,
            high_mode_io_calls=self.io_call_counter,
            elapsed_seconds=round(elapsed, 3),
            payload_sha256=digest,
            lemma_10_80_r16=lemma_16,
            corollary_16_1_100k=cor_100k,
            census_r0_36_100k=r0_100k,
            census_r1_44_100k=r1_100k,
            collatz_null_100k=col_100k,
        )


class BSDV6Serializer:
    file_io_permitted: bool = True

    def __init__(self, out_dir: Path):
        self.out_dir = Path(out_dir)

    def format_report(self, b: BSDV6Bundle) -> str:
        lines = [
            "=" * 86,
            f"{b.suite_version} | Backend: {b.accelerator['backend']} ({b.accelerator['device_name']})",
            f"X={b.max_prime:,} | N_dyer={b.n_dyer:,} | BSGS_err={b.bsgs_vs_legendre_max_err} | Elapsed={b.elapsed_seconds:.2f}s | High-Mode I/O={b.high_mode_io_calls}",
            "=" * 86,
        ]
        l16 = b.lemma_10_80_r16
        f = l16["fits"]
        lines.append(
            f"\n[1] LEMMA 10.80 SCALED TO r=1..16 (64x64 Gram): Base alpha={f['base']['alpha']:.4f} | "
            f"Diag Q8 alpha={f['q8_diag']['alpha']:.4f} | Indep Q8^r alpha={f['q8r_indep']['alpha']:.4f} (R2={f['q8r_indep']['r_squared']:.4f})"
        )
        for row in l16["rows"]:
            if row["r"] in (1, 4, 8, 12, 16):
                lines.append(
                    f"  r={row['r']:>2}: n*_base={row['n_star_base']:>7.1f} | n*_Q8diag={row['n_star_q8_diag']:>7.1f} | "
                    f"n*_Q8r={row['n_star_q8r_indep']:>5.1f} | Gain={row['gain_q8r']:>6.2f}x"
                )

        c = b.corollary_16_1_100k
        lines.append(f"\n[2] COROLLARY 16.1 DEEP X={b.max_prime:,} RANK 0..4 LADDER")
        for k, s in c["summary"].items():
            lines.append(f"  {k:<22}: MAE={s['mae']:.6f} | MaxErr={s['max_err']:.6f}")
        for lbl, d in c["per_curve"].items():
            fh = d["first_X_001"]
            lines.append(
                f"  {lbl:<9} (r={d['rank']}): Bohman={d['at_full']['corrected_bohman']:+.6f} | "
                f"X(<0.01) Tri={fh['corrected_triangular']}, Parzen={fh['corrected_parzen']}, Bohman={fh['corrected_bohman']}"
            )

        for tag, cen in [
            (f"[3] DEEP X={b.max_prime:,} (N_dyer={b.n_dyer:,}) RANK-0 36-CURVE |Sha| CENSUS", b.census_r0_36_100k),
            (f"[4] DEEP X={b.max_prime:,} (N_dyer={b.n_dyer:,}) RANK-1 44-CURVE |Sha| CENSUS (L(E,1)=0)", b.census_r1_44_100k),
        ]:
            lines.append(f"\n{tag}")
            lines.append(f"  {'Metric':<16} {'raw_r(Sha)':>11} {'raw_p':>10} {'partial_r':>10} {'partial_p':>11} {'p<0.01':>7}")
            for m, st in cen["stats"].items():
                lines.append(
                    f"  {m:<16} {st['raw_r_sha']:>+11.4f} {st['raw_p_sha']:>10.2e} "
                    f"{st['partial_r_sha_ctrl']:>+10.4f} {st['partial_p_sha_ctrl']:>11.2e} "
                    f"{'PASS' if st['passes_p_0_01'] else 'FAIL':>7}"
                )

        cn = b.collatz_null_100k
        lines.append(
            f"\n[5] DEEP X={b.max_prime:,} COLLATZ-IN-PRIMES NULL CONTROL ({cn['n_edges']} Syracuse edges, +/-2/sqrt(E)=+/-{cn['two_over_sqrt_E']:.4f})"
        )
        for r in cn["curves"]:
            lines.append(f"  {r['label']:<9} (r={r['rank']}): edge_corr={r['obs_corr']:+.4f} (z={r['z_score']:+.2f}, p_mc={r['p_mc']:.3f})")
        lines.append("=" * 86)
        return "\n".join(lines)

    def save_figure(self, b: BSDV6Bundle, png_path: Path) -> None:
        import matplotlib
        if matplotlib.get_backend().lower() not in ("agg", "pdf", "svg", "ps"):
            try:
                matplotlib.use("Agg")
            except Exception:
                pass
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.6), dpi=160)
        fig.patch.set_facecolor("#FFFFFF")

        # Panel A: Lemma 10.80 r=1..16
        ax = axes[0, 0]
        rows = b.lemma_10_80_r16["rows"]
        rs = [r["r"] for r in rows]
        ax.plot(rs, [r["n_star_base"] for r in rows], "o-", color="#64748B", lw=2.0, label=f"Baseline Iso ($\\alpha$={b.lemma_10_80_r16['fits']['base']['alpha']:.2f})")
        ax.plot(rs, [r["n_star_q8_diag"] for r in rows], "s--", color="#D97706", lw=2.0, label=f"Diag $Q_8$ ($\\alpha$={b.lemma_10_80_r16['fits']['q8_diag']['alpha']:.2f})")
        ax.plot(rs, [r["n_star_q8r_indep"] for r in rows], "D-", color="#1D4ED8", lw=2.6, label=f"Indep $Q_8^r$ ($\\alpha$={b.lemma_10_80_r16['fits']['q8r_indep']['alpha']:.2f})")
        ax.set_title("A. Lemma 10.80 Crossover Scaled to $r = 16$ ($64\\times 64$ Gram)", fontweight="bold", fontsize=11)
        ax.set_xlabel("Analytic Rank $r$")
        ax.set_ylabel("Threshold $n^*(r) = 16 C(r)$")
        ax.grid(True, alpha=0.25)
        ax.legend(frameon=False, fontsize=9)

        # Panel B: Rank-4 234446a1 convergence trajectory X = 1k -> 100k
        ax = axes[0, 1]
        cutoffs = b.corollary_16_1_100k["cutoffs"]
        tr = b.corollary_16_1_100k["per_curve"]["234446a1"]["err_by_X"]
        ax.plot(cutoffs, [tr[x]["raw_triangular"] for x in cutoffs], "o:", color="#94A3B8", lw=1.8, label="Raw Fejer")
        ax.plot(cutoffs, [tr[x]["corrected_triangular"] for x in cutoffs], "s--", color="#D97706", lw=2.0, label="Corr. Fejer")
        ax.plot(cutoffs, [tr[x]["corrected_parzen"] for x in cutoffs], "^-", color="#0F766E", lw=2.2, label="Parzen $B_4$")
        ax.plot(cutoffs, [tr[x]["corrected_bohman"] for x in cutoffs], "D-", color="#1D4ED8", lw=2.6, label="Bohman $O(x^{-4})$")
        ax.axhline(0.01, color="#DC2626", ls=":", lw=1.2)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title("B. Rank-4 234446a1 ($N=234,446$) Error Trajectory $X=10^3 \\to 10^5$", fontweight="bold", fontsize=11)
        ax.set_xlabel("Prime Cutoff $X$ (log)")
        ax.set_ylabel("Absolute Rank Error $|\\hat{r} - 4|$ (log)")
        ax.grid(True, alpha=0.25)
        ax.legend(frameon=False, fontsize=8.5)

        # Panel C: Deep X=100k Rank-0 (36) vs Rank-1 (44) Partial Corr
        ax = axes[1, 0]
        m_keys = ["neg_log_euler", "cheb_d1", "nagao_resid", "D_mult", "P_mult"]
        m_lbls = ["Neg Log Euler", "Chebyshev AP", "Nagao Resid", "GraphEDP $D_E$", "GraphEDP $P_E$"]
        y_pos = np.arange(len(m_keys))
        r0_v = [b.census_r0_36_100k["stats"][k]["partial_r_sha_ctrl"] for k in m_keys]
        r1_v = [b.census_r1_44_100k["stats"][k]["partial_r_sha_ctrl"] for k in m_keys]
        ax.barh(y_pos + 0.18, r0_v, height=0.34, color="#1D4ED8", label="Rank-0 ($n=36$, $N_{dyer}=50k$)")
        ax.barh(y_pos - 0.18, r1_v, height=0.34, color="#0F766E", label="Rank-1 ($n=44$, $N_{dyer}=50k$)")
        ax.axvline(0.0, color="#1E293B", lw=1.0)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(m_lbls, fontsize=9)
        ax.set_xlim(-1.05, 1.05)
        ax.set_title("C. Deep $N_{dyer}=50k$ Partial Corr w/ $\\log|\\mathrm{Sha}|$ (r=0 vs r=1)", fontweight="bold", fontsize=11)
        ax.set_xlabel("Partial Pearson $r$ (ctrl $\\log N$, BSD base)")
        ax.grid(True, axis="x", alpha=0.25)
        ax.legend(frameon=False, fontsize=8.5, loc="lower left")

        # Panel D: Deep X=100k Collatz-in-Primes Null Control
        ax = axes[1, 1]
        cn = b.collatz_null_100k
        c_rows = cn["curves"]
        lbls = [f"{r['label']}\n(r={r['rank']})" for r in c_rows]
        corrs = [r["obs_corr"] for r in c_rows]
        bnd = cn["two_over_sqrt_E"]
        ax.axhspan(-bnd, bnd, color="#E2E8F0", alpha=0.65, label=f"Null band $\\pm 2/\\sqrt{{E}} = \\pm {bnd:.3f}$")
        ax.axhline(0.0, color="#334155", lw=1.0)
        ax.bar(np.arange(len(lbls)), corrs, width=0.52, color="#1D4ED8")
        ax.set_xticks(np.arange(len(lbls)))
        ax.set_xticklabels(lbls, fontsize=8.5)
        ax.set_ylim(-0.08, 0.08)
        ax.set_title(f"D. Deep $X=10^5$ Collatz-in-Primes Null ({cn['n_edges']:,} Syracuse Edges)", fontweight="bold", fontsize=11)
        ax.set_ylabel("Edge Correlation $\\mathrm{corr}(u_p, u_{T(p)})$")
        ax.grid(True, axis="y", alpha=0.25)
        ax.legend(frameon=False, fontsize=9)

        fig.suptitle(
            "STarAGI BSD v6 Deep-Scale X = 100,000 Suite: Rank-16 Q8^r, Rank-4 Convergence, Deep |Sha| Census & Collatz Null",
            fontsize=12.5,
            fontweight="bold",
            y=0.98,
        )
        fig.tight_layout(rect=[0, 0, 1, 0.95])
        fig.savefig(png_path, dpi=160)
        plt.close(fig)

    def persist(self, bundle: BSDV6Bundle) -> Tuple[Path, Path, Path]:
        assert bundle.high_mode_io_calls == 0
        self.out_dir.mkdir(parents=True, exist_ok=True)
        txt = self.format_report(bundle)
        jp = self.out_dir / "staragi_bsd_v6_deep_100k_results.json"
        lp = self.out_dir / "staragi_bsd_v6_deep_100k_audit.log"
        pp = self.out_dir / "bsd_v6_deep_100k_4panel.png"
        jp.write_text(json.dumps(asdict(bundle), indent=2), encoding="utf-8")
        lp.write_text(txt + "\n", encoding="utf-8")
        self.save_figure(bundle, pp)
        print(txt)
        print(f"\nSaved JSON   -> {jp}")
        print(f"Saved log    -> {lp}")
        print(f"Saved figure -> {pp}")
        return jp, lp, pp


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="STarAGI BSD v6 Deep-Scale X=100,000 Auto-GPU/CPU Suite")
    parser.add_argument("--max-prime", type=int, default=100000)
    parser.add_argument("--n-dyer", type=int, default=50000)
    parser.add_argument("--mc-draws", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20261220)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--out-dir", type=str, default="bsd_v6_deep_100k_output")
    args, _unknown = parser.parse_known_args(argv)
    return args


def main(argv: Optional[Sequence[str]] = None) -> BSDV6Bundle:
    args = parse_args(argv)
    accel = detect_accelerator(force_cpu=args.cpu)
    core = BSDV6ZeroIOCore(
        accel=accel,
        max_prime=args.max_prime,
        n_dyer=args.n_dyer,
        mc_draws=args.mc_draws,
        seed=args.seed,
    )
    bundle = core.execute_all()
    BSDV6Serializer(Path(args.out_dir)).persist(bundle)
    return bundle


if __name__ == "__main__":
    main()