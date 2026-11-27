# learnmem — a learning-memory calculator

Given a quantum code and/or a device calibration, `learnmem` tells you whether storing probe states in that (noisy) quantum memory
gives an exponentially growing advantage for learning Pauli channels, how large it is, and how long the memory may idle before the
advantage is lost. It evaluates coded quantum memories exactly where possible and with validated Monte Carlo bounds beyond that.

## Quick start (calculator)

```bash
pip install -e ".[mc,test]"
python -m learnmem device --T1 260 --T2 145 --e2q 0.0019          # storage times: Bell / ideal code / coded (depth 8, 12) / limit
python -m learnmem code --bb "[[24,8]]" --layer --lam 0.3 0.3 0.95 # exact mu, variational lower bound, genie upper bound
python -m learnmem code --bb "[[144,12,12]]" --layer --lam 0.3 0.3 0.95   # IBM gross code: Monte Carlo lower bound
python -m learnmem code --surface 5 --xzzx --threshold bias 0.95  # exact learning threshold along (t, t, 0.95)
```

```python
from learnmem import codes, calculator
tup = codes.random_layer(codes.bb_code('[[144,12,12]]'))      # IBM gross code + one layer of single-qubit Cliffords
print(calculator.evaluate(tup, (0.30, 0.30, 0.95)))            # {'method': 'mc-lower', 'mu_lower': ~0.51, ...}
print(calculator.threshold(codes.xzzx_surface(3), ('bias', 0.95)))   # 0.405  (CSS surface: 0.634, Bell pairs: 0.513)
print(calculator.device_report(260.0, 145.0, e2q=0.0019))
```

| what | how | validity |
|---|---|---|
| `mu` exact | stabilizer-group Walsh–Hadamard transform | r ≤ 22 stabilizer generators, any block length |
| lower bound on `mu` | variational Cauchy–Schwarz bound `G ≥ N²/D`, exact (r ≤ 22) or AIS / TI / parallel tempering (large sparse codes) | MC validated to ~0.001 against exact bounds; reliable for sparse codes up to m ≈ 150, β ≤ 1.5 |
| upper bound on `mu` | genie revealing the X-part of the error | tight (2–3%) for CSS codes under dephasing bias; loose under depolarizing noise |
| thresholds | bisection of exact `mu = 1/2` along depolarizing, `(t, t, λZ)` or device (T2/T1) families | r ≤ 22 |
| storage times | Pauli-twirled T1/T2 idling + encoding overhead per two-qubit layer | phenomenological model, checked against exact circuit-level simulation (median ratio 0.95) |

Known limits (reported, not hidden): near-optimal codes (dense random blocks, deep 2D encoders) have random-energy-model-like
coset landscapes on which local Monte Carlo does not mix; for them use exact evaluation (r ≤ 22) or the analytic / finite-size
results (`window`, `finite_size`). Optimised codes must be re-evaluated on fresh letters (letter overfitting).

## Lower-level modules

Exact evaluation of coded quantum memories for learning Pauli channels with a noisy quantum memory.

The per-logical-qubit factor of syndrome-aware Bell sampling,
`mu_soft = exp(E_sigma ln G_sigma / k)`, with `G_sigma = sum_s A_s(sigma)^2 / q_s`, decides whether the learning advantage
grows exponentially with system size (`mu_soft > 1/2`). This package computes `G_sigma`, `mu_soft`, the converse
quantity `K` and the coset-MLD failure probability exactly, for

* small codes of any structure (`learnmem.exact`, `m + k <= ~24`),
* codes with few stabilizers and any block length (`learnmem.smallr`, `r <= ~22`, `m` in the hundreds),
* full encoder / idle / decoder circuits with gate noise (`learnmem.circuit`, `m <= ~14`),

and provides the rate windows of the achievability theorems (`learnmem.window`), finite-size models for random codes
(`learnmem.finite_size`), encoding-circuit families (`learnmem.circuits_codes`) and a hardware model that turns
T1 / T2 / gate errors into storage-time thresholds (`learnmem.hardware`).

## Install

    pip install -e .            # requires numpy >= 2.0 (bitwise_count), scipy, stim
    pytest -q tests             # validation tests

## Examples

```python
import numpy as np, stim
from learnmem import smallr, window, circuit, hardware

# threshold of a random [[36,18]] stabilizer code under depolarizing memory noise
c = smallr.make(smallr.from_stim_tableau(stim.Tableau.random(36), 18))
c.prepare(c.letters(200), depol_only=True)
print(smallr.threshold(c, smallr.depol))          # ~0.578  (threshold 1/sqrt(3) = 0.5774)

# rate window of the achievability theorem (truncated second moment) for biased noise (0.3, 0.3, 0.95)
(lo, hi), (lo_plain, hi_plain), log2kappa = window.windows(0.3, 0.3, 0.95)

# circuit-level vs phenomenological factor for a depth-12 all-to-all encoder with 0.3% two-qubit gate error
cm = circuit.CircuitMemory(12, 6, 12, seed=0)
print(cm.mu_circuit(0.003, (0.7, 0.7, 0.7))["mu"], cm.mu_pheno(0.003, (0.7, 0.7, 0.7))["mu"])

# storage-time thresholds from coherence times (us)
print(hardware.tau_bell(150.0, 100.0), hardware.tau_limit(150.0, 100.0))
```

## What the modules reproduce

| module | result |
|---|---|
| `exact` | exact P(s, L) by one Walsh-Hadamard transform of length 2^(m+k); checked against brute force (1e-15) |
| `smallr` | bit-packed WHT over the stabilizer group; reproduces the [[32,20,4]] threshold 0.580 and the three-qubit repetition code threshold 0.31 of the converse paper |
| `window` | windows `log2(nu)-1 < R < 2log2(2kappa)-log2(pi1)-1` (plain) and `Phi2-log2(2kappa)-1 < R < H(pi)-1` (truncated) |
| `finite_size` | annealed and finite-m quenched REM thresholds; bracket the exact data for k >= 5 |
| `circuit` | exact circuit-level P(s, L) from fault propagation; matches the i.i.d. calculation at zero gate noise and stim Monte Carlo with gate noise |
| `hardware` | Pauli-twirled idle noise and encoding overhead; Bell, best-frame, coded and limiting storage times |
| `codes` | random, CSS, hypergraph-product, bivariate-bicycle (IBM, incl. gross code), rotated surface / XZZX codes; single-qubit Clifford layers and their optimisation |
| `bounds` | exact variational lower bound and genie upper bound; bracket exact values (tests) |
| `mc` | AIS / thermodynamic integration / parallel tempering estimates of the bound for large sparse codes |
| `calculator` | `evaluate`, `threshold`, `device_report`; command line `python -m learnmem` |

Conventions: Pauli eigenvalues `lam = (lX, lY, lZ)`; letters are uniform over all 4^k logical strings (enumerated exactly
when `4^k <= nsig`, otherwise sampled — enumerate for small k).
