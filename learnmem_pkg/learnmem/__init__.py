"""learnmem: exact evaluation of coded quantum memories for learning Pauli channels.

Modules
  exact          exact joint distribution P(syndrome, logical) for small codes (m + k <= ~24); K, mu_soft, coset-MLD failure
  smallr         exact letter factors for codes with few stabilizers (r <= ~22) and any block length; thresholds
  window         rate windows of the achievability theorems (plain and truncated second moment)
  finite_size    annealed / finite-m REM models for random stabilizer codes
  circuit        exact circuit-level evaluation (encoder -> idle -> decoder with gate noise), m <= ~14
  circuits_codes encoding circuits: 1D brickwork, all-to-all random pairs, 2D grid; code extraction
  hardware       storage-time thresholds from T1/T2/gate errors (Bell, best frame, coded memories, limit)
  codes          code constructions: random, CSS, hypergraph product, bivariate bicycle (IBM), surface/XZZX, 1q-Clifford layers
  bounds         rigorous bounds on G_sigma: variational Cauchy-Schwarz (lower) and genie (upper), exact for r <= ~22
  mc             Monte Carlo free-energy estimators (AIS / TI / parallel tempering) of the bounds for large sparse codes (numba)
  calculator     high-level API: evaluate(code, lam), threshold(code, family), device_report(T1, T2, e2q); CLI: python -m learnmem
"""
__version__ = "0.2.0"
