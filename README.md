# lithos-oracle

**A decidable numerical-equivalence oracle for [Lithos](https://en.wikipedia.org/wiki/Signed_distance_function) compositions — the certifier that turns a pile of generated candidates into one verified-correct port.**

## The problem it solves

When porting symbolic/JS math to Lithos (a 24-primitive glyph language that compiles to native/GPU), you can generate candidate compositions with a local model under **grammar-constrained decoding**. That buys you *lexical* validity for free — every output is real Lithos drawn from the primitive alphabet, no contamination. It does **not** buy you correctness:

- **Best-of-N consensus is actively misleading.** Across 96 samples/function, the most-agreed candidate is usually the model's *confident default*, not the right answer. Measured example: `rsqrt` had a 78/96 consensus on `⅟ √ ·` — which is **wrong** (`1/x`, not `1/√x`).
- **The spec's evaluation order is unresolved.** `√ ·` vs `· √` — both appear in working programs; the spec itself flags the ambiguity as open.

You cannot vote your way to correctness. You need an **oracle**.

## The method (OBEP)

Per the *Oracle-Bounded Execution Protocol* — agent reliability is bounded by the **decidability class** of its verification oracles. For a **bounded-domain pure function** with a known reference, equivalence is **decidable**:

1. Sample the input domain (random grid, N points).
2. Evaluate the candidate's Lithos body numerically over the grid.
3. Evaluate the reference over the same grid.
4. **Certify only on an ε-match.** NaN / shape-mismatch / error → reject.

The unresolved evaluation-order question is handled **empirically**: try both token orders (L→R and R→L) and accept on *any* exact match. The oracle thus *resolves the spec ambiguity per function* instead of waiting on a spec decision.

## Result

Run against best-of-N candidate pools, the oracle **overturns consensus 4/4**:

| Function | Best-of-N consensus | Oracle verdict | Certified |
|----------|---------------------|----------------|-----------|
| `magnitude` | `√ · * *` | **REJECTED** | `· √` |
| `sqrlen` | `√ · * *` | **REJECTED** | `·` |
| `rsqrt` | `⅟ √ ·` *(78/96 consensus)* | **REJECTED** | `√ ⅟` |
| `negate` | `-` | **REJECTED** | `⟲` |

A decidable oracle discarded the model's confident-but-wrong picks — including the 78/96-consensus `rsqrt` — and certified the correct Lithos. See [RESULTS.md](RESULTS.md).

## Usage

```bash
python3 oracle.py            # run the demonstration suite (numpy only)
```

```python
from oracle import select, matches, evaluate
import numpy as np

# certify candidates for magnitude(v) = sqrt(dot(v, v))
ref     = lambda v: float(np.linalg.norm(v))
sampler = lambda: np.random.uniform(-3, 3, 3)
select(["√ · * *", "· √", "√ ·"], ref, sampler)
# -> [('· √', 'L→R'), ('√ ·', 'R→L')]   # certified, shortest first
```

## Coverage & roadmap

- **Now — single-input functions.** Pipeline semantics (fold left; implicit arg = accumulator) are unambiguous for one input. Covers `magnitude`, `sqrlen`, `rsqrt`, `negate`, and similar.
- **Next — multi-input functions.** `fresnel`, `distance`, `mix`, `hash`, `reflect`, `direction` need the general multi-arg evaluator (named inputs, operand permutation search).
- **Tier-3b — pixel render-diff.** For full `sceneSDF` scenes (unbounded camera/time domain), compile→render headless→pixel-diff against the reference frame; semi-decidable over sampled views.

## Design guarantees

- **No dependency beyond NumPy.** Pure-CPU, fast, runs anywhere.
- **False-completion guard (OBEP target <2%).** A candidate is certified *only* on a real match. Errors, NaNs, and shape mismatches reject. There is no "looks plausible" path.
- **Deterministic.** Seeded sampling; identical inputs → identical verdicts.

## Provenance

Extracted from the Universe→Lithos port effort on a GH200 (Grace+Hopper). The generation half (grammar-constrained best-of-N on vLLM) saturates the GPU; **this oracle is the selection half that makes that compute pay off.**
