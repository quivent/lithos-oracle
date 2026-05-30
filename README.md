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

## What "certified" means

Because Lithos's evaluation order and implicit-argument attachment are spec-*unresolved*, the oracle does not certify "correct under the canonical semantics" (there isn't one yet). It certifies the well-defined thing:

> **There exists a single evaluation interpretation — (token order) × (prefix parse) × (input→leaf assignment) — under which the body equals the reference on every sampled input.** The oracle reports that witnessing interpretation.

Soundness rests on two facts: **every token must be used** (so a body can't certify for the wrong function by dropping operators), and **one fixed interpretation must hold across all 192 samples** (so a one-sample fluke can't pass). When the spec fixes the semantics, narrow the search to that one interpretation — the machinery is unchanged.

## Result

Run against best-of-N candidate pools:

| Function | Best-of-N consensus | Verdict | Oracle's certified form |
|----------|---------------------|---------|--------------------------|
| `magnitude` | `√ · * *` | **rejected** (no valid interpretation) | `· √` |
| `sqrlen` | `√ · * *` | **rejected** | `·` |
| `negate` | `-` (i.e. `v−v=0`) | **rejected** | `⟲` |
| `rsqrt` | `⅟ √ ·` | *certified* — it parses as `·(√x, ⅟x) = √x/x = 1/√x` | `√ ⅟` |

The lesson: **consensus is unreliable, not uniformly wrong** — for `magnitude`/`sqrlen`/`negate` the top pick is genuinely wrong and the oracle rejects it; for `rsqrt` the consensus pick happens to be a valid form, which the oracle proves by exhibiting the interpretation. Only the oracle tells you which is which. See [RESULTS.md](RESULTS.md).

Multi-input and tree-structured functions certify too: `distance ⇌ - · √`, `fresnel ⇌ · ⟲ + 1 ^ 5`, `reflect ⇌ - * * 2 ·` (leaf − subtree), `mix ⇌ + * -` (an input reused).

## Usage

```bash
python3 oracle.py            # suite (single + multi-input) + an enumeration demo (numpy only)
```

```python
from oracle import select, matches, enumerate_certified
import numpy as np

# samplers return a TUPLE of inputs; ref(*inputs) returns the reference value
mag_ref, mag_s = (lambda v: float(np.linalg.norm(v))), (lambda: (np.random.uniform(-3, 3, 3),))
select(["√ · * *", "· √", "√ ·"], mag_ref, mag_s)
# -> [('· √', 'L→R'), ('√ ·', 'R→L')]            # certified, shortest first

# no model, no GPU: exhaustively enumerate + certify the leaf tier
enumerate_certified(mag_ref, mag_s, ["·","√","⅟","⟲","*","+","-"], max_len=3)
# -> ['· √', '√ ·', '√ · ⟲', '⟲ · √']            # ALL bodies that compute |v|
```

## Two tools, by search-space size

| Search space | Tool | Why |
|---|---|---|
| Leaf math fns (≤ ~5 glyphs) | **`enumerate_certified`** | The space is tiny — enumerate every short body and certify. Exhaustive, deterministic, **no GPU**. Strictly stronger than sampled best-of-N (finds *all* correct forms). |
| Structured / multi-step compositions | model-generate **+ `select`** | Space too big to enumerate; the model proposes, the oracle certifies. This is where a GPU earns its keep. |
| Full `sceneSDF` scenes | generate + render-diff (Tier-3b) | Unbounded domain; pixel-diff against the reference over sampled views. |

The GPU is for the *large* search spaces. For the leaf tier, firing a model to guess what an enumerator hands you in ~0.3 s is the wrong tool.

## Coverage & roadmap

- **Done — single-input.** `magnitude`, `sqrlen`, `rsqrt`, `negate`, `direction` — certified; consensus rejected.
- **Done — multi-input (linear-pipeline).** `distance ⇌ - · √`, `fresnel ⇌ · ⟲ + 1 ^ 5` — certified via interpretation search (start input × per-slot operand source × eval order).
- **Done — exhaustive enumerator** for the leaf tier (no GPU).
- **Next — tree evaluator.** `reflect`, `mix`, `hash` need a compute *tree* (a value reused at two leaves), which the linear-pipeline model can't express — the oracle correctly returns *not certified* rather than a false positive.
- **Tier-3b — pixel render-diff.** Full `sceneSDF` scenes; semi-decidable over sampled views.

## Design guarantees

- **No dependency beyond NumPy.** Pure-CPU, fast, runs anywhere.
- **False-completion guard (OBEP target <2%).** A candidate is certified *only* on a real match. Errors, NaNs, and shape mismatches reject. There is no "looks plausible" path.
- **Deterministic.** Seeded sampling; identical inputs → identical verdicts.

## Provenance

Extracted from the Universe→Lithos port effort on a GH200 (Grace+Hopper). The generation half (grammar-constrained best-of-N on vLLM) saturates the GPU; **this oracle is the selection half that makes that compute pay off.**
