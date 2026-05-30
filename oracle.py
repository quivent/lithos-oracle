#!/usr/bin/env python3
"""
lithos-oracle — a DECIDABLE numerical-equivalence oracle for Lithos compositions.

Grammar-constrained generation makes a candidate *lexically* valid (real Lithos)
for free, but not *correct*. Best-of-N consensus is worse than useless: it picks
the model's confidently-wrong defaults. This oracle is the certifier.

Method (per OBEP — Oracle-Bounded Execution): for a bounded-domain pure function
with a known reference, evaluate the candidate's Lithos body over a sampled input
grid and CERTIFY it only on a real ε-match. The spec's unresolved evaluation-order
question is handled empirically: try both token orders (L→R, R→L) and accept on
ANY exact match. NaN / shape-mismatch / error → reject. Consensus gets no vote.

Coverage: single-input functions (pipeline semantics — fold left, implicit arg =
accumulator — are unambiguous there). Multi-input (fresnel, distance, mix, hash,
reflect, direction) need the general multi-arg evaluator; tracked in README.

API:
    from oracle import matches, select, evaluate
    select(candidates, ref_fn, sampler) -> [(body, eval_order), ...]  # certified, shortest-first
    matches(body, ref_fn, sampler)      -> (bool, "L→R"|"R→L"|None)
CLI:
    python oracle.py            # run the demonstration suite
"""
from __future__ import annotations
import re
import numpy as np

ITOK = re.compile(r"^-?\d+$")
UNARY = {"√", "⅟", "⟲", "∿", "∾", "<", "ln"}
BINARY = {"*", "+", "-", "/", "·", "△", "▽", "^"}


def _unary(op, a):
    return {"√": np.sqrt, "⅟": lambda x: 1.0 / x, "⟲": lambda x: -x,
            "∿": np.sin, "∾": np.cos, "<": np.floor, "ln": np.log}[op](a)


def _dot(a, b):
    a, b = np.atleast_1d(a), np.atleast_1d(b)
    return float(np.dot(a, b))


def _binary(op, a, b):
    if op == "·": return _dot(a, b)
    return {"*": lambda: a * b, "+": lambda: a + b, "-": lambda: a - b,
            "/": lambda: a / b, "△": lambda: np.maximum(a, b),
            "▽": lambda: np.minimum(a, b), "^": lambda: np.power(a, b)}[op]()


def eval_pipeline(tokens, x):
    """Fold left: acc starts at input x; each token transforms acc. A binary op
    takes the next integer literal as its 2nd operand, else the implicit acc."""
    acc, i = x, 0
    while i < len(tokens):
        t = tokens[i]
        if ITOK.match(t):
            acc = float(int(t))                       # bare literal reseeds acc
        elif t in UNARY:
            acc = _unary(t, acc)
        elif t in BINARY:
            if i + 1 < len(tokens) and ITOK.match(tokens[i + 1]):
                acc = _binary(t, acc, float(int(tokens[i + 1]))); i += 1
            else:
                acc = _binary(t, acc, acc)            # implicit arg = accumulator
        else:
            return None                               # composition-ref → out of scope
        i += 1
    return acc


def evaluate(body, x):
    """Yield (is_forward_order, value_or_None) for both token orders."""
    toks = body.split()
    for order in (toks, list(reversed(toks))):
        try:
            with np.errstate(all="ignore"):
                yield order is toks, eval_pipeline(order, np.asarray(x, dtype=float))
        except Exception:
            yield order is toks, None


def matches(body, ref, sampler, n=128, rtol=1e-4, atol=1e-6):
    """Certify body ≡ ref over n sampled inputs, under either eval order."""
    xs = [sampler() for _ in range(n)]
    refs = [np.asarray(ref(x), dtype=float) for x in xs]
    for forward in (True, False):
        ok = True
        for x, r in zip(xs, refs):
            cand = next((v for fwd, v in evaluate(body, x) if fwd == forward), None)
            cand = None if cand is None else np.asarray(cand, dtype=float)
            if cand is None or cand.shape != r.shape \
               or not np.all(np.isfinite(cand)) \
               or not np.allclose(cand, r, rtol=rtol, atol=atol):
                ok = False; break
        if ok:
            return True, ("L→R" if forward else "R→L")
    return False, None


def select(candidates, ref, sampler):
    """Return certified candidates (shortest body first). Occam tie-break."""
    cert = [(b, o) for b in dict.fromkeys(candidates)
            for ok, o in [matches(b, ref, sampler)] if ok]
    cert.sort(key=lambda bo: len(bo[0].split()))
    return cert


# ---- demonstration suite: reference + sampler + candidate pool per function ----
def _vec3(): return np.random.uniform(-3, 3, 3)
def _posx(): return np.array(float(np.random.uniform(0.1, 9.0)))

SUITE = {
    "magnitude": dict(ref=lambda v: float(np.linalg.norm(v)), sampler=_vec3,
                      consensus="√ · * *", pool=["√ · * *", "· √", "√ ·", "· · √"]),
    "sqrlen":    dict(ref=lambda v: float(v @ v), sampler=_vec3,
                      consensus="√ · * *", pool=["√ · * *", "·", "· √", "* ·"]),
    "rsqrt":     dict(ref=lambda x: float(1.0 / np.sqrt(x)), sampler=_posx,
                      consensus="⅟ √ ·", pool=["⅟ √ ·", "√ ⅟", "⅟ √", "√ · ⅟"]),
    "negate":    dict(ref=lambda v: -v, sampler=_vec3,
                      consensus="-", pool=["-", "⟲", "⟲ ⟲", "- -"]),
}


def main():
    np.random.seed(7)
    print("=== lithos-oracle — decidable selection over best-of-N consensus ===\n")
    wins = 0
    for name, f in SUITE.items():
        cert = select(f["pool"], f["ref"], f["sampler"])
        cons_ok, _ = matches(f["consensus"], f["ref"], f["sampler"])
        winner = cert[0] if cert else None
        verdict = "OVERTURNS consensus" if (winner and not cons_ok) else \
                  ("agrees w/ consensus" if cons_ok else "consensus fails")
        wins += bool(winner)
        print(f"{name:10} consensus '{f['consensus']}' -> "
              f"{'CERTIFIED' if cons_ok else 'REJECTED'}")
        print(f"           oracle -> {('  '+winner[0]+'  ['+winner[1]+']') if winner else '(none)'}"
              f"   [{verdict}]")
        print(f"           certified: {[b for b, _ in cert]}\n")
    print(f"=== {wins}/{len(SUITE)} certified by a decidable oracle ===")


if __name__ == "__main__":
    main()
