#!/usr/bin/env python3
"""
lithos-oracle — a DECIDABLE numerical-equivalence oracle for Lithos compositions.

Grammar-constrained generation makes a candidate *lexically* valid for free, but
not *correct*; best-of-N consensus picks the model's confident-but-wrong defaults.
This oracle is the certifier: for a bounded-domain pure function with a known
reference, evaluate the candidate's Lithos body over a sampled input grid and
CERTIFY only on a real ε-match.

Two unresolved-spec problems are handled by INTERPRETATION SEARCH — enumerate the
finite interpretation space and accept on any consistent match:
  • evaluation order   → try token order L→R and R→L
  • implicit operands  → each implicit binary operand may be any input or the acc
  • multi-input        → the accumulator may start at any input
False-completion guard (OBEP target <2%): a single interpretation must hold across
ALL n samples. A spurious one-sample match cannot survive 128 random samples.

Two tools:
  matches/select  — certify / pick among a candidate set (any arity)
  enumerate_certified — exhaustively enumerate short bodies (no GPU needed) for
                        the leaf tier, where the search space is tiny

API:
    matches(body, ref, sampler) -> (bool, "L→R"|"R→L"|None)
    select(cands, ref, sampler) -> [(body, order), ...]      # certified, shortest first
    enumerate_certified(ref, sampler, alphabet, max_len) -> [body, ...]
  `sampler()` returns a tuple of input arrays; `ref(*inputs)` returns the reference.
CLI:
    python oracle.py            # suite (single + multi-input) + an enumeration demo
"""
from __future__ import annotations
import re
from itertools import product
import numpy as np

ITOK = re.compile(r"^-?\d+$")
UNARY = {"√", "⅟", "⟲", "∿", "∾", "<", "ln"}
BINARY = {"*", "+", "-", "/", "·", "△", "▽", "^"}


def _unary(op, a):
    return {"√": np.sqrt, "⅟": lambda x: 1.0 / x, "⟲": lambda x: -x,
            "∿": np.sin, "∾": np.cos, "<": np.floor, "ln": np.log}[op](a)


def _dot(a, b):
    a, b = np.atleast_1d(a), np.atleast_1d(b)
    if a.shape != b.shape:
        raise ValueError("dot shape")
    return float(np.dot(a, b))


def _binary(op, a, b):
    if op == "·": return _dot(a, b)
    return {"*": lambda: a * b, "+": lambda: a + b, "-": lambda: a - b,
            "/": lambda: a / b, "△": lambda: np.maximum(a, b),
            "▽": lambda: np.minimum(a, b), "^": lambda: np.power(a, b)}[op]()


def _n_slots(tokens):
    """Count implicit binary operands (binary ops with no following integer)."""
    n, i = 0, 0
    while i < len(tokens):
        if tokens[i] in BINARY:
            if i + 1 < len(tokens) and ITOK.match(tokens[i + 1]):
                i += 1
            else:
                n += 1
        i += 1
    return n


def run_plan(tokens, inputs, start, sources):
    """Fold left under one fully-determined interpretation. `start` indexes the
    starting input; `sources[k]` is the source of the k-th implicit operand,
    either 'acc' or an input index."""
    acc, i, si = inputs[start], 0, 0
    while i < len(tokens):
        t = tokens[i]
        if ITOK.match(t):
            acc = float(int(t))
        elif t in UNARY:
            acc = _unary(t, acc)
        elif t in BINARY:
            if i + 1 < len(tokens) and ITOK.match(tokens[i + 1]):
                acc = _binary(t, acc, float(int(tokens[i + 1]))); i += 1
            else:
                src = sources[si]; si += 1
                acc = _binary(t, acc, acc if src == "acc" else inputs[src])
        else:
            return None                       # composition-ref → out of scope
        i += 1
    return acc


def _parses(tokens, cap=400):
    """All complete prefix parses of `tokens`. Any operand may be an implicit
    input ('open') — including the first — which is what lets a leaf appear
    beside a complex subtree (e.g. d − 2·dot(d,n)·n). Trees use ('open',) leaves."""
    def parse(pos):
        outs = [(("open",), pos)]                 # implicit input — consume nothing
        if pos < len(tokens):
            t = tokens[pos]
            if ITOK.match(t):
                outs.append((("const", float(int(t))), pos + 1))
            elif t in UNARY:
                outs += [(("u", t, c), p) for c, p in parse(pos + 1)]
            elif t in BINARY:
                outs += [(("b", t, a, b), pb)
                         for a, pa in parse(pos + 1) for b, pb in parse(pa)]
        return outs
    seen, res = set(), []
    for tree, p in parse(0):
        if p == len(tokens) and repr(tree) not in seen:
            seen.add(repr(tree)); res.append(tree)
            if len(res) >= cap:
                break
    return res


def _n_open(node):
    if node[0] == "open": return 1
    if node[0] == "u":    return _n_open(node[2])
    if node[0] == "b":    return _n_open(node[2]) + _n_open(node[3])
    return 0


def _eval_tree(node, inputs, assign, ctr):
    if node[0] == "const": return node[1]
    if node[0] == "open":
        v = inputs[assign[ctr[0]]]; ctr[0] += 1; return v
    if node[0] == "u": return _unary(node[1], _eval_tree(node[2], inputs, assign, ctr))
    return _binary(node[1], _eval_tree(node[2], inputs, assign, ctr),
                   _eval_tree(node[3], inputs, assign, ctr))


def _consistent(evalfn, samples, refs, rtol, atol):
    """True iff one fixed interpretation (evalfn) matches the reference on every
    sample — the false-completion guard. A one-sample fluke can't survive all n."""
    for s, r in zip(samples, refs):
        try:
            with np.errstate(all="ignore"):
                v = evalfn(s)
        except Exception:
            return False
        if v is None:
            return False
        v = np.asarray(v, dtype=float)
        if v.shape != r.shape or not np.all(np.isfinite(v)) \
           or not np.allclose(v, r, rtol=rtol, atol=atol):
            return False
    return True


def matches(body, ref, sampler, n=128, rtol=1e-4, atol=1e-6, plan_cap=20000):
    """Certify body ≡ ref under SOME single interpretation that holds for all n
    samples. Tries the linear-pipeline model first, then the prefix-tree model
    (which expresses value reuse / leaf-beside-subtree that a pipeline cannot)."""
    samples = [sampler() for _ in range(n)]
    refs = [np.asarray(ref(*s), dtype=float) for s in samples]
    nin = len(samples[0])
    base = body.split()
    src_choices = ["acc"] + list(range(nin))

    # 1) linear pipeline: start input × per-implicit-slot operand source × order
    for toks in (base, list(reversed(base))):
        nslots = _n_slots(toks)
        if nin * len(src_choices) ** nslots <= plan_cap:
            for start in range(nin):
                for srcs in product(src_choices, repeat=nslots):
                    if _consistent(lambda s, t=toks, st=start, sr=srcs: run_plan(t, s, st, sr),
                                   samples, refs, rtol, atol):
                        return True, ("L→R" if toks is base else "R→L")

    # 2) prefix tree: any operand may be an implicit input (assigned per slot)
    for toks in (base, list(reversed(base))):
        if len(toks) > 7:
            continue
        for tree in _parses(toks):
            nopen = _n_open(tree)
            if nopen > 6 or nin ** nopen > plan_cap:
                continue
            for assign in product(range(nin), repeat=nopen):
                if _consistent(lambda s, tr=tree, a=assign: _eval_tree(tr, s, a, [0]),
                               samples, refs, rtol, atol):
                    return True, ("tree L→R" if toks is base else "tree R→L")
    return False, None


def select(candidates, ref, sampler):
    cert = [(b, o) for b in dict.fromkeys(candidates)
            for ok, o in [matches(b, ref, sampler)] if ok]
    cert.sort(key=lambda bo: len(bo[0].split()))
    return cert


def enumerate_certified(ref, sampler, alphabet, max_len=4):
    """Exhaustively enumerate bodies up to max_len and certify — no model, no GPU.
    Cheap-filter on few samples, then confirm survivors on a large grid."""
    out = []
    for L in range(1, max_len + 1):
        for combo in product(alphabet, repeat=L):
            body = " ".join(combo)
            if matches(body, ref, sampler, n=6)[0] and \
               matches(body, ref, sampler, n=192)[0]:
                out.append(body)
    return sorted(set(out), key=lambda b: (len(b.split()), b))


# ----------------------------- demonstration ------------------------------
def _v():  return (np.random.uniform(-3, 3, 3),)
def _vv(): return (np.random.uniform(-3, 3, 3), np.random.uniform(-3, 3, 3))
def _x():  return (np.array(float(np.random.uniform(0.1, 9.0))),)

SINGLE = {
    "magnitude": dict(ref=lambda v: float(np.linalg.norm(v)), s=_v,
                      consensus="√ · * *", pool=["√ · * *", "· √", "√ ·"]),
    "sqrlen":    dict(ref=lambda v: float(v @ v), s=_v,
                      consensus="√ · * *", pool=["√ · * *", "·", "· √"]),
    "rsqrt":     dict(ref=lambda x: float(1/np.sqrt(x)), s=_x,
                      consensus="⅟ √ ·", pool=["⅟ √ ·", "√ ⅟", "⅟ √"]),
    "negate":    dict(ref=lambda v: -v, s=_v,
                      consensus="-", pool=["-", "⟲"]),
    "direction": dict(ref=lambda v: v/np.linalg.norm(v), s=_v,
                      consensus="* ⅟ √ ·", pool=["* ⅟ √ ·", "· √ ⅟ *", "√ ⅟ *"]),
}
def _vvv(): return (np.random.uniform(-3, 3, 3), np.random.uniform(-3, 3, 3),
                    np.random.uniform(-3, 3, 3))

MULTI = {
    "distance": dict(ref=lambda a, b: float(np.linalg.norm(a-b)), s=_vv,
                     pool=["- · √", "· - √", "√ · -"]),
    "fresnel":  dict(ref=lambda n, v: float((1-np.dot(n, v))**5), s=_vv,
                     pool=["· ⟲ + 1 ^ 5", "· - 1 ^ 5", "^ 5 + 1 ⟲ ·"]),
    "reflect":  dict(ref=lambda d, n: d - 2*np.dot(d, n)*n, s=_vv,   # tree (leaf − subtree)
                     pool=["- * * 2 ·", "· * 2 * -", "· 2 * * -"]),
    "mix":      dict(ref=lambda a, b, t: a + (b-a)*t, s=_vvv,        # tree (a reused)
                     pool=["+ * -", "* - +", "+ - *"]),
}


def main():
    np.random.seed(7)
    print("=== single-input (incl. 'direction' — needs the multi-operand search) ===")
    for name, f in SINGLE.items():
        cert = select(f["pool"], f["ref"], f["s"])
        cons = matches(f["consensus"], f["ref"], f["s"])[0]
        w = cert[0] if cert else None
        print(f"  {name:10} consensus '{f['consensus']}' -> {'CERT' if cons else 'REJECT'}"
              f"   oracle -> {w[0]+' ['+w[1]+']' if w else '(none)'}")

    print("\n=== multi-input ===")
    for name, f in MULTI.items():
        cert = select(f["pool"], f["ref"], f["s"])
        w = cert[0] if cert else None
        note = "" if w else "  (beyond linear-pipeline — needs tree evaluator, next)"
        print(f"  {name:9} certified -> {w[0]+' ['+w[1]+']' if w else '(none)'}{note}")

    print("\n=== enumeration (leaf tier, NO GPU): all certified bodies ≤ len 3 ===")
    alpha = ["·", "√", "⅟", "⟲", "*", "+", "-"]
    for name, ref, s in [("magnitude", lambda v: float(np.linalg.norm(v)), _v),
                         ("rsqrt", lambda x: float(1/np.sqrt(x)), _x)]:
        np.random.seed(7)
        hits = enumerate_certified(ref, s, alpha, max_len=3)
        print(f"  {name:10} -> {hits}")


if __name__ == "__main__":
    main()
