#!/usr/bin/env python3
"""Soundness audit of multi-input certifications: extract the witnessing
interpretation, render it with named inputs, and re-verify on fresh samples.
The worry: short bodies (distance, reflect) need value reuse (a−b used twice)
that a tree of independent leaves can't express — so a 'certification' there
could be a false positive. This finds out."""
import sys
from itertools import product
import numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))
from oracle import (MULTI, select, _parses, _n_open, _eval_tree,
                    run_plan, _n_slots, _consistent)

NAMES = ["a", "b", "t"]
OP = {"·": "dot", "√": "sqrt", "⅟": "recip", "⟲": "neg", "*": "*", "+": "+",
      "-": "-", "/": "/", "^": "pow", "△": "max", "▽": "min"}

def render(node, assign, ctr):
    if node[0] == "const": return str(node[1])
    if node[0] == "open":
        nm = NAMES[assign[ctr[0]]]; ctr[0] += 1; return nm
    if node[0] == "u":
        o = OP[node[1]]; inner = render(node[2], assign, ctr)
        return f"{o}({inner})" if o.isalpha() else f"({o} {inner})"
    o = OP[node[1]]; a = render(node[2], assign, ctr); b = render(node[3], assign, ctr)
    return f"dot({a}, {b})" if node[1] == "·" else f"({a} {o} {b})"

def witness(body, ref, sampler, n=128):
    S = [sampler() for _ in range(n)]; R = [np.asarray(ref(*s), float) for s in S]
    nin = len(S[0]); base = body.split(); src = ["acc"] + list(range(nin))
    for toks in (base, list(reversed(base))):
        ns = _n_slots(toks)
        if nin * len(src) ** ns <= 20000:
            for st in range(nin):
                for sr in product(src, repeat=ns):
                    if _consistent(lambda s, t=toks, a=st, b=sr: run_plan(t, s, a, b), S, R, 1e-4, 1e-6):
                        return ("pipeline", toks, st, sr)
    for toks in (base, list(reversed(base))):
        if len(toks) > 7: continue
        for tree in _parses(toks):
            no = _n_open(tree)
            if no > 6 or nin ** no > 20000: continue
            for asg in product(range(nin), repeat=no):
                if _consistent(lambda s, tr=tree, a=asg: _eval_tree(tr, s, a, [0]), S, R, 1e-4, 1e-6):
                    return ("tree", tree, asg, toks)
    return None

print("=== multi-input soundness audit ===\n")
for name, f in MULTI.items():
    np.random.seed(7)
    cert = select(f["pool"], f["ref"], f["s"])
    if not cert:
        print(f"{name:9} certified NONE"); continue
    body = cert[0][0]
    np.random.seed(7)
    w = witness(body, f["ref"], f["s"])
    # independent re-verify on 512 FRESH samples (new seed) under the SAME interpretation
    np.random.seed(20260530)
    S = [f["s"]() for _ in range(512)]; R = [np.asarray(f["ref"](*s), float) for s in S]
    if w and w[0] == "tree":
        _, tree, asg, _ = w
        ok = _consistent(lambda s: _eval_tree(tree, s, asg, [0]), S, R, 1e-4, 1e-6)
        expr = render(tree, asg, [0])
    elif w and w[0] == "pipeline":
        _, toks, st, sr = w
        ok = _consistent(lambda s: run_plan(toks, s, st, sr), S, R, 1e-4, 1e-6)
        expr = f"pipeline({' '.join(toks)}, start={NAMES[st]}, src={sr})"
    else:
        ok, expr = False, "(no witness)"
    print(f"{name:9} body '{body}'  [{w[0] if w else '—'}]")
    print(f"          witnessed expr: {expr}")
    print(f"          re-verify 512 fresh samples: {'PASS — genuinely equals ref' if ok else 'FAIL — FALSE POSITIVE'}\n")
