#!/usr/bin/env python3
"""
climb.py — extend the Lithos→CUDA→Hopper loop to the next stdlib rung, adding the
ops those functions need (floor `<`, max `△`, min `▽`). Same discipline end to end:
enumerate the body (no GPU) → oracle-certify → rank-aware CUDA → nvcc → run on the
Hopper → verify vs an independent NumPy reference.

  fract(x)   = x - floor(x)        # forces floor + value-reuse (x used twice)
  clamp01(x) = min(max(x,0),1)     # forces max/min with constants
fract is the function under the universe's highest-census shaders (hash/noise/fbm).
"""
import sys, subprocess, pathlib
from itertools import product
import numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]))
from oracle import matches, _parses, _n_open, _eval_tree, run_plan, _n_slots, _consistent
import re
ITOK = re.compile(r"^-?\d+$")
NAMES = ["a", "b", "t"]
GPUDIR = pathlib.Path(__file__).resolve().parent
N = 100000

PRELUDE = r"""
#include <cstdio>
#include <cmath>
#include <cuda_runtime.h>
__device__ __forceinline__ float dot3(float3 a,float3 b){return a.x*b.x+a.y*b.y+a.z*b.z;}
"""

def cun(op, e, r):
    if op == "√": return (f"sqrtf({e})"), r
    if op == "⅟": return (f"(1.0f/({e}))"), r
    if op == "⟲": return (f"(-({e}))"), r
    if op == "<": return (f"floorf({e})"), r        # NEW: floor
    raise ValueError(op)

def cbin(op, ae, ar, be, br):
    if op == "·": return (f"dot3({ae},{be})" if ar == 3 else f"({ae}*{be})"), 1
    if op == "^": return f"powf({ae},{be})", 1
    if op == "△": return f"fmaxf({ae},{be})", max(ar, br)   # NEW: max
    if op == "▽": return f"fminf({ae},{be})", max(ar, br)   # NEW: min
    return f"({ae} {op} {be})", 1                            # scalar +-*/

def witness(body, ref, sampler, n=160):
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

def pipe_cuda(toks, start, srcs, iranks):
    e, r = NAMES[start], iranks[start]; si = 0; i = 0
    while i < len(toks):
        t = toks[i]
        if ITOK.match(t): e, r = f"{t}.0f", 1
        elif t in ("√", "⅟", "⟲", "<"): e, r = cun(t, e, r)
        else:
            if i + 1 < len(toks) and ITOK.match(toks[i + 1]): oe, orr = f"{toks[i+1]}.0f", 1; i += 1
            else:
                s = srcs[si]; si += 1
                oe, orr = (e, r) if s == "acc" else (NAMES[s], iranks[s])
            e, r = cbin(t, e, r, oe, orr)
        i += 1
    return e, r

def tree_cuda(node, asg, ctr, iranks):
    if node[0] == "const": return f"{node[1]}f", 1
    if node[0] == "open":
        idx = asg[ctr[0]]; ctr[0] += 1; return NAMES[idx], iranks[idx]
    if node[0] == "u":
        e, r = tree_cuda(node[2], asg, ctr, iranks); return cun(node[1], e, r)
    ae, ar = tree_cuda(node[2], asg, ctr, iranks); be, br = tree_cuda(node[3], asg, ctr, iranks)
    return cbin(node[1], ae, ar, be, br)

def find_body(ref, sampler, alpha, maxlen):
    for L in range(1, maxlen + 1):
        for c in product(alpha, repeat=L):
            b = " ".join(c)
            if matches(b, ref, sampler, n=4)[0] and matches(b, ref, sampler, n=192)[0]:
                return b
    return None

def run(name, ref, sampler, alpha, maxlen):
    np.random.seed(7)
    body = find_body(ref, sampler, alpha, maxlen)
    if not body: return name, None, "no body found"
    w = witness(body, ref, sampler)
    expr, _ = pipe_cuda(w[1], w[2], w[3], [1]) if w[0] == "pipeline" else tree_cuda(w[1], w[2], [0], [1])
    cu = PRELUDE + f"""
__global__ void K(const float* a_, float* out, int n){{
  int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n){{ float a=a_[i]; out[i]={expr}; }} }}
int main(int c,char**v){{ int n={N}; float* ha=(float*)malloc(n*4); FILE*f=fopen(v[1],"rb");
  fread(ha,4,n,f); fclose(f); float*da,*dout; cudaMalloc(&da,n*4); cudaMalloc(&dout,n*4);
  cudaMemcpy(da,ha,n*4,cudaMemcpyHostToDevice); K<<<(n+255)/256,256>>>(da,dout,n); cudaDeviceSynchronize();
  float*ho=(float*)malloc(n*4); cudaMemcpy(ho,dout,n*4,cudaMemcpyDeviceToHost);
  FILE*g=fopen(v[2],"wb"); fwrite(ho,4,n,g); fclose(g); return 0; }}"""
    cup = GPUDIR / f"{name}.cu"; binp = GPUDIR / name; cup.write_text(cu)
    r = subprocess.run(["nvcc", "-arch=sm_90", str(cup), "-o", str(binp)], capture_output=True, text=True)
    if r.returncode != 0: return name, body, "nvcc: " + r.stderr.strip().splitlines()[-1][:70]
    np.random.seed(321)
    xs = np.array([sampler()[0] for _ in range(N)], np.float32)
    inf = GPUDIR / f"{name}.in"; outf = GPUDIR / f"{name}.out"
    inf.write_bytes(xs.tobytes()); subprocess.run([str(binp), str(inf), str(outf)], check=True)
    gpu = np.frombuffer(outf.read_bytes(), np.float32)
    cpu = np.array([np.asarray(ref(x), np.float32) for x in xs], np.float32)
    ok = np.allclose(gpu, cpu, rtol=1e-3, atol=1e-4)
    return name, f"{name} ⇌ {body}  →  {expr}", f"max abs err {np.max(np.abs(gpu-cpu)):.2e} {'PASS' if ok else 'FAIL'}"

def sx(lo, hi): return lambda: (np.float32(np.random.uniform(lo, hi)),)
CASES = [
    ("fract",   lambda a: np.float32(a - np.floor(a)),       sx(-5, 5), ["-", "<"],            2),
    ("clamp01", lambda a: np.float32(np.clip(a, 0, 1)),      sx(-2, 2), ["△", "▽", "0", "1"],  4),
]
print("next rung: enumerate → certify → CUDA(new ops) → Hopper\n")
allok = True
for name, ref, samp, alpha, ml in CASES:
    nm, form, msg = run(name, ref, samp, alpha, ml)
    allok &= "PASS" in (msg or "")
    print(f"  {nm:9} {form or '(none)'}")
    print(f"  {'':9} {msg}\n")
print("PASS — new functions + ops verified on the Hopper" if allok else "see above")
