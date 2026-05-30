#!/usr/bin/env python3
"""
walk.py — walk the smooth SDF/post primitives of the rendering path, each ported to
Lithos, certified against its real reference (float64), and verified on the GH200
(float32). Plus one COMPOSED scene fragment (sphere ∪ plane) to show the primitives
assemble — which is how actual wonders are built. No noise; everything here has an
implementation-independent value, so it verifies pointwise end to end.

Inputs are written explicitly by name in the prefix body (p,n vec3; r,h,k,a,b,x
scalar) — a faithful Lithos composition with the binding made explicit rather than
left to the witness, for an unambiguous, reliable port.
"""
import subprocess, pathlib, re
import numpy as np
GPUDIR = pathlib.Path(__file__).resolve().parent
N = 100000
ARITY = {'+':2,'-':2,'*':2,'/':2,'^':2,'△':2,'▽':2,'·':2,'√':1,'⅟':1,'⟲':1,'∿':1,'∾':1,'<':1}
VEC = {"p","n"}

def parse(toks):
    pos=[0]
    def go():
        t=toks[pos[0]]; pos[0]+=1
        if re.fullmatch(r"-?\d+\.?\d*", t): return ("c", float(t))
        if t not in ARITY:                  return ("in", t)
        return ("u",t,go()) if ARITY[t]==1 else ("b",t,go(),go())
    tr=go(); assert pos[0]==len(toks), f"leftover at {pos[0]}"; return tr

# ---- numpy eval (rank-aware; scalar=(N,), vec3=(N,3)) for certification ----
def _b(v): return v[:,None] if (isinstance(v,np.ndarray) and v.ndim==1) else v
def npy(nd, env):
    if nd[0]=="c":  return np.float64(nd[1]), 1
    if nd[0]=="in": v=env[nd[1]]; return v, (3 if v.ndim==2 else 1)
    if nd[0]=="u":
        x,rx=npy(nd[2],env)
        return {'√':np.sqrt,'⅟':lambda z:1/z,'⟲':lambda z:-z,'∿':np.sin,'∾':np.cos,'<':np.floor}[nd[1]](x), rx
    x,rx=npy(nd[2],env); y,ry=npy(nd[3],env)
    if nd[1]=="·": return np.sum(x*y,axis=1), 1
    if nd[1] in "△▽": return (np.maximum if nd[1]=="△" else np.minimum)(x,y), max(rx,ry)
    if rx==3 and ry==1: y=_b(y)
    if ry==3 and rx==1: x=_b(x)
    return {'+':x+y,'-':x-y,'*':x*y,'/':x/y,'^':np.power(x,y) if nd[1]=='^' else None}[nd[1]], max(rx,ry)

# ---- CUDA render (rank-dispatched helpers) ----
def cu(nd):
    if nd[0]=="c":  return f"{nd[1]}f", 1
    if nd[0]=="in": return nd[1], (3 if nd[1] in VEC else 1)
    if nd[0]=="u":
        e,r=cu(nd[2])
        return {'√':f"sqrt3({e})" if r==3 else f"sqrtf({e})", '⅟':f"recip3({e})" if r==3 else f"(1.0f/({e}))",
                '⟲':f"neg3({e})" if r==3 else f"(-({e}))"}[nd[1]], r
    ae,ar=cu(nd[2]); be,br=cu(nd[3]); op=nd[1]
    if op=="·": return f"dot3({ae},{be})", 1
    if op=="^": return f"powf({ae},{be})", 1
    if op in "△▽":
        fn = "fmaxf" if op=="△" else "fminf"
        return (f"{fn}({ae},{be})" if ar==1 and br==1 else f"{'max3' if op=='△' else 'min3'}({ae},{be})"), max(ar,br)
    if ar==3 and br==3: return {'+':f"add3({ae},{be})",'-':f"sub3({ae},{be})",'*':f"mul3({ae},{be})",'/':f"div3({ae},{be})"}[op],3
    if ar==3 and br==1: return {'*':f"scale3({ae},{be})",'/':f"scale3({ae},1.0f/({be}))",'+':f"adds3({ae},{be})",'-':f"adds3({ae},-({be}))"}[op],3
    if ar==1 and br==3: return {'*':f"scale3({be},{ae})",'+':f"adds3({be},{ae})"}[op],3
    return f"({ae} {op} {be})", 1

PRELUDE = r"""
#include <cstdio>
#include <cmath>
#include <cuda_runtime.h>
__device__ __forceinline__ float  dot3(float3 a,float3 b){return a.x*b.x+a.y*b.y+a.z*b.z;}
__device__ __forceinline__ float3 add3(float3 a,float3 b){return make_float3(a.x+b.x,a.y+b.y,a.z+b.z);}
__device__ __forceinline__ float3 sub3(float3 a,float3 b){return make_float3(a.x-b.x,a.y-b.y,a.z-b.z);}
"""
CT={1:"float",3:"float3"}

def build(name, expr, ins, orank):
    params=", ".join(f"const {CT[r]}* {n}_" for n,r in ins)
    loads=" ".join(f"{CT[r]} {n}={n}_[i];" for n,r in ins)
    return PRELUDE+f"""
__global__ void K({params}, {CT[orank]}* o,int n){{int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n){{{loads}o[i]={expr};}}}}
int main(int c,char**v){{int n={N};FILE*f=fopen(v[1],"rb");
{' '.join(f'{CT[r]}*h{n_}=({CT[r]}*)malloc(n*sizeof({CT[r]}));fread(h{n_},sizeof({CT[r]}),n,f);' for n_,r in ins)}
fclose(f);
{' '.join(f'{CT[r]}*d{n_};cudaMalloc(&d{n_},n*sizeof({CT[r]}));cudaMemcpy(d{n_},h{n_},n*sizeof({CT[r]}),cudaMemcpyHostToDevice);' for n_,r in ins)}
{CT[orank]}*od;cudaMalloc(&od,n*sizeof({CT[orank]}));
K<<<(n+255)/256,256>>>({', '.join('d'+n_ for n_,_ in ins)},od,n);cudaDeviceSynchronize();
{CT[orank]}*ho=({CT[orank]}*)malloc(n*sizeof({CT[orank]}));cudaMemcpy(ho,od,n*sizeof({CT[orank]}),cudaMemcpyDeviceToHost);
FILE*g=fopen(v[2],"wb");fwrite(ho,sizeof({CT[orank]}),n,g);fclose(g);return 0;}}"""

def sample(ins, rng):
    return {n:(rng.uniform(-2,2,(N,3)) if r==3 else rng.uniform(0.2,2.0,N)).astype(np.float32) for n,r in ins}

def run(name, body, ins, ref):
    tree=parse(body.split()); expr,orank=cu(tree)
    rng=np.random.default_rng(7); env={n:(rng.uniform(-2,2,(50000,3)) if r==3 else rng.uniform(0.2,2,50000)) for n,r in ins}
    mine,_=npy(tree,env); refv=ref(**env)
    cert=np.allclose(mine,refv,rtol=1e-9,atol=1e-12)
    if not cert: return name,expr,orank,f"CERT FAIL max|Δ|={np.max(np.abs(mine-refv)):.2e}"
    (GPUDIR/f"{name}.cu").write_text(build(name,expr,ins,orank))
    r=subprocess.run(["nvcc","-arch=sm_90",str(GPUDIR/f"{name}.cu"),"-o",str(GPUDIR/name)],capture_output=True,text=True)
    if r.returncode!=0: return name,expr,orank,"nvcc: "+r.stderr.strip().splitlines()[-1][:60]
    rng=np.random.default_rng(321); env=sample(ins,rng)
    with open(GPUDIR/f"{name}.in","wb") as fh:
        for n_,_ in ins: fh.write(env[n_].tobytes())
    subprocess.run([str(GPUDIR/name),str(GPUDIR/f"{name}.in"),str(GPUDIR/f"{name}.out")],check=True)
    g=np.frombuffer((GPUDIR/f"{name}.out").read_bytes(),np.float32)
    refg=np.asarray(ref(**{k:v.astype(np.float64) for k,v in env.items()}),np.float32)
    g=g.reshape(refg.shape)
    ok=np.allclose(g,refg,rtol=1e-3,atol=1e-4)
    return name,expr,orank,f"cert✓  Hopper {'PASS' if ok else 'FAIL'} max|Δ|={np.max(np.abs(g-refg)):.1e}"

# name, Lithos body (explicit named inputs), inputs[(name,rank)], real reference
CASES = [
 ("sdSphere","- √ · p p r",[("p",3),("r",1)], lambda p,r: np.linalg.norm(p,axis=1)-r),
 ("sdPlane","+ · p n h",[("p",3),("n",3),("h",1)], lambda p,n,h: np.sum(p*n,axis=1)+h),
 ("opUnion","▽ a b",[("a",1),("b",1)], lambda a,b: np.minimum(a,b)),
 ("opInter","△ a b",[("a",1),("b",1)], lambda a,b: np.maximum(a,b)),
 ("opSubtr","△ ⟲ a b",[("a",1),("b",1)], lambda a,b: np.maximum(-a,b)),
 ("aces","/ * x + * 2.51 x 0.03 + * x + * 2.43 x 0.59 0.14",[("x",1)],
   lambda x: (x*(2.51*x+0.03))/(x*(2.43*x+0.59)+0.14)),
 ("scene_sphere_on_plane","▽ - √ · p p r + · p n h",[("p",3),("r",1),("n",3),("h",1)],
   lambda p,r,n,h: np.minimum(np.linalg.norm(p,axis=1)-r, np.sum(p*n,axis=1)+h)),
]
print(f"{'function':22} {'Lithos body':40} result")
print("-"*100)
for name,body,ins,ref in CASES:
    nm,expr,orank,msg = run(name,body,ins,ref)
    print(f"{nm:22} {body:40} {msg}")
