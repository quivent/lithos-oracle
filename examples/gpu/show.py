#!/usr/bin/env python3
"""
show.py — render the ported, verified SDF scene (sphere on a plane,
`▽ - √ · p p r + · p n h`) on the GH200 and print it as ASCII.
The first picture out of the Lithos→silicon pipeline. Reproducible:
    python3 show.py [W H]
"""
import sys, subprocess, pathlib
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
W = int(sys.argv[1]) if len(sys.argv) > 1 else 104
H = int(sys.argv[2]) if len(sys.argv) > 2 else 46

subprocess.run(["nvcc", "-arch=sm_90", str(HERE / "show.cu"), "-o", str(HERE / "show")], check=True)
subprocess.run([str(HERE / "show"), str(W), str(H), str(HERE / "show.buf")], check=True)
b = np.frombuffer((HERE / "show.buf").read_bytes(), np.float32).reshape(H, W)

ramp = " .:-=+*#%@"
print("  sphere-on-a-plane  —  Lithos `▽ - √ · p p r + · p n h`  —  raymarched on the GH200 Hopper")
print("  " + "_" * W)
for row in b:
    print("  " + "".join(ramp[min(len(ramp) - 1, int(v * len(ramp)))] for v in row))
