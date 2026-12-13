"""eka_v8_spills.py -- where does the v8 megakernel spill? (local-memory loads/stores per source line)

The standalone 2-token GEMV needs 94 registers and spills nothing (logs/gemv_bench2_run1.log), but inside the v8
megakernel (one 512-thread block per SM, 128-register cap) NB = 2 spills 496-696 bytes and every GEMV stage nearly
doubles. This compiles eka_mk_v8's CUDA source exactly as the run does (EKA-1 dimensions, NB and load group given),
disassembles it with line info, and counts the spill instructions (STL / LDL) per source line, so the fix can aim at
the code that actually overflows. CPU only: no GPU is needed to compile.
Run from this folder:   modal run eka_v8_spills.py --nb 2 --grp 4
"""
import modal

app = modal.App("eka-v8-spills")
image = (modal.Image.from_registry("nvidia/cuda:12.9.1-devel-ubuntu22.04", add_python="3.11")
         .add_local_file("eka_mk_v8.py", "/root/eka_mk_v8.py"))

DIMS = dict(HID=2688, DIN=4096, NH=64, HP=64, NS=128, NG=8, LAT=1344, FF=1856, SFF=3712, NE=128, TOPK=6, AH=32, QLR=512,
            KVR=256, NOPE=128, ROPE=64, VD=128, VOCAB=256000, NLAYER=52, MAXPOS=2112)


@app.function(image=image, cpu=8, timeout=1800)
def spills(nb: int, grp: int, noinl: int = 0, td: int = 0):
    import collections
    import re
    import subprocess
    import sys
    sys.path.insert(0, "/root")
    import importlib.util
    spec = importlib.util.spec_from_file_location("v8", "/root/eka_mk_v8.py")
    src = open("/root/eka_mk_v8.py").read()
    a = src.index('CUDA_SRC = r"""') + len('CUDA_SRC = r"""')
    b = src.index('"""', a)
    cu = src[a:b]
    open("/tmp/k.cu", "w").write(cu)
    defs = dict(DIMS, NB=nb, DGRP=grp, NOINL=noinl, TD=td)
    cmd = ["nvcc", "-cubin", "-O3", "-arch=sm_90", "-lineinfo", "-std=c++17", "-Xptxas", "-v", "-o", "/tmp/k.cubin",
           "/tmp/k.cu"] + ["-DMK_%s=%d" % kv for kv in defs.items()]
    r = subprocess.run(cmd, capture_output=True, text=True)
    print("ptxas:", "\n".join(l for l in r.stderr.splitlines() if "eka_mk" in l or "registers" in l or "spill" in l)[:2000])
    if r.returncode:
        print(r.stderr[-3000:])
        return
    d = subprocess.run(["nvdisasm", "-g", "-c", "/tmp/k.cubin"], capture_output=True, text=True).stdout
    lines = cu.splitlines()
    cnt = collections.Counter()
    cur = None
    for ln in d.splitlines():
        m = re.search(r'//## File "[^"]*", line (\d+)', ln)
        if m:
            cur = int(m.group(1))
            continue
        if re.search(r"\b(STL|LDL)\b", ln):
            cnt[(cur, "STL" if "STL" in ln else "LDL")] += 1
    per_line = collections.Counter()
    for (l, kind), n in cnt.items():
        per_line[l] += n
    print("total spill instructions: %d (STL %d, LDL %d)" % (
        sum(cnt.values()), sum(n for (l, k), n in cnt.items() if k == "STL"), sum(n for (l, k), n in cnt.items() if k == "LDL")))
    for l, n in per_line.most_common(25):
        code = lines[l - 1].strip() if l and 0 < l <= len(lines) else "?"
        fn = "?"
        for j in range((l or 1) - 1, -1, -1):
            mm = re.match(r"(?:__device__|__global__|template|struct)\b.*?(\w+)\s*\(", lines[j])
            if lines[j].startswith(("__device__", "__global__", "struct ")):
                fn = lines[j][:90]
                break
        print("%5d  line %5s  %-70s | in %s" % (n, l, code[:70], fn))


@app.local_entrypoint()
def main(nb: int = 2, grp: int = 4, noinl: int = 0, td: int = 0):
    spills.remote(nb, grp, noinl, td)
