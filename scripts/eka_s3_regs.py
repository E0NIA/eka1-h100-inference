"""eka_s3_regs.py -- registers, spills and blocks/SM for every kernel of the Stage 3 spec engine (CPU-only compile).

Nsight (logs/nsys_compare_run1.log) against Stage 2.5's own stamps shows the NB=1 verifier slower mainly in kernels launched
on 396 / 264 CTAs (mamba_out 13.0 vs 7.5 us, mla_o 11.6 vs 6.6, mamba_in 22.2 vs 17.7). Stage 2.5's kernels use 56-86
registers (3-4 CTAs/SM), so a grid of 396 is one wave. If the spec engine's generic NB-templated kernels use more
registers, 396 CTAs need two waves, which would explain about +5 us per kernel. This compiles the spec engine's
CUDA source exactly as the run does and prints regs / spill / CTAs-per-SM for each kernel instance.
Run from this folder:   modal run eka_s3_regs.py
"""
import modal

app = modal.App("eka-s3-regs")
image = (modal.Image.from_registry("nvidia/cuda:12.9.1-devel-ubuntu22.04", add_python="3.11")
         .add_local_file("eka_stage3_spec.py", "/root/eka_stage3_spec.py"))

DIMS = dict(HID=2688, DIN=4096, NH=64, HP=64, NS=128, NG=8, LAT=1344, FF=1856, SFF=3712, DFF=5376, NE=128, TOPK=6,
            AH=32, QLR=512, KVR=256, NOPE=128, ROPE=64, VD=128, VOCAB=256000, NLAYER=52, MAXPOS=2112, DGRP=4,
            CEN_BIAS=0)


@app.function(image=image, cpu=8, timeout=1800)
def regs(extra: str = ""):
    import re
    import subprocess
    src = open("/root/eka_stage3_spec.py").read()
    a = src.index('CUDA_SRC = r"""') + len('CUDA_SRC = r"""')
    b = src.index('"""', a)
    open("/tmp/k.cu", "w").write(src[a:b])
    m = re.search(r"MAXPOS\s*=\s*(\d+)", src)
    dims = dict(DIMS)
    if m:
        dims["MAXPOS"] = int(m.group(1))
    cmd = ["nvcc", "-cubin", "-O3", "-arch=sm_90", "-std=c++17", "-Xptxas", "-v", "-o", "/tmp/k.cubin", "/tmp/k.cu"] + \
          ["-DMK_%s=%s" % (k, v) for k, v in dims.items()] + (extra.split() if extra else [])
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        print(r.stderr[-4000:])
        return
    lines = r.stderr.splitlines()
    cur, out = None, []
    for ln in lines:
        mf = re.search(r"Compiling entry function '([^']+)'", ln) or re.search(r"Function properties for (\S+)", ln)
        if mf:
            cur = mf.group(1)
        mk = re.search(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads", ln)
        if mk and cur:
            out.append([cur, None, int(mk.group(2)), int(mk.group(3)), int(mk.group(1))])
        mr = re.search(r"Used (\d+) registers", ln)
        if mr and cur:
            for o in out[::-1]:
                if o[0] == cur:
                    o[1] = int(mr.group(1))
                    break
    dem = subprocess.run(["cu++filt"], input="\n".join(o[0] for o in out), capture_output=True, text=True).stdout.splitlines()
    print("%-60s %5s %6s %6s %6s %8s %8s" % ("kernel", "regs", "stack", "st", "ld", "cta@256", "cta@512"))
    for o, d in zip(out, dem):
        if o[1] is None:
            continue
        rg = o[1]
        per = lambda nth: min(65536 // (((rg + 7) // 8) * 8 * nth), 2048 // nth)
        print("%-60s %5d %6d %6d %6d %8d %8d" % (d[:60], rg, o[4], o[2], o[3], per(256), per(512)))


@app.local_entrypoint()
def main(extra: str = ""):
    regs.remote(extra)
