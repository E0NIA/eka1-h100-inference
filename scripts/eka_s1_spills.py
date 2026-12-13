"""eka_s1_spills.py -- CPU-only nvdisasm spill map for eka_opt_retry.py."""
import modal

app = modal.App("eka-s1-spills")
image = (modal.Image.from_registry("nvidia/cuda:12.9.1-devel-ubuntu22.04", add_python="3.11")
         .add_local_file("eka_moe_opt.py", "/root/eka_moe_opt.py"))

DIMS = dict(HID=2688, DIN=4096, NH=64, HP=64, NS=128, NG=8, LAT=1344, FF=1856, SFF=3712, NE=128, TOPK=6, AH=32, QLR=512,
            KVR=256, NOPE=128, ROPE=64, VD=128, VOCAB=256000, NLAYER=52, MAXPOS=2112)


@app.function(image=image, cpu=8, timeout=600)
def spills():
    import subprocess
    src = open("/root/eka_moe_opt.py").read()
    a = src.index('CUDA_SRC = r"""') + len('CUDA_SRC = r"""')
    b = src.index('"""', a)
    cu = src[a:b]
    open("/tmp/k.cu", "w").write(cu)
    cases = [
        ("NB2_ref",     2, 4, 1, 0, 0, 0, 0, 0, 0),
        ("NB2_unif",    2, 4, 1, 0, 1, 1, 1, 0, 0),
        ("NB2_fus2",    2, 4, 1, 0, 1, 2, 1, 0, 0),
        ("NB4_ref",     4, 4, 1, 0, 0, 0, 0, 0, 0),
        ("NB4_unidot",  4, 4, 1, 0, 1, 0, 0, 0, 0),
        ("NB4_fus1",    4, 4, 1, 0, 1, 1, 1, 0, 0),
        ("NB4_fus2",    4, 4, 1, 0, 1, 2, 1, 0, 0),
        ("NB4_lmsplit", 4, 4, 1, 0, 1, 1, 1, 0, 1),
    ]
    for name, nb, dg, mf, ws, ud, fgu, lpt, wmoe, lms in cases:
        lmg = 4 if (nb >= 3 and lms == 0) else 8
        defs = dict(DIMS, NB=nb, DGRP=dg, PSPLIT=1, LMG=lmg, MLAFIX=mf, LAYERFN=0, WSTEAL=ws, MR2=0,
                    UNIDOT=ud, FUSED_GU=fgu, LPT_SORT=lpt, WSTEAL_MOE=wmoe, LM_SPLIT=lms)
        cmd = ["nvcc", "-cubin", "-O3", "-arch=sm_90", "-std=c++17", "-Xptxas", "-v", "-o", "/tmp/k.cubin",
               "/tmp/k.cu"] + ["-DMK_%s=%d" % kv for kv in defs.items()]
        r = subprocess.run(cmd, capture_output=True, text=True)
        print("===", name, "rc=", r.returncode)
        for l in r.stderr.splitlines():
            if any(x in l for x in ("eka_", "registers", "spill", "stack", "error")):
                print(" ", l)


@app.local_entrypoint()
def main():
    spills.remote()
