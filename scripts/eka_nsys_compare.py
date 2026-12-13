"""eka_nsys_compare.py -- why is the spec engine's 1-token verifier 0.42 ms slower than Stage 2.5? (per-kernel evidence)

Stage 2.5 (eka_nospec_stage25.py, S25_FuseShdL2) decodes at 2.484 ms/token; the Stage 3 spec engine's NB=1 verifier
graph (eka_stage3_spec.py --diag, ver[1]) runs the same layer kernels at 2.901 ms. Launch grids match, and --diag's
per-layer split times standalone launches (launch gaps included), so it cannot locate the difference. Here both run
under Nsight Systems with CUDA-graph node tracing, and every kernel's average device time is compared by name, so the
gap is attributed to specific kernels before anything is changed.
Run from this folder:   modal run eka_nsys_compare.py
"""
import os
import subprocess
import sys

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
IMG = (modal.Image.from_registry("nvidia/cuda:12.9.1-devel-ubuntu22.04", add_python="3.11")
       .apt_install("wget", "gnupg")
       .run_commands("apt-get update && (apt-get install -y nsight-systems-cli || apt-get install -y cuda-nsight-systems-12-9)")
       .pip_install("torch", index_url="https://download.pytorch.org/whl/cu129")
       .pip_install("ninja", "numpy", "safetensors", "modal")
       .env({"CUDA_HOME": "/usr/local/cuda", "TORCH_CUDA_ARCH_LIST": "9.0"})
       .add_local_file(os.path.join(HERE, "eka_nospec_stage25.py"), "/root/eka_nospec_stage25.py")
       .add_local_file(os.path.join(HERE, "eka_stage3_spec.py"), "/root/eka_stage3_spec.py"))
app = modal.App("eka-nsys-compare")
VOL = modal.Volume.from_name("eka1", create_if_missing=True)

CHILD_S25 = """import sys, faulthandler; faulthandler.enable(); sys.path.insert(0, "/root")
import eka_nospec_stage25 as m
m.run_stage25.local([("S25_FuseShdL2", 1, 0, 0, 2, 2)], gen_len=256)
"""
CHILD_S3 = """import sys; sys.path.insert(0, "/root")
import eka_stage3_spec as m
m.run_stage3_spec.local(diag_only=True)
"""
CHILD_S3B = """import sys; sys.path.insert(0, "/root")
import eka_stage3_spec as m
m.run_stage3_spec.local(diag_only=True, ldw25=1)
"""


def nsys_path():
    for c in ("nsys", "/usr/local/cuda/bin/nsys", "/opt/nvidia/nsight-systems/bin/nsys"):
        if subprocess.run(["bash", "-lc", "command -v %s" % c], capture_output=True).returncode == 0:
            return c
    out = subprocess.run(["bash", "-lc", "ls -d /opt/nvidia/nsight-systems*/*/bin/nsys /opt/nvidia/nsight-systems*/bin/nsys 2>/dev/null"],
                         capture_output=True, text=True).stdout.split()
    return out[0] if out else None


def kern_table(nsys, rep):
    r = subprocess.run([nsys, "stats", "--report", "cuda_gpu_kern_sum", "--format", "csv", "--force-export=true", rep],
                       capture_output=True, text=True)
    rows = {}
    lines = [l for l in r.stdout.splitlines() if l.strip()]
    hdr = None
    import csv
    for rec in csv.reader(lines):
        if hdr is None:
            if "Name" in rec and "Avg (ns)" in rec:
                hdr = rec
            continue
        d = dict(zip(hdr, rec))
        try:
            rows[d["Name"]] = (int(d["Instances"]), float(d["Avg (ns)"]) / 1000.0, float(d["Total Time (ns)"]) / 1e6)
        except (KeyError, ValueError):
            pass
    if not rows:
        print(r.stdout[-2000:], r.stderr[-2000:])
    return rows


@app.function(image=IMG, gpu="H100", timeout=3600, volumes={"/vol": VOL}, memory=131072)
def compare(tags=("s25", "s3"), plain_first=False, plain_only=False, order=""):
    nsys = nsys_path()
    print("nsys:", nsys, flush=True)
    assert nsys, "nsight systems not found"
    out = {}
    seq = [(t, {"s25": CHILD_S25, "s3": CHILD_S3, "s3b": CHILD_S3B}[t]) for t in order.split(",")] if order else (("s25", CHILD_S25), ("s3", CHILD_S3))
    for tag, child in seq:
        if tag not in tags:
            continue
        open("/tmp/%s.py" % tag, "w").write(child)
        if plain_first:
            r0 = subprocess.run([sys.executable, "-u", "/tmp/%s.py" % tag], capture_output=True, text=True)
            print("== plain %s exit %d" % (tag, r0.returncode), flush=True)
            print("\n".join(r0.stdout.splitlines()[-15:]), "\n", r0.stderr[-2500:] if r0.returncode else "", flush=True)
        if plain_only:
            continue
        cmd = [nsys, "profile", "-t", "cuda", "--cuda-graph-trace=node", "-o", "/tmp/%s" % tag, "--force-overwrite=true",
               sys.executable, "-u", "/tmp/%s.py" % tag]
        r = subprocess.run(cmd, capture_output=True, text=True)
        print("== %s exit %d" % (tag, r.returncode), flush=True)
        print("\n".join(l for l in r.stdout.splitlines() if any(k in l for k in ("DIAG", "S25_", "tok/s", "spill")))[:3000], flush=True)
        if r.returncode:
            print(r.stdout[-2500:], r.stderr[-4000:], flush=True)
        out[tag] = kern_table(nsys, "/tmp/%s.nsys-rep" % tag)
    import re

    def base(n):
        return re.sub(r"\(.*", "", n).strip()
    if plain_only:
        return {}
    if "s25" not in out or "s3" not in out:
        for tg, t in out.items():
            for n, v in sorted(t.items()):
                print("%s %-70s %10.2f %8d" % (tg, n[:70], v[1], v[0]), flush=True)
        return {}
    print("\n%-46s %10s %10s %10s %10s" % ("kernel", "s25 avg us", "s25 n", "s3 avg us", "s3 n"))
    names = sorted(set(base(n) for t in out.values() for n in t))
    for b in names:
        s25 = [(v[0], v[1]) for n, v in out["s25"].items() if base(n) == b]
        s3 = [(v[0], v[1], n) for n, v in out["s3"].items() if base(n) == b]
        a = "%.2f" % (sum(x[1] * x[0] for x in s25) / max(sum(x[0] for x in s25), 1)) if s25 else "-"
        an = sum(x[0] for x in s25) if s25 else 0
        print("%-46s %10s %10d" % (b[:46], a, an), flush=True)
        for n_, avg, name in sorted(s3, key=lambda t: t[2]):
            print("   s3 %-60s %10.2f %8d" % (name[:60], avg, n_), flush=True)
    return {k: {n: list(v) for n, v in t.items()} for k, t in out.items()}


@app.local_entrypoint()
def main(only: str = "", plain: bool = False, plain_only: bool = False, order: str = "s25,s3,s25"):
    if plain_only:
        compare.remote(tuple(order.split(",")), True, True, order)
    else:
        compare.remote(tuple(only.split(",")) if only else ("s25", "s3"), plain)
