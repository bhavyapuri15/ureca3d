"""Static MPF thin_plate slab experiments (4D plan, Step 0 / D).

    python experiments/slab_sweep.py --root RUNS --stage deltas
    python experiments/slab_sweep.py --root RUNS --stage offsurf
    python experiments/slab_sweep.py --root RUNS --stage checks
    python experiments/slab_sweep.py --root RUNS --stage table

Every run: MPF, seed 0, --iters 1500, Marching Cubes at res 128, slab gap logged
every 100 iterations (train.py's normal_line_crossings). With 1500 iterations
train.py starts L_align at int(0.3 * 1500) = 450, so the table reports the gap at
400 (before L_align), 500, 700 and the last iteration.

Stages (each skips runs whose metrics.json already exists, and resumes
interrupted ones from their checkpoint):
  deltas   1. delta in {0.05 (default), 0.02, 0.01, 0.005} on thin_plate
  offsurf  2. off-surface repulsion samples (offsurf=0.5: B/2 extra far-field
              samples 2 delta .. 0.2 off the data along PCA normals) at the best
              delta from stage 1 (highest F). If that delta is not 0.05, also at
              0.05, so the table separates the two effects; the run at the best
              delta is then "1 + 2 together".
  checks   torus and cube_sheet at the default (d0.05) and with the winning
           thin_plate setting, to make sure they do not get worse.
  table    markdown tables -> <root>/slab_table.md

The method defaults are not changed: variants are passed as train.py --cfg.
"""
import argparse, json, os, subprocess, sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DELTAS = (0.05, 0.02, 0.01, 0.005)
DEFAULT = "d0.05"


def variants():
    """name -> (delta, offsurf) for every variant that may exist."""
    v = {f"d{d:g}": (d, 0.0) for d in DELTAS}
    v.update({f"off_d{d:g}": (d, 0.5) for d in DELTAS})
    return v


def run_dir(root, name, shape):
    return os.path.join(root, name, f"{shape}_mpf")


def load(root, name, shape):
    p = os.path.join(run_dir(root, name, shape), "metrics.json")
    return json.load(open(p)) if os.path.exists(p) else None


def run(root, name, shape, a):
    if load(root, name, shape) is not None:
        print(f"[skip] {name}/{shape} done", flush=True); return
    delta, off = variants()[name]
    cfg = [f"delta={delta}"] + ([f"offsurf={off}"] if off else [])
    out = os.path.join(root, name)
    os.makedirs(run_dir(root, name, shape), exist_ok=True)
    cmd = [sys.executable, "-u", os.path.join(REPO, "train.py"), "--method", "mpf",
           "--shape", shape, "--iters", str(a.iters), "--res", str(a.res),
           "--log_every", "100", "--ckpt_every", "500", "--resume", "--seed", "0",
           "--device", a.device, "--out", out, "--cfg", *cfg]
    print("[run]", " ".join(cmd), flush=True)
    log = open(os.path.join(run_dir(root, name, shape), "train.log"), "a")
    p = subprocess.Popen(cmd, cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, bufsize=1)
    for line in p.stdout:
        log.write(line); log.flush()
        if not a.quiet and ("slab:" in line or line.lstrip().startswith("it ")
                            or "[sheet]" in line or "f_score" in line):
            print(line, end="", flush=True)
    if p.wait() != 0:
        raise SystemExit(f"{name}/{shape} failed, see its train.log")
    # one self-contained line per run, so the notebook output alone has every
    # number even if the VM (and its disk) is lost afterwards
    m = load(root, name, shape)
    h = json.load(open(os.path.join(run_dir(root, name, shape), "slab.json")))
    print(f"[result] {name}/{shape} F={m['f_score']:.2f} P={m['precision']:.2f} "
          f"R={m['recall']:.2f} CD={m['chamfer_l1_x1e3']:.3f} comp={m['n_components']} "
          f"thick={m.get('sheet', {}).get('thickness', float('nan')):.4f} sec={m['sec']:.0f} "
          f"gap=" + ",".join(f"{e['it']}:{e['spread']:.3f}" for e in h), flush=True)


def f_of(root, name, shape="thin_plate"):
    m = load(root, name, shape)
    return -1.0 if m is None else m["f_score"]


def best_delta(root):
    done = [d for d in DELTAS if load(root, f"d{d:g}", "thin_plate")]
    if len(done) < len(DELTAS):
        raise SystemExit("run --stage deltas first")
    return max(done, key=lambda d: f_of(root, f"d{d:g}"))


def winner(root):
    names = [n for n in variants() if load(root, n, "thin_plate")]
    return max(names, key=lambda n: f_of(root, n))


def gap_at(root, name, shape, its):
    p = os.path.join(run_dir(root, name, shape), "slab.json")
    if not os.path.exists(p):
        return ["—"] * len(its)
    h = json.load(open(p))
    by = {e["it"]: e["spread"] for e in h}
    out = []
    for it in its:
        v = by.get(it, h[-1]["spread"] if it == "last" else None)
        out.append("—" if v is None else f"{v:.3f}")
    return out


def table(root):
    def row(name, shape):
        m = load(root, name, shape)
        if m is None:
            return None
        d, off = variants()[name]
        g = gap_at(root, name, shape, [400, 500, 700, "last"])
        sh = m.get("sheet", {})
        return (f"| {d:g} | {'off-surface' if off else 'default'} | " + " | ".join(g)
                + f" | {m['f_score']:.1f} | {m['precision']:.1f} | {m['recall']:.1f}"
                f" | {m['chamfer_l1_x1e3']:.2f} | {sh.get('thickness', float('nan')):.4f}"
                f" | {m['n_components']} | {m['sec']:.0f} |")
    head = ("| δ | variant | gap @400 | @500 | @700 | @1500 | F | precision | recall "
            "| CD-L1 ×10³ | mesh thickness (metric) | #comp | train s |\n"
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    lines = ["## thin_plate", "", head]
    for n in variants():
        r = row(n, "thin_plate")
        if r:
            lines.append(r)
    for shape in ("torus", "cube_sheet"):
        rs = [r for n in variants() if (r := row(n, shape))]
        if rs:
            lines += ["", f"## {shape}", "", head, *rs]
    lines += ["", "gap = median distance between the first and last zero crossing of φ "
              "along normals through 256 input points (input frame, [-1,1]³); "
              "L_align starts at 450. mesh thickness = p90 − p10 of the reconstruction's "
              "offset from the GT along its normal, in the metric frame (F threshold 0.005). "
              "For torus and cube_sheet both are dominated by legitimate geometry (the "
              "tube and the cube are crossed twice), so read F / precision / recall there."]
    txt = "\n".join(lines)
    open(os.path.join(root, "slab_table.md"), "w").write(txt + "\n")
    print(txt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--stage", required=True, choices=["deltas", "offsurf", "checks", "table"])
    ap.add_argument("--iters", type=int, default=1500)
    ap.add_argument("--res", type=int, default=128)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.root, exist_ok=True)
    if a.stage == "deltas":
        for d in DELTAS:
            run(a.root, f"d{d:g}", "thin_plate", a)
    elif a.stage == "offsurf":
        b = best_delta(a.root)
        print(f"best delta from stage 1: {b:g} (F {f_of(a.root, f'd{b:g}'):.1f})")
        run(a.root, f"off_d{b:g}", "thin_plate", a)
        if b != 0.05:
            run(a.root, "off_d0.05", "thin_plate", a)
    elif a.stage == "checks":
        w = winner(a.root)
        print(f"winning thin_plate setting: {w} (F {f_of(a.root, w):.1f}; "
              f"default {DEFAULT}: F {f_of(a.root, DEFAULT):.1f})")
        for shape in ("torus", "cube_sheet"):
            run(a.root, DEFAULT, shape, a)
            if w != DEFAULT:
                run(a.root, w, shape, a)
    else:
        table(a.root)


if __name__ == "__main__":
    main()
