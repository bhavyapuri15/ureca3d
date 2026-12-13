"""Per-frame and temporal metrics for 4D reconstruction (Step 2).

Two families, computed from the same surface samples:

paper -- the definitions used by the 4D papers (Neu-PiG, CVPR 2026, Tab. 1;
         PDG; DynoSurf), whose evaluation is DynoSurf's evaluation/utils.py
         (itself the Occupancy Networks / OFlow code):
             100K area-uniform samples on each mesh, face normals;
             d_acc = NN distance rec -> gt, d_comp = gt -> rec (Euclidean);
             CD-L2 = 0.5 (mean d_comp^2 + mean d_acc^2)        (squared, no sqrt)
             NC    = 0.5 (mean |<n_gt, n_rec(nn)>| + mean |<n_rec, n_gt(nn)>|)
             F@0.5% : precision = mean(d_acc <= 0.005), recall = mean(d_comp <= 0.005)
         in the data frame as given -- no re-normalisation. Our sequences live in
         [-0.9, 0.9]^3 (fourd/data4d.py), the papers' in [-1, 1]^3.
ours  -- the static pipeline's convention (common/metrics.py): CD-L1 x 10^3 =
         0.5 (mean d_comp + mean d_acc) and F@0.005 with a strict <, after mapping
         into [-0.5, 0.5]^3. In 4D the map is ONE transform per sequence (the
         union of all GT frames), never per frame: a per-frame box would change
         the units from frame to frame and show up as flicker.
         Our sequences fill [-0.9, 0.9]^3, so 0.005 in this frame is 0.009 in the
         data frame: F_ours is 1.8x more lenient than the paper F@0.5%.

Noise floor (GT scored against itself, independent 100K samples): paper F@0.5%
96.3 / 92.6 / 73.3 / 99.8 and flicker (CD-L1 x 10^3) 0.011 / 0.026 / 0.015 / 0.060
for waving_flag / moving_torus / cube_flap / folding_sheet, against 4-24 of real
frame-to-frame motion. cube_flap's floor is low because the cube's area makes
the sample spacing comparable to 0.005: read its F against 73, not 100.

Temporal flicker (per consecutive pair t, t+1):
    flicker_t = | CD(rec_t, rec_t+1) - CD(gt_t, gt_t+1) |
A reconstruction that is wrong by the same amount in every frame has zero
flicker; one that jitters on a static object has flicker equal to the jitter.
Reported for CD-L1 (ours frame, x 10^3) and CD-L2 (paper frame).

    from fourd.metrics4d import evaluate_sequence, summarize, plot_flicker
    res = evaluate_sequence(rec_meshes, gt_meshes)    # lists of trimesh (None = empty)
"""
import numpy as np
from scipy.spatial import cKDTree

F_THRESH = 0.005          # both families; different frames (see above)
N_SAMPLES = 100000


# ---------------------------------------------------------------- core

def sample(mesh, n=N_SAMPLES, seed=0):
    """(points, unit face normals) of n area-uniform samples, or (None, None)."""
    if mesh is None or len(mesh.faces) == 0:
        return None, None
    import trimesh
    pts, fid = trimesh.sample.sample_surface(mesh, n, seed=np.random.default_rng(seed))
    nrm = mesh.face_normals[fid]
    return np.asarray(pts, np.float64), np.asarray(nrm, np.float64)


def nn_terms(pa, na, pb, nb):
    """Distances and |cos| between two sampled surfaces, both directions.
    a = reconstruction, b = ground truth. Returns d_acc (a->b), d_comp (b->a),
    c_acc, c_comp (|<n, n_nn>|; None if normals are missing)."""
    d_acc, i_ab = cKDTree(pb).query(pa, workers=-1)
    d_comp, i_ba = cKDTree(pa).query(pb, workers=-1)
    c_acc = c_comp = None
    if na is not None and nb is not None:
        c_acc = np.abs((na * nb[i_ab]).sum(1))
        c_comp = np.abs((nb * na[i_ba]).sum(1))
    return d_acc, d_comp, c_acc, c_comp


def cd_l2(d_acc, d_comp):
    return 0.5 * (np.mean(d_comp ** 2) + np.mean(d_acc ** 2))


def cd_l1(d_acc, d_comp):
    return 0.5 * (np.mean(d_comp) + np.mean(d_acc))


def fscore(d_acc, d_comp, tau=F_THRESH, inclusive=True):
    """F in [0, 1]. inclusive: <= (paper code); else < (our static metric)."""
    if inclusive:
        p, r = np.mean(d_acc <= tau), np.mean(d_comp <= tau)
    else:
        p, r = np.mean(d_acc < tau), np.mean(d_comp < tau)
    return (0.0 if p + r == 0 else 2 * p * r / (p + r)), p, r


def sequence_unit_transform(gt_meshes):
    """Centre and scale mapping the union of all GT frames into [-0.5, 0.5]^3."""
    V = np.concatenate([np.asarray(m.vertices) for m in gt_meshes])
    c = (V.min(0) + V.max(0)) / 2
    return c, 0.5 / np.abs(V - c).max()


# ---------------------------------------------------------------- sequence

def evaluate_sequence(rec_meshes, gt_meshes, n=N_SAMPLES, seed=0, tau=F_THRESH):
    """Per-frame metrics and temporal flicker.

    rec_meshes, gt_meshes: equal-length lists of trimesh in the sequence's data
    frame; a rec entry may be None (empty reconstruction). Each mesh is sampled
    once (seed + frame index, GT and rec with different seeds) and the samples are
    reused for the per-frame metrics and the flicker.

    Returns a dict:
        frames  list of per-frame dicts (paper: cd_l2, nc, f_paper, precision /
                recall; ours: cd_l1_x1e3, f_ours) -- F values in percent
        pairs   list of per-pair dicts: cd_l1 / cd_l2 between consecutive rec
                and GT frames and the flicker for both
        unit    (centre, scale) of the 'ours' frame
    """
    if len(rec_meshes) != len(gt_meshes):
        raise ValueError("rec_meshes and gt_meshes differ in length")
    c, s = sequence_unit_transform(gt_meshes)
    G = [sample(m, n, seed + 2 * t) for t, m in enumerate(gt_meshes)]
    R = [sample(m, n, seed + 2 * t + 1) for t, m in enumerate(rec_meshes)]
    frames = []
    for t, ((pg, ng), (pr, nr)) in enumerate(zip(G, R)):
        if pr is None:
            frames.append({"t": t, "empty": True, "cd_l2": np.nan, "nc": np.nan,
                           "f_paper": 0.0, "precision": 0.0, "recall": 0.0,
                           "cd_l1_x1e3": np.nan, "f_ours": 0.0})
            continue
        da, dc, ca, cc = nn_terms(pr, nr, pg, ng)
        f, p, r = fscore(da, dc, tau, inclusive=True)
        fo, _, _ = fscore(da * s, dc * s, tau, inclusive=False)
        frames.append({"t": t, "empty": False,
                       "cd_l2": float(cd_l2(da, dc)),
                       "nc": float(0.5 * (ca.mean() + cc.mean())),
                       "f_paper": 100 * f, "precision": 100 * p, "recall": 100 * r,
                       "cd_l1_x1e3": float(1e3 * cd_l1(da * s, dc * s)),
                       "f_ours": 100 * fo})
    pairs = []
    for t in range(len(G) - 1):
        dg = nn_terms(G[t][0], None, G[t + 1][0], None)
        gl1, gl2 = 1e3 * s * cd_l1(dg[0], dg[1]), cd_l2(dg[0], dg[1])
        if R[t][0] is None or R[t + 1][0] is None:
            rl1 = rl2 = np.nan
        else:
            dr = nn_terms(R[t][0], None, R[t + 1][0], None)
            rl1, rl2 = 1e3 * s * cd_l1(dr[0], dr[1]), cd_l2(dr[0], dr[1])
        pairs.append({"t": t, "rec_cd_l1_x1e3": float(rl1), "gt_cd_l1_x1e3": float(gl1),
                      "flicker_l1_x1e3": float(abs(rl1 - gl1)),
                      "rec_cd_l2": float(rl2), "gt_cd_l2": float(gl2),
                      "flicker_l2": float(abs(rl2 - gl2))})
    return {"frames": frames, "pairs": pairs, "unit": (c.tolist(), float(s)),
            "n_samples": n, "tau": tau}


def summarize(res, runtime_s=None):
    """One row per sequence: mean / worst-frame F (paper F@0.5%), mean NC, mean
    CD-L2 and our CD-L1 / F, mean and max flicker, empty-frame count, runtime."""
    fr, pr = res["frames"], res["pairs"]
    fp = np.array([f["f_paper"] for f in fr])
    fl1 = np.array([p["flicker_l1_x1e3"] for p in pr])
    fl2 = np.array([p["flicker_l2"] for p in pr])
    return {"F_mean": float(fp.mean()), "F_worst": float(fp.min()),
            "F_worst_frame": int(fp.argmin()),
            "NC": float(np.nanmean([f["nc"] for f in fr])),
            "CD_L2": float(np.nanmean([f["cd_l2"] for f in fr])),
            "CD_L1_x1e3": float(np.nanmean([f["cd_l1_x1e3"] for f in fr])),
            "F_ours_mean": float(np.mean([f["f_ours"] for f in fr])),
            "flicker_l1_x1e3": float(np.nanmean(fl1)) if np.isfinite(fl1).any() else np.nan,
            "flicker_l1_x1e3_max": float(np.nanmax(fl1)) if np.isfinite(fl1).any() else np.nan,
            "flicker_l2": float(np.nanmean(fl2)) if np.isfinite(fl2).any() else np.nan,
            "empty_frames": int(sum(f["empty"] for f in fr)),
            "runtime_s": runtime_s}


def format_table(rows):
    """rows: list of (method, summary dict) for ONE sequence -> markdown."""
    head = ("| method | mean F@0.5% ↑ | worst-frame F ↑ | NC ↑ | CD-L2 ↓ | CD-L1 ×10³ ↓ "
            "| flicker (CD-L1 ×10³) ↓ | max flicker | runtime |\n"
            "|---|---|---|---|---|---|---|---|---|")
    out = [head]
    for name, s in rows:
        rt = "—" if s.get("runtime_s") is None else f"{s['runtime_s']:.0f} s"
        out.append(f"| {name} | {s['F_mean']:.1f} | {s['F_worst']:.1f} (t={s['F_worst_frame']}) "
                   f"| {s['NC']:.3f} | {s['CD_L2']:.2e} | {s['CD_L1_x1e3']:.2f} "
                   f"| {s['flicker_l1_x1e3']:.3f} | {s['flicker_l1_x1e3_max']:.3f} | {rt} |")
    return "\n".join(out)


def plot_flicker(results, path, title=""):
    """results: {method: evaluate_sequence output} for one sequence.
    Top: per-frame F@0.5%. Middle: CD-L1 between consecutive frames, rec (solid)
    vs GT (dashed, one line -- identical for every method). Bottom: flicker."""
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(3, 1, figsize=(7, 7.5), sharex=False)
    gt_drawn = False
    for name, res in results.items():
        t = [f["t"] for f in res["frames"]]
        ax[0].plot(t, [f["f_paper"] for f in res["frames"]], marker="o", ms=3, label=name)
        tp = [p["t"] + 0.5 for p in res["pairs"]]
        l, = ax[1].plot(tp, [p["rec_cd_l1_x1e3"] for p in res["pairs"]], marker="o", ms=3,
                        label=name)
        if not gt_drawn:
            ax[1].plot(tp, [p["gt_cd_l1_x1e3"] for p in res["pairs"]], "k--", lw=1,
                       label="GT")
            gt_drawn = True
        ax[2].plot(tp, [p["flicker_l1_x1e3"] for p in res["pairs"]], marker="o", ms=3,
                   color=l.get_color(), label=name)
    ax[0].set_ylabel("F@0.5% (%)"); ax[0].set_xlabel("frame")
    ax[1].set_ylabel("CD-L1 ×10³\nframe t → t+1"); ax[1].set_xlabel("frame pair")
    ax[2].set_ylabel("flicker ×10³"); ax[2].set_xlabel("frame pair")
    for a in ax:
        a.grid(alpha=0.3); a.legend(fontsize=7)
    if title:
        ax[0].set_title(title)
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)
