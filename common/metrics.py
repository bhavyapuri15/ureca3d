"""Evaluation metrics -- the numbers that go in your table.

The three papers report:
  Chamfer distance (L1, scaled x10^3)   lower is better  -- fitting tightness
  F-score at threshold tau              higher is better -- precision/recall harmonic mean
  Normal consistency (%)                higher is better -- do the surface
                                        orientations agree

Protocol (NSH Sec 5.2, matched by the others): normalise everything to
[-0.5,0.5]^3, sample 100K points from both the reconstructed and the GT mesh,
F-score threshold 0.005. DEUDF uses 0.005 and 0.0025. Use 0.005 as your headline.

Normalisation frame. The reconstruction and the ground truth live in the same
coordinate frame, so both are normalised with the GROUND TRUTH's centre and
scale (frame="gt", the default). An earlier version normalised each mesh by its
own bounding box (frame="each"): any stray geometry then rescaled and shifted
the whole reconstruction relative to the ground truth -- e.g. an MPF torus with
thin sheets reaching the domain edge scored F 9.6 instead of 65.0 -- and a
double cover could be slid into range by the recentring (DEUDF thin_plate at
res 128: F 28.1 instead of 1.8). "each" is kept only to compare with old numbers.
"""
import numpy as np
import trimesh
from scipy.spatial import cKDTree


def _unit_transform(mesh):
    """Centre and scale that map `mesh` into [-0.5, 0.5]^3."""
    c = (mesh.bounds[0] + mesh.bounds[1]) / 2
    return c, np.abs(mesh.vertices - c).max() * 2.0


def _apply(mesh, c, s):
    m = mesh.copy()
    m.vertices = (m.vertices - c) / s
    return m


def sample_with_normals(mesh, n=100000, seed=0):
    rs = np.random.RandomState(seed)
    pts, fid = trimesh.sample.sample_surface(mesh, n, seed=seed) \
        if "seed" in trimesh.sample.sample_surface.__code__.co_varnames \
        else trimesh.sample.sample_surface(mesh, n)
    return np.asarray(pts), mesh.face_normals[fid]


def evaluate(pred_mesh, gt_mesh, n=100000, f_thresh=0.005, seed=0, frame="gt"):
    """Returns dict: chamfer_l1_x1e3, f_score, precision, recall, normal_consistency.

    frame: "gt"   -- normalise both meshes with the ground truth's transform
           "each" -- normalise each mesh by its own bounding box (old behaviour)
           None   -- use the meshes as given
    """
    if pred_mesh is None or len(pred_mesh.faces) == 0:
        return {"chamfer_l1_x1e3": float("nan"), "f_score": 0.0,
                "precision": 0.0, "recall": 0.0, "normal_consistency": float("nan")}
    if frame == "gt":
        c, s = _unit_transform(gt_mesh)
        A, B = _apply(pred_mesh, c, s), _apply(gt_mesh, c, s)
    elif frame == "each":
        A, B = _apply(pred_mesh, *_unit_transform(pred_mesh)), _apply(gt_mesh, *_unit_transform(gt_mesh))
    elif frame is None:
        A, B = pred_mesh, gt_mesh
    else:
        raise ValueError(f"frame must be 'gt', 'each' or None, not {frame!r}")
    pa, na = sample_with_normals(A, n, seed)
    pb, nb = sample_with_normals(B, n, seed + 1)

    ta, tb = cKDTree(pa), cKDTree(pb)
    d_ab, i_ab = tb.query(pa)      # pred -> gt   (accuracy)
    d_ba, i_ba = ta.query(pb)      # gt   -> pred (completeness)

    chamfer = 0.5 * (d_ab.mean() + d_ba.mean())

    precision = float((d_ab < f_thresh).mean())
    recall = float((d_ba < f_thresh).mean())
    f = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)

    # unoriented normal agreement: |cos| , because reconstructions from
    # unoriented input may have globally flipped orientation and that is fine
    nc = 0.5 * (np.abs((na * nb[i_ab]).sum(1)).mean()
                + np.abs((nb * na[i_ba]).sum(1)).mean())

    return {"chamfer_l1_x1e3": float(chamfer * 1e3),
            "f_score": 100 * f,
            "precision": 100 * precision,
            "recall": 100 * recall,
            "normal_consistency": 100 * float(nc)}


def sheet_offsets(pred_mesh, gt_mesh, n=100000, seed=0, tau=0.005):
    """Signed offset of the reconstruction from the GT surface, along the GT normal.

    Diagnostic for the thin_plate "slab": a reconstruction of an open sheet that
    sits on the data has offsets clustered at 0; a slab (two zero sheets) has two
    clusters, and the gap between them is its thickness. Reported in the ground
    truth's metric frame ([-0.5, 0.5]^3, same units as CD and the F threshold
    tau) and, as *_input, in the training frame where the losses live.

    Each predicted sample p is matched to its nearest GT sample q with normal n_q;
    the offset is <p - q, n_q>. Points more than 2 tau from q in-plane (the shell
    wrapping past an open boundary) are left out of the thickness and counted in
    frac_wrap instead.

    thickness = p90 - p10 of the offsets: about 0 for a sheet on the data, about
    the sheet gap for a two-sheet slab, whether or not one sheet is on the data.
    """
    nan = {"thickness": float("nan"), "thickness_input": float("nan")}
    if pred_mesh is None or len(pred_mesh.faces) == 0:
        return nan
    c, s = _unit_transform(gt_mesh)
    A, B = _apply(pred_mesh, c, s), _apply(gt_mesh, c, s)
    pa, _ = sample_with_normals(A, n, seed)
    pb, nb = sample_with_normals(B, n, seed + 1)
    d, i = cKDTree(pb).query(pa)
    off = ((pa - pb[i]) * nb[i]).sum(1)
    lateral = np.sqrt(np.maximum(d ** 2 - off ** 2, 0.0))
    normal_dir = lateral <= 2 * tau
    o = off[normal_dir]
    if len(o) == 0:
        return {**nan, "frac_wrap": 1.0}
    q = np.percentile(o, [5, 10, 25, 50, 75, 90, 95])
    thick = float(q[5] - q[1])
    return {"thickness": thick, "thickness_input": thick * float(s),
            "offset_pcts_5_10_25_50_75_90_95": [round(float(v), 5) for v in q],
            "frac_on_gt": float((np.abs(o) < tau).mean()),
            "frac_above": float((o >= tau).mean()),
            "frac_below": float((o <= -tau).mean()),
            "frac_wrap": float(1.0 - normal_dir.mean())}


def normal_line_crossings(fn, points, normals, half=0.5, n=201, level=0.0,
                          device="cpu"):
    """Zero crossings of a field along the normal line through each data point.

    Cheap enough to log during training (len(points) * n forward passes, no
    autograd). For each point p with unit normal n_p (unoriented PCA normals are
    fine: only distances are used) the field is sampled on p + t n_p for t in
    [-half, half], and sign changes of f - level are located by linear
    interpolation.

        one sheet on the data  -> 1 crossing at t ~ 0, spread 0
        a slab                 -> 2 crossings, spread = slab thickness
        extra ghost sheets     -> more crossings

    Returns medians over the points of: the number of crossings, the spread
    (last minus first crossing; 0 for lines with fewer than 2), and |t| of the
    crossing nearest the data; plus the fraction of lines with no crossing.
    Units are those of `points` (the training frame).
    """
    import torch
    t = np.linspace(-half, half, n, dtype=np.float32)
    P = np.asarray(points, np.float32)
    N = np.asarray(normals, np.float32)
    N = N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
    X = P[:, None, :] + t[None, :, None] * N[:, None, :]
    with torch.no_grad():
        f = fn(torch.as_tensor(X.reshape(-1, 3), device=device))
    f = f.detach().cpu().numpy().reshape(len(P), n) - level
    cnt, spread, nearest = [], [], []
    f[f == 0] = 1e-12          # an exact zero on a sample counts as positive
    for row in f:
        j = np.nonzero(np.sign(row[:-1]) * np.sign(row[1:]) < 0)[0]
        if len(j) == 0:
            cnt.append(0); spread.append(0.0); nearest.append(np.nan)
            continue
        fa, fb = row[j], row[j + 1]
        tc = t[j] + (t[j + 1] - t[j]) * fa / (fa - fb)
        cnt.append(len(tc))
        spread.append(float(tc.max() - tc.min()))
        nearest.append(float(np.abs(tc).min()))
    nearest = np.asarray(nearest)
    return {"n_cross": float(np.median(cnt)),
            "spread": float(np.median(spread)),
            "nearest": (float(np.nanmedian(nearest)) if np.isfinite(nearest).any()
                        else float("nan")),
            "frac_none": float(np.mean(np.asarray(cnt) == 0))}


def format_table(rows):
    """rows: list of dicts with 'shape','method' + metric keys -> markdown table."""
    cols = ["shape", "method", "chamfer_l1_x1e3", "f_score",
            "normal_consistency", "n_components", "sec"]
    head = {"chamfer_l1_x1e3": "CD-L1 x1e3 v", "f_score": "F-score ^",
            "normal_consistency": "Normal C. ^", "n_components": "#comp",
            "sec": "time(s)", "shape": "shape", "method": "method"}
    out = ["| " + " | ".join(head[c] for c in cols) + " |",
           "|" + "---|" * len(cols)]
    for r in rows:
        cells = []
        for c in cols:
            v = r.get(c, "")
            cells.append(f"{v:.3f}" if isinstance(v, float) else str(v))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)
