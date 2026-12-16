"""Synthetic 4D sequences with ground-truth meshes, for 4D Metric-Phase Fields.

Four sequences, each chosen to isolate one failure mode of moving thin geometry:

    waving_flag    open sheet, one edge fixed (the pole), travelling wave.
                   Open boundary + motion: a Poisson / SDF method closes it.
    moving_torus   closed torus under rigid motion. The control: every method
                   should get this right; it calibrates the metrics.
    cube_flap      watertight cube with a sheet attached to its top face that
                   flaps (bends) about the attachment line. Non-manifold
                   T-junction that persists through the motion (MPF Fig. 3, moving).
    folding_sheet  flat sheet that folds in half until the two halves are a
                   small gap apart. Close layers: tests whether a method merges
                   them as the gap closes.

Protocol (DFAUST / DT4D style, as used by the 4D reconstruction papers):
    T = 17 frames per sequence; 5000 points per frame, sampled independently
    per frame and uniformly by area from that frame's GT mesh (no point
    correspondences across frames); unoriented (normals are returned for
    evaluation only, never as supervision); one similarity transform per
    SEQUENCE maps the union of all frames into [-0.9, 0.9]^3 (inside [-1, 1]^3,
    the same margin as the static pipeline, common/data.py). Normalising per
    frame would distort the motion. Everything is seeded.

Each GT mesh sequence has fixed connectivity (one faces array, vertices per
frame), so vertex trajectories are also available if needed.

    python -m fourd.data4d                    # writes out/fourd_data/ + previews
    python -m fourd.data4d --frames 0 8 16    # preview other frames
"""
import argparse, json, os

import numpy as np
import trimesh
from scipy.spatial import cKDTree

T_DEFAULT = 17
N_POINTS_DEFAULT = 5000
SCALE = 0.9


# ------------------------------------------------------------- mesh helpers

def grid_faces(nu, nv):
    """Two triangles per cell of an nu x nv vertex grid (row-major, u slow)."""
    i, j = np.meshgrid(np.arange(nu - 1), np.arange(nv - 1), indexing="ij")
    a = (i * nv + j).ravel(); b = a + 1; c = a + nv; d = c + 1
    return np.concatenate([np.stack([a, b, d], 1), np.stack([a, d, c], 1)])


def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _rot(axis, ang):
    return trimesh.transformations.rotation_matrix(ang, axis)[:3, :3]


# ---------------------------------------------------------------- sequences
# Each returns (verts (T, V, 3) in raw units, faces (F, 3), info dict).

def waving_flag(T=T_DEFAULT, length=1.2, height=0.8, amp=0.14, waves=1.5,
                nu=72, nv=48):
    """Sheet in the x-y plane, pole along x = 0 (that edge never moves).

    z(x, y, t) = amp * (x / length) * sin(k x - 2 pi t + 0.6 y),  k = 2 pi waves / length

    The amplitude grows linearly from the pole, so the fixed edge has z = 0 in
    every frame and the wave travels away from it. t = i / T covers one period
    without repeating frame 0.
    """
    x = np.linspace(0.0, length, nu)
    y = np.linspace(-height / 2, height / 2, nv)
    X, Y = np.meshgrid(x, y, indexing="ij")
    k = 2 * np.pi * waves / length
    V = []
    for i in range(T):
        t = i / T
        Z = amp * (X / length) * np.sin(k * X - 2 * np.pi * t + 0.6 * Y)
        V.append(np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1))
    return np.stack(V), grid_faces(nu, nv), {"fixed_edge": "x = min"}


def moving_torus(T=T_DEFAULT, R=0.35, r=0.12):
    """Rigid motion: translate along x, rise and fall in z, rotate about y and x."""
    base = trimesh.creation.torus(major_radius=R, minor_radius=r,
                                  major_sections=96, minor_sections=48)
    V0 = np.asarray(base.vertices)
    V = []
    for i in range(T):
        s = i / (T - 1)
        Rm = _rot([0, 1, 0], 0.5 * np.pi * s) @ _rot([1, 0, 0], 0.25 * np.pi * np.sin(np.pi * s))
        tr = np.array([0.7 * s - 0.35, 0.0, 0.12 * np.sin(2 * np.pi * s)])
        V.append(V0 @ Rm.T + tr)
    return np.stack(V), np.asarray(base.faces), {"motion": "rigid"}


def cube_flap(T=T_DEFAULT, cube=0.5, flap_h=0.45, flap_w=0.36,
              theta_max=np.deg2rad(70.0), nx=36, ns=48):
    """Static cube plus a flap rising from the middle of its top face.

    The flap's bottom edge lies on the top face along y = 0 (a T-junction: three
    sheets meet along that line, as in MPF Fig. 3 / static cube_sheet). It bends
    inextensibly: the tangent angle grows linearly with arc length s,
    phi(s) = theta(t) s / flap_h, so

        y(s) = (1 - cos(c s)) / c,   z(s) = top + sin(c s) / c,   c = theta / flap_h

    with theta(t) = theta_max sin(2 pi i / T). theta_max < 90 deg keeps the flap
    above the top face (z increases along s), so it never touches the cube.
    """
    box = trimesh.creation.box(extents=[cube] * 3)
    box = box.subdivide_to_size(cube / 24)
    if isinstance(box, tuple):
        box = trimesh.Trimesh(*box, process=False)
    Vc, Fc = np.asarray(box.vertices), np.asarray(box.faces)
    top = cube / 2
    xs = np.linspace(-flap_w / 2, flap_w / 2, nx)
    ss = np.linspace(0.0, flap_h, ns)
    X, S = np.meshgrid(xs, ss, indexing="ij")
    Ff = grid_faces(nx, ns) + len(Vc)
    V = []
    for i in range(T):
        th = theta_max * np.sin(2 * np.pi * i / T)
        c = th / flap_h
        if abs(c) < 1e-8:
            Yf, Zf = np.zeros_like(S), top + S
        else:
            Yf, Zf = (1 - np.cos(c * S)) / c, top + np.sin(c * S) / c
        Vf = np.stack([X.ravel(), Yf.ravel(), Zf.ravel()], 1)
        V.append(np.concatenate([Vc, Vf]))
    info = {"n_cube_verts": len(Vc), "n_cube_faces": len(Fc),
            "theta_max_deg": float(np.rad2deg(theta_max))}
    return np.stack(V), np.concatenate([Fc, Ff]), info


def folding_sheet(T=T_DEFAULT, half=0.8, width=0.6, b=0.03, ns=96, nzone=32, nw=40):
    """Sheet folding in half about the line x = 0 until the halves are 4b/pi apart.

    Inextensible, parametrised by arc length s in [-half, half]. The tangent angle
    phi(s) is 0 on the left half, alpha(t) on the right half, and ramps linearly
    across the fold zone |s| < b. At alpha = pi the zone is a semicircle of
    radius 2b/pi and the two halves are parallel, 4b/pi apart (mid-surface to
    mid-surface). alpha(t) = pi smoothstep(i / (T - 1)): flat at frame 0, fully
    folded at frame T-1. The left half never moves.
    """
    # piecewise-uniform arc length: fine inside the fold zone, coarse outside,
    # no sliver cells where the two spacings meet
    n_side = ns // 2
    s = np.concatenate([np.linspace(-half, -b, n_side, endpoint=False),
                        np.linspace(-b, b, nzone, endpoint=False),
                        np.linspace(b, half, n_side)])
    fine = np.linspace(-half, half, 20001)
    w = np.linspace(-width / 2, width / 2, nw)
    V = []
    for i in range(T):
        alpha = np.pi * smoothstep(i / (T - 1))
        phi = alpha * np.clip((fine + b) / (2 * b), 0.0, 1.0)
        ds = fine[1] - fine[0]
        # arc-length integration, trapezoid, anchored at s = -b (start of the fold)
        cx = np.concatenate([[0], np.cumsum(0.5 * (np.cos(phi[1:]) + np.cos(phi[:-1])) * ds)])
        cz = np.concatenate([[0], np.cumsum(0.5 * (np.sin(phi[1:]) + np.sin(phi[:-1])) * ds)])
        x0, z0 = np.interp(-b, fine, cx), np.interp(-b, fine, cz)
        xs, zs = np.interp(s, fine, cx) - x0 - b, np.interp(s, fine, cz) - z0
        Xs, W = np.meshgrid(xs, w, indexing="ij")
        Zs, _ = np.meshgrid(zs, w, indexing="ij")
        V.append(np.stack([Xs.ravel(), W.ravel(), Zs.ravel()], 1))
    info = {"fold_zone_b": b, "final_gap_raw": 4 * b / np.pi,
            "n_s": len(s), "n_w": nw}
    return np.stack(V), grid_faces(len(s), nw), info


SEQUENCES = {
    "waving_flag": waving_flag,
    "moving_torus": moving_torus,
    "cube_flap": cube_flap,
    "folding_sheet": folding_sheet,
}


# ------------------------------------------------------------ normalisation

def sequence_transform(verts, scale=SCALE):
    """One centre and scale for the whole sequence: the union of all frames'
    vertices is centred on its bounding-box centre and fitted into
    [-scale, scale]^3. Returns (center (3,), factor) with v_norm = (v - c) * factor."""
    flat = verts.reshape(-1, 3)
    c = (flat.min(0) + flat.max(0)) / 2.0
    return c, scale / np.abs(flat - c).max()


def make_sequence(name, T=T_DEFAULT, folding_gap=0.04):
    """Normalised GT meshes. Returns dict: verts (T,V,3), faces (F,3), center,
    factor (raw -> normalised), info.

    folding_gap: target gap between the folded halves of folding_sheet in the
    final frame, in normalised units (the fold radius is solved for it).
    """
    if name not in SEQUENCES:
        raise KeyError(f"unknown sequence {name!r}; choose from {list(SEQUENCES)}")
    if name == "folding_sheet":
        # gap_norm = factor * 4b/pi and factor barely depends on b: two passes
        V, F, info = folding_sheet(T)
        _, k = sequence_transform(V)
        V, F, info = folding_sheet(T, b=folding_gap * np.pi / (4 * k))
    else:
        V, F, info = SEQUENCES[name](T)
    c, k = sequence_transform(V)
    Vn = (V - c) * k
    info = dict(info)
    if name == "folding_sheet":
        info["final_gap"] = float(min_fold_gap(Vn[-1], info["n_s"], info["n_w"]))
    return {"name": name, "verts": Vn, "faces": F, "center": c, "factor": float(k),
            "info": info}


def min_fold_gap(v_last, n_s, n_w, margin=0.15):
    """Smallest distance from the right half to the left half in the folded frame,
    ignoring the fold zone (vertices within `margin` of the crease in x on the
    flat parametrisation). Measured on vertices, so it is an upper bound."""
    g = v_last.reshape(n_s, n_w, 3)
    left, right = g[: n_s // 2 - 2], g[n_s // 2 + 2:]
    xl = left[..., 0]; xr = right[..., 0]
    xmax = max(xl.max(), xr.max())
    L = left[xl < xmax - margin].reshape(-1, 3)
    Rr = right[xr < xmax - margin].reshape(-1, 3)
    return cKDTree(L).query(Rr)[0].min()


def frame_meshes(seq):
    return [trimesh.Trimesh(v, seq["faces"], process=False) for v in seq["verts"]]


# ---------------------------------------------------------------- sampling

def load_sequence(name, T=T_DEFAULT, n_points=N_POINTS_DEFAULT, seed=0, noise=0.0,
                  flap_share=None):
    """The 4D analogue of common.data.load_shape.

    Returns dict with:
        points  (T, N, 3) float32  unoriented input, frame t sampled from mesh t
        normals (T, N, 3) float32  GT face normals, EVALUATION ONLY
        meshes  list of T trimesh   GT, normalised
        times   (T,) float32        t_i = i / (T - 1) in [0, 1]
        plus verts, faces, center, factor, info from make_sequence.

    Frame t is sampled with its own generator seeded by (seed, t), so changing T
    or the number of points does not reshuffle the other frames.

    flap_share: cube_flap only, FOR DEBUGGING. Uniform-by-area sampling (the
    default, None) gives the flap ~10% of the points; a value in (0, 1) samples
    that fraction from the flap and the rest from the cube, each by area. Not
    part of the protocol: results with it are not comparable.
    """
    if flap_share is not None and name != "cube_flap":
        raise ValueError("flap_share applies to cube_flap only")
    if flap_share is not None and not 0.0 < flap_share < 1.0:
        raise ValueError("flap_share must be in (0, 1)")
    seq = make_sequence(name, T)
    meshes = frame_meshes(seq)
    P, N = [], []
    for t, m in enumerate(meshes):
        rng = np.random.default_rng([seed, t])
        if flap_share is None:
            pts, fid = trimesh.sample.sample_surface(m, n_points, seed=rng)
        else:
            nf = seq["info"]["n_cube_faces"]
            n_flap = int(round(flap_share * n_points))
            parts = []
            for faces, k, off in ((m.faces[:nf], n_points - n_flap, 0),
                                  (m.faces[nf:], n_flap, nf)):
                sub = trimesh.Trimesh(m.vertices, faces, process=False)
                p_, f_ = trimesh.sample.sample_surface(sub, k, seed=rng)
                parts.append((p_, f_ + off))
            pts = np.concatenate([parts[0][0], parts[1][0]])
            fid = np.concatenate([parts[0][1], parts[1][1]])
        if noise > 0:
            pts = pts + rng.normal(0.0, noise, pts.shape)
        P.append(pts); N.append(m.face_normals[fid])
    seq.update({"points": np.asarray(P, np.float32), "normals": np.asarray(N, np.float32),
                "meshes": meshes,
                "times": np.linspace(0.0, 1.0, T, dtype=np.float32),
                "seed": seed, "noise": noise, "flap_share": flap_share})
    return seq


def point_mesh_distance(points, mesh, k=64):
    """Distance from each point to the mesh, without rtree.

    Exact point-triangle distances to the k triangles with the nearest centroids.
    Missing the true nearest triangle can only make the result LARGER, so a
    small value proves the point is on the mesh (an upper bound, not a lower one).
    """
    tri = mesh.triangles
    k = min(k, len(tri))
    _, idx = cKDTree(tri.mean(1)).query(points, k=k)
    idx = idx.reshape(len(points), k)
    q = np.repeat(points, k, axis=0)
    cp = trimesh.triangles.closest_point(tri[idx.ravel()], q)
    return np.linalg.norm(cp - q, axis=1).reshape(len(points), k).min(1)


# -------------------------------------------------------------- write + show

def save_sequence(seq, outdir):
    """<outdir>/<name>/gt_XX.ply, points_XX.ply, <name>.npz, meta.json."""
    d = os.path.join(outdir, seq["name"]); os.makedirs(d, exist_ok=True)
    for t, m in enumerate(seq["meshes"]):
        m.export(os.path.join(d, f"gt_{t:02d}.ply"))
        trimesh.PointCloud(seq["points"][t]).export(os.path.join(d, f"points_{t:02d}.ply"))
    np.savez_compressed(os.path.join(d, f"{seq['name']}.npz"),
                        points=seq["points"], normals=seq["normals"],
                        verts=seq["verts"].astype(np.float32), faces=seq["faces"],
                        times=seq["times"], center=seq["center"], factor=seq["factor"])
    meta = {"name": seq["name"], "T": len(seq["meshes"]),
            "n_points": int(seq["points"].shape[1]), "seed": seq["seed"],
            "noise": seq["noise"], "flap_share": seq.get("flap_share"),
            "factor": seq["factor"],
            "center": [float(v) for v in seq["center"]],
            "n_verts": int(seq["verts"].shape[1]), "n_faces": int(len(seq["faces"])),
            "bound": float(np.abs(seq["verts"]).max()),
            "info": {k: (float(v) if isinstance(v, (np.floating, float)) else v)
                     for k, v in seq["info"].items()}}
    json.dump(meta, open(os.path.join(d, "meta.json"), "w"), indent=2)
    return meta


def render_previews(seqs, path, frames=(0, 4, 8, 12, 16), points=False):
    """One row per sequence, one column per frame: shaded GT mesh (or the input
    points), all in the same [-1, 1]^3 box so the motion is visible."""
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    fig = plt.figure(figsize=(3.0 * len(frames), 3.0 * len(seqs)))
    light = np.array([0.3, -0.5, 0.8]); light /= np.linalg.norm(light)
    for r, seq in enumerate(seqs):
        for c, t in enumerate(frames):
            ax = fig.add_subplot(len(seqs), len(frames), r * len(frames) + c + 1,
                                 projection="3d")
            if points:
                p = seq["points"][t]
                ax.scatter(p[:, 0], p[:, 1], p[:, 2], s=0.3, c=p[:, 2],
                           cmap="viridis", vmin=-1, vmax=1, linewidths=0)
            else:
                m = seq["meshes"][t]
                shade = 0.35 + 0.65 * np.abs(m.face_normals @ light)  # two-sided
                col = np.stack([0.55 * shade, 0.70 * shade, 0.90 * shade, np.ones_like(shade)], 1)
                ax.add_collection3d(Poly3DCollection(m.triangles, facecolors=col,
                                                     linewidths=0))
            ax.set_xlim(-1, 1); ax.set_ylim(-1, 1); ax.set_zlim(-1, 1)
            ax.set_box_aspect((1, 1, 1)); ax.view_init(elev=22, azim=-60)
            ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
            if r == 0:
                ax.set_title(f"frame {t}", fontsize=10)
            if c == 0:
                ax.text2D(-0.05, 0.5, seq["name"], transform=ax.transAxes,
                          rotation=90, va="center", ha="right", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="out/fourd_data")
    ap.add_argument("--T", type=int, default=T_DEFAULT)
    ap.add_argument("--points", type=int, default=N_POINTS_DEFAULT)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--noise", type=float, default=0.0)
    ap.add_argument("--frames", type=int, nargs="+", default=None)
    ap.add_argument("--only", nargs="+", default=list(SEQUENCES))
    ap.add_argument("--flap_share", type=float, default=None,
                    help="cube_flap only, debugging: fraction of points on the flap "
                         "(default: uniform by area, ~0.1)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    seqs = []
    for name in a.only:
        seq = load_sequence(name, a.T, a.points, a.seed, a.noise,
                            a.flap_share if name == "cube_flap" else None)
        meta = save_sequence(seq, a.out)
        d = point_mesh_distance(seq["points"][0], seq["meshes"][0])
        print(f"{name:14s} T={meta['T']} N={meta['n_points']} verts={meta['n_verts']} "
              f"faces={meta['n_faces']} bound={meta['bound']:.3f} "
              f"max point-mesh dist (frame 0)={d.max():.1e} info={meta['info']}")
        seqs.append(seq)
    frames = a.frames or sorted({0, a.T // 4, a.T // 2, 3 * a.T // 4, a.T - 1})
    render_previews(seqs, os.path.join(a.out, "preview_meshes.png"), frames)
    render_previews(seqs, os.path.join(a.out, "preview_points.png"), frames, points=True)
    print(f"previews: {a.out}/preview_meshes.png, {a.out}/preview_points.png")


if __name__ == "__main__":
    main()
