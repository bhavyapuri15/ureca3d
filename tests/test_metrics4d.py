"""Tests for fourd/metrics4d.py.

    python -m pytest tests/test_metrics4d.py -q
"""
import numpy as np
import pytest
import trimesh

from fourd.metrics4d import (cd_l1, cd_l2, evaluate_sequence, fscore, nn_terms,
                             plot_flicker, sequence_unit_transform, summarize)

N = 20000


def plane(z=0.0, size=0.9, n=30):
    u = np.linspace(-size / 2, size / 2, n)
    X, Y = np.meshgrid(u, u, indexing="ij")
    V = np.stack([X.ravel(), Y.ravel(), np.full(X.size, z)], 1)
    F = []
    for i in range(n - 1):
        for j in range(n - 1):
            a, b, c, d = i * n + j, i * n + j + 1, (i + 1) * n + j, (i + 1) * n + j + 1
            F += [[a, b, d], [a, d, c]]
    return trimesh.Trimesh(V, np.array(F), process=False)


def test_chamfer_definitions_on_a_hand_case():
    """One point each, 0.1 apart: CD-L2 = 0.5 (0.01 + 0.01) = 0.01 (squared, no
    sqrt, DynoSurf/ONet), CD-L1 = 0.1."""
    a, b = np.zeros((1, 3)), np.array([[0.0, 0.0, 0.1]])
    n = np.array([[0.0, 0.0, 1.0]])
    da, dc, ca, cc = nn_terms(a, n, b, -n)
    assert np.isclose(cd_l2(da, dc), 0.01) and np.isclose(cd_l1(da, dc), 0.1)
    assert ca[0] == 1.0 and cc[0] == 1.0          # |cos|: orientation-free


def test_fscore_threshold_conventions():
    """The paper code counts d <= tau, our static metric d < tau."""
    d = np.array([0.005, 0.001])
    assert fscore(d, d, 0.005, inclusive=True)[0] == 1.0
    assert fscore(d, d, 0.005, inclusive=False)[0] == 0.5


def test_unit_transform_is_per_sequence():
    """One transform for the union of frames: two planes at z = 0 and z = 0.4
    give the same scale for both frames, fitting the union into [-0.5, 0.5]^3."""
    c, s = sequence_unit_transform([plane(0.0), plane(0.4)])
    assert np.allclose(c, [0, 0, 0.2]) and np.isclose(s, 0.5 / 0.45)


def test_constant_offset_has_error_but_no_flicker():
    """A reconstruction off by the same 0.01 in every frame: CD-L2 ~ 0.01^2,
    flicker ~ 0 -- flicker measures temporal inconsistency, not error."""
    T, h = 5, 0.01
    gt = [plane(0.0) for _ in range(T)]
    rec = [plane(h) for _ in range(T)]
    res = evaluate_sequence(rec, gt, n=N)
    s = res["unit"][1]
    for f in res["frames"]:
        assert abs(f["cd_l2"] - h ** 2) < 0.2 * h ** 2
        assert f["f_paper"] < 5.0                 # 0.01 > the 0.005 threshold
    S = summarize(res)
    assert S["flicker_l1_x1e3"] < 0.1 * (1e3 * h * s)


def test_jitter_on_a_static_object_is_flicker():
    """Rec alternates between z = +0.02 and -0.02 on a static plane: consecutive
    rec frames are 0.04 apart, GT frames 0 apart, so flicker ~ 0.04 (ours units)."""
    T, h = 6, 0.02
    gt = [plane(0.0) for _ in range(T)]
    rec = [plane(h if t % 2 == 0 else -h) for t in range(T)]
    res = evaluate_sequence(rec, gt, n=N)
    expect = 1e3 * 2 * h * res["unit"][1]
    for p in res["pairs"]:
        assert abs(p["flicker_l1_x1e3"] - expect) < 0.1 * expect


def test_empty_frames_score_zero_and_skip_their_pairs():
    T = 5
    gt = [plane(0.0) for _ in range(T)]
    rec = [plane(0.0) for _ in range(T)]
    rec[2] = None
    res = evaluate_sequence(rec, gt, n=N)
    assert res["frames"][2]["empty"] and res["frames"][2]["f_paper"] == 0.0
    assert np.isnan(res["pairs"][1]["flicker_l1_x1e3"])
    assert np.isnan(res["pairs"][2]["flicker_l1_x1e3"])
    S = summarize(res)
    assert S["empty_frames"] == 1 and S["F_worst"] == 0.0 and S["F_worst_frame"] == 2
    assert np.isfinite(S["flicker_l1_x1e3"])


def test_gt_against_itself_on_a_moving_sequence(tmp_path):
    """GT as the reconstruction (independent samples): high F, NC ~ 1, and flicker
    far below the real frame-to-frame motion. Needs the protocol's 100K samples:
    at 20K the sample spacing on the torus (~0.01) exceeds the 0.005 threshold
    and two samplings of the same surface score only F ~ 40."""
    from fourd.data4d import load_sequence
    seq = load_sequence("moving_torus", n_points=100)
    res = evaluate_sequence(seq["meshes"], seq["meshes"], n=100000)
    S = summarize(res)
    assert S["F_mean"] > 70 and S["NC"] > 0.97
    motion = np.mean([p["gt_cd_l1_x1e3"] for p in res["pairs"]])
    assert S["flicker_l1_x1e3"] < 0.05 * motion
    plot_flicker({"gt": res}, str(tmp_path / "flicker.png"), title="moving_torus")
    assert (tmp_path / "flicker.png").stat().st_size > 1000
