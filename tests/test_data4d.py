"""Tests for the 4D sequences (fourd/data4d.py).

    python -m pytest tests/test_data4d.py -q
"""
import numpy as np
import pytest

from fourd.data4d import (SEQUENCES, load_sequence, make_sequence, point_mesh_distance,
                          sequence_transform)

T, N = 17, 5000


@pytest.fixture(scope="module")
def seqs():
    return {name: load_sequence(name) for name in SEQUENCES}


@pytest.mark.parametrize("name", list(SEQUENCES))
def test_frame_count_and_shapes(seqs, name):
    s = seqs[name]
    assert s["points"].shape == (T, N, 3) and s["points"].dtype == np.float32
    assert s["normals"].shape == (T, N, 3)
    assert len(s["meshes"]) == T and s["verts"].shape[0] == T
    assert np.allclose(s["times"], np.linspace(0, 1, T))
    # fixed connectivity: every frame uses the same faces
    assert all(np.array_equal(m.faces, s["faces"]) for m in s["meshes"])


@pytest.mark.parametrize("name", list(SEQUENCES))
def test_normalisation_is_per_sequence(seqs, name):
    """The union of all frames fills [-0.9, 0.9]^3 exactly once, with one
    transform for the whole sequence (re-normalising is the identity)."""
    s = seqs[name]
    assert abs(np.abs(s["verts"]).max() - 0.9) < 1e-9
    assert np.abs(s["points"]).max() <= 0.9 + 1e-6
    c, k = sequence_transform(s["verts"])
    assert np.allclose(c, 0.0, atol=1e-9) and abs(k - 1.0) < 1e-9


def test_motion_survives_normalisation(seqs):
    """Per-frame normalisation would re-centre the torus in every frame; per-
    sequence normalisation keeps its travel."""
    cen = seqs["moving_torus"]["verts"].mean(1)
    assert np.linalg.norm(cen[-1] - cen[0]) > 0.5


@pytest.mark.parametrize("name", list(SEQUENCES))
def test_points_lie_on_their_gt_mesh(seqs, name):
    """Every frame's points are on that frame's mesh. point_mesh_distance is an
    upper bound on the true distance, so a small value is a proof."""
    s = seqs[name]
    for t in range(T):
        d = point_mesh_distance(s["points"][t][::5], s["meshes"][t])
        assert d.max() < 1e-6, (name, t, d.max())


def test_points_are_not_from_another_frame(seqs):
    """Frame 0's torus points are far from frame 8's mesh. Lower bound: distance
    to the nearest vertex minus the longest edge (every point of a triangle lies
    within its longest edge of one of its vertices)."""
    from scipy.spatial import cKDTree
    s = seqs["moving_torus"]
    m8 = s["meshes"][8]
    max_edge = m8.edges_unique_length.max()
    lower = cKDTree(m8.vertices).query(s["points"][0])[0] - max_edge
    assert np.median(lower) > 0.05


def test_seeded():
    a = load_sequence("waving_flag", seed=0)["points"]
    b = load_sequence("waving_flag", seed=0)["points"]
    c = load_sequence("waving_flag", seed=1)["points"]
    assert np.array_equal(a, b) and not np.allclose(a, c)


def test_waving_flag_pole_is_fixed(seqs):
    v = seqs["waving_flag"]["verts"]
    pole = np.isclose(v[0, :, 0], v[0, :, 0].min())
    assert pole.sum() > 10
    assert np.allclose(v[:, pole], v[0, pole], atol=1e-12)
    assert np.abs(v[:, ~pole] - v[0, ~pole]).max() > 0.05      # the rest moves


def test_moving_torus_is_rigid(seqs):
    s = seqs["moving_torus"]
    e = s["meshes"][0].edges_unique
    L = np.linalg.norm(s["verts"][:, e[:, 0]] - s["verts"][:, e[:, 1]], axis=-1)
    assert np.allclose(L, L[0], atol=1e-9)


def test_cube_flap_cube_static_flap_above_top(seqs):
    s = seqs["cube_flap"]
    nc = s["info"]["n_cube_verts"]
    v = s["verts"]
    assert np.allclose(v[:, :nc], v[0, :nc], atol=1e-12)
    top = v[0, :nc, 2].max()
    assert v[:, nc:, 2].min() >= top - 1e-9          # never dips into the cube
    assert np.abs(v[:, nc:, 1]).max() > 0.1          # and it does flap


def test_folding_sheet_flat_then_nearly_touching(seqs):
    s = seqs["folding_sheet"]
    v = s["verts"]
    assert np.ptp(v[0, :, 2]) < 1e-9                  # frame 0 is flat
    assert 0.03 < s["info"]["final_gap"] < 0.05       # target 0.04
    # the left half (smallest x in frame 0) never moves
    left = v[0, :, 0] < v[0, :, 0].min() + 0.3
    assert np.allclose(v[:, left], v[0, left], atol=1e-9)


def test_folding_gap_is_configurable():
    g = make_sequence("folding_sheet", folding_gap=0.08)["info"]["final_gap"]
    assert abs(g - 0.08) < 0.01


def test_cube_flap_default_is_uniform_by_area(seqs):
    """Default: the flap gets its area share of the points (about 10%)."""
    s = seqs["cube_flap"]
    nc = s["info"]["n_cube_verts"]
    flap_z = s["verts"][0, nc:, 2].min()
    on_flap = (s["points"][0][:, 2] > flap_z + 1e-6).mean()
    m = s["meshes"][0]
    area_share = m.area_faces[s["info"]["n_cube_faces"]:].sum() / m.area
    assert abs(on_flap - area_share) < 0.02 and on_flap < 0.2


def test_cube_flap_flap_share_option():
    s = load_sequence("cube_flap", flap_share=0.5)
    nc = s["info"]["n_cube_verts"]
    for t in (0, 4, 12):
        top = s["verts"][t, :nc, 2].max()
        assert abs((s["points"][t][:, 2] > top + 1e-6).mean() - 0.5) < 0.02
        assert point_mesh_distance(s["points"][t][::5], s["meshes"][t]).max() < 1e-6
    with pytest.raises(ValueError):
        load_sequence("waving_flag", flap_share=0.5)
