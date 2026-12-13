# Static MPF thin_plate slab experiments (Step 0 / D), 14 Dec 2026

Colab T4, branch 4d-mpf at fdce30d (first session at c65570b gave identical numbers
for every run it finished: seed 0 is deterministic). MPF, seed 0, 1500 iterations,
Marching Cubes at res 128, `experiments/slab_sweep.py`. L_align starts at 450
(0.3 x 1500), so gap@400 is before it and gap@500 just after.

gap = median distance between the first and last zero crossing of φ along normals
through 256 input points (input frame, [-1,1]³). Mesh thickness = p90 − p10 of the
reconstruction's offset from the GT along its normal (metric frame, [-0.5,0.5]³;
the target is < 0.005, the F threshold). Train s = training time on the T4.

## thin_plate

| δ | variant | gap @400 | @500 | @700 | @1500 | F | precision | recall | CD-L1 ×10³ | mesh thickness | #comp | train s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.05 | default | 0.056 | 0.108 | 0.120 | 0.125 | 54.4 | 38.7 | 91.4 | 23.25 | 0.164 | 2 | 466 |
| 0.02 | default | 0.083 | 0.119 | 0.111 | 0.110 | 53.8 | 38.7 | 88.1 | 20.54 | 0.147 | 1 | 412 |
| 0.01 | default | 0.074 | 0.110 | 0.110 | 0.116 | 56.8 | 40.8 | 93.3 | 21.81 | 0.157 | 1 | 520 |
| 0.005 | default | 0.075 | 0.113 | 0.108 | 0.098 | 51.9 | 37.8 | 83.0 | 20.44 | 0.132 | 2 | 497 |
| 0.05 | off-surface | 0.053 | 0.082 | 0.093 | 0.090 | 51.7 | 36.5 | 88.7 | 20.43 | 0.112 | 3 | 577 |
| 0.01 | off-surface (1 + 2) | 0.070 | 0.102 | 0.103 | 0.107 | 51.5 | 36.8 | 85.8 | 23.50 | 0.167 | 1 | 556 |

off-surface = `offsurf=0.5`: B/2 extra far-field samples 2δ .. 0.2 off the data along
PCA normals, added to the L_phase / L_far set.

## Checks (default δ 0.05 vs the highest-F thin_plate setting, δ 0.01)

| shape | δ | F | precision | recall | CD-L1 ×10³ | #comp | train s |
|---|---|---|---|---|---|---|---|
| torus | 0.05 | 61.7 | 48.7 | 84.3 | 23.08 | 1 | 439 |
| torus | 0.01 | 60.7 | 48.3 | 81.7 | 22.66 | 1 | 501 |
| cube_sheet | 0.05 | 75.2 | 65.2 | 88.8 | 12.64 | 1 | 438 |
| cube_sheet | 0.01 | 83.0 | 76.4 | 90.7 | 9.96 | 2 | 491 |

Gap and mesh thickness are not meaningful for torus / cube_sheet (closed parts are
crossed twice legitimately), so they are left out here.
