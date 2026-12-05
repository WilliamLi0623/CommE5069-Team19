# MetaWorld geometry: which point and which geom is which part of an object (2026-12-05)

Source: read from the MetaWorld source and XML at commit c822f28 (the version installed in the
`llf` environment on the cluster), read-only check.
`metaworld/envs/mujoco/sawyer_xyz/v2/sawyer_assembly_peg_v2.py`, `sawyer_hand_insert_v2.py`,
`metaworld/envs/assets_v2/sawyer_xyz/sawyer_assembly_peg.xml`, `objects/assets/assembly_peg.xml`,
`assembly_peg_dependencies.xml`.
For the numerical experiments see `codex-reports/wave3/continued/61-observation-audit/RESULT.md`
and `60-info-census/RESULT.md` (not part of this repository).

## Assembly (wrench onto peg)

Structure of the object: body `RoundNut` (free joint, initial pose rotated 90 degrees about the z axis)
has the body `asmbly_peg` below it, and all geoms and sites hang on `asmbly_peg`.
The positions in the table below are positions in the object's own frame (`model.geom_pos` / `model.site_pos`).

| Item | Type | Position in own frame | What it is |
|---|---|---|---|
| site `RoundNut` | site | (0, 0, 0) | **Center of the ring.** The success test and the reward use it |
| site `RoundNut-8` | site | (0, -0.13, 0) | **Grasp point on the handle.** The `wrench_pos` in the observation (entries 4-6 of the 39-dim vector) is this site |
| unnamed mesh `assembly_peg_ring` | visual only | (0, 0, 0) | The ring |
| mesh `assembly_peg_handle`, name `WrenchHandle` | visual only | (0, -0.13, 0) | The handle |
| unnamed cylinder, radius 0.012, half-length 0.05 | visual only | (0, -0.1, 0) | The rod between ring and handle |
| 8 unnamed capsules, radius 0.019, half-length 0.015 | collision | (+-0.048, 0, 0), (0, +-0.048, 0), (+-0.036, +-0.036, 0) | The ring (an octagon of capsules, centered on the ring center) |
| unnamed box, half-extents (0.019, 0.038, 0.016) | collision | (0, -0.13, 0) | The handle |
| unnamed cylinder, radius 0.012, half-length 0.05 | collision | (0, -0.1, 0) | The rod |

- Visual-only geoms: `contype=0`, `conaffinity=0`, `group=1`. Collision geoms: `contype=1`, `conaffinity=1`, `group=4`.
- In the initial pose the object's own -y direction points along the world +x direction, so
  `wrench_pos` - ring center = (0.13, 0, 0) (measured: identical in all 30 instances).
- **The ring center can be computed from the 39-dim observation alone**: ring center = `wrench_pos` + R(q)·(0, 0.13, 0),
  where q is the four numbers at observation entries 7-10, in the order (w, x, y, z).
- Success test: the horizontal distance from the ring center to the goal point is < 0.02, and the goal point is
  higher than the ring center. The goal point (`_target_pos`, shown as `peg_pos` in the observation) is the top of the
  peg; the peg body's position is 0.05 below the goal point.
- The object's initial position is the same in every instance (`obj_low = obj_high = (0, 0.6, 0.02)`); only the goal
  position differs between instances. So the site `RoundNut` reads the same after every reset and looks as if it
  "does not update", but it does follow the object when it moves.
- The position of the site `pegTop` is written directly into `model.site_pos` at reset and is not recomputed afterwards,
  so at the moment of reset `data.site_xpos` holds the old value; it is correct only after one step.
- `info`: `obj_to_target` is always 0; `near_object` actually holds the orientation score (`reward_quat`), not "near the
  object"; `grasp_success` = grasp score >= 0.5.

## Hand-insert

- The object is the body `obj`, which has a single geom `objGeom` (a box, half-extent 0.02). The object position in the
  observation is the center of mass of the body. The goal is the site `goal`.
- Success: the distance from the object to the goal is <= 0.05. `near_object`: the distance from the fingertip center
  to the object is <= 0.03.
- `grasp_success` requires the object to be at least 2 cm above its initial position; while the object only slides
  along the table it stays 0.

## Quaternion order differs between tasks (all 50 tasks checked)

| Written as | Order | Number of tasks | Examples |
|---|---|---|---|
| `data.body(...).xquat` | (w, x, y, z) | 20 | assembly, hand-insert, box-close, hammer, basketball |
| scipy `Rotation.as_quat()` | (x, y, z, w) | 22 | pick-place, push, reach, door, peg-insertion-side |
| returns all zeros directly | no information | 7 | drawer-close, handle-press, window-open, etc. |
| returns a fixed (1, 0, 0, 0) | no information | 1 | coffee-button |

A single program meant to cover all tasks must convert the quaternion to one common order, per task, before reading it.

## How to find "which geom is which part" for any task

1. First read the task's environment class: `_get_pos_objects`, `_get_quat_objects`, `compute_reward` and
   `evaluate_state` state which site or body the observation reports and which point the success test uses.
2. For unnamed collision geoms, take their position in the object's own frame (`model.geom_pos`) and match it against the
   named visual meshes under the same body (the mesh name comes from `model.geom_dataid`): the ones at the same position
   are the same part.
3. When unsure, change the color of one geom to red (`model.geom_rgba[i]`) and render an image to look.
