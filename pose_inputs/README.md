# F2G-Pose input preparation (teammate 1, CPU only)

Tools that turn ROPE (Omni6DPose) frames into F2G-Pose inputs and evaluation subsets.
No GPU, torch, model weights or `f2g_pose` install is needed: only `cutoop`, numpy,
Pillow and OpenCV with OpenEXR. The upstream repository `models/F2G-Pose/` is not modified.

```bash
python3 -m pytest pose_inputs/tests -q
```

## 1. Official ROPE example: input format

Source: `models/F2G-Pose/examples/rope/` (ROPE sequence `000157`, frame `000800_`,
object `real-teapot_002`, mask id 1). All 12 files match its `SHA256SUMS`.

| Input | Format | Notes |
|---|---|---|
| `rgb.png` | 640×360 uint8, RGB order | `cutoop` reads BGR with OpenCV and flips it |
| `depth.npy` | 640×360 **float32, meters**, `--depth-scale 1` | Raw ROPE `depth.exr` is already in meters. 0 = invalid (11,578 px here, 5 %) |
| `mask.png` | 640×360 uint8, values {0, 255}, **one object** | From the ROPE GT instance mask `mask.exr` (pixel value = `mask_id`), not from SAM (`mask_sam.npz`) |
| `K.txt` | 3×3 float | `meta.json` gives intrinsics for **1280×720**; they are scaled ×0.5 to the RGB size. An aspect mismatch is an error |
| GT pose | `meta.json`: `quaternion_wxyz`, `translation` (m), `bbox_side_len` (m) | Object-to-camera transform. Symmetry comes from `Meta/real_obj_meta.json` |
| Eval manifest | JSONL `{class_label, class_name, frame, mask_id, object_id}`, sorted keys, compact | Read by `f2g-pose eval --manifest`. Eval reads the **raw** ROPE files, not the PNG/NPY |

## 2. Reproducible sample (RGB, metric depth, intrinsics, mask)

```bash
python3 pose_inputs/rope_tools.py sample \
  --data-root models/F2G-Pose/examples/rope/raw/ROPE \
  --frame 000157/000800_ --object-id real-teapot_002 --mask-id 1 \
  --out pose_inputs/artifacts/rope/teapot_sample
```

Output: `artifacts/rope/teapot_sample/` with the same files as upstream, plus:
- `gt.json`: the GT pose;
- `checks.json`: the checks, the raw intrinsics, the source file hashes and the pixel hashes;
- `SHA256SUMS`.

Verification against the upstream example:
- `depth.npy`, `K.txt`, `input.json` and `sample_manifest.jsonl` are **byte-identical**.
- `rgb.png` and `mask.png` have **identical pixels** but different PNG bytes: PNG compression depends on the Pillow version (here 13.0.0). This is why `checks.json` also stores `pixel_sha256`.

Checks applied to every object. A failure is an error, never a silent skip.
- **Shapes and types:** RGB, depth and mask have the same H×W. RGB is uint8 with 3 channels.
- **Units and alignment:** the median depth inside the mask must be within one object size of the GT z. Teapot: 0.663 m vs 0.680 m.
- **Mask/pose/K alignment:** the GT centre projected with K falls inside the mask box (with a 25 % margin).
- **Plausibility:** more than 50 mask pixels, maximum depth under 20 m, and `is_valid=true` in the metadata.

## 3. Small ROPE evaluation subset + manifest

```bash
python3 pose_inputs/rope_tools.py subset \
  --data-root <ROPE root> --object-meta <Meta/real_obj_meta.json> \
  --every 50 --max-frames-per-sequence 4 --sequences 000157 \
  --out pose_inputs/artifacts/rope/<subset name>
```

Selection is deterministic: sorted sequences, every Nth sorted frame, all objects in each kept frame. `--every 50` matches F2G's "historical" ROPE protocol.

Outputs:
- `sample_manifest.jsonl`: the eval input;
- `excluded.jsonl`: every rejected object or frame, with its reason;
- `gt.jsonl`: the GT pose and checks of each object;
- `subset_info.json`: the rule, counts, SHA-256 of every source file, `is_full_test: false` and the exact `f2g-pose eval` command;
- `SHA256SUMS`.

**Done so far:** `artifacts/rope/subset_bundled/` uses the only frame we have, which contains 4 objects (teapot, tooth_paste, watermelon, mango), all valid, 0 excluded. Its manifest is **byte-identical to `f2g_pose.data.build_manifest(..., 'rope', 'full')`**.

**Planned 2-scene subset:** scenes `000000` (4 classes) and `000241` (6 classes) are 2 of the 10 scenes of the Colab run `f2g-pose-pytorch-bf16__rope-historical-20261128-143928` (Tesla T4). That run evaluated 185 frames and 872 objects with 0 exclusions; its manifest, SHA-256 `4f6a6746…`, is saved in `reference/colab_rope_historical_20261128/`. Those 2 scenes are 37 frames and 186 objects in that manifest.

```bash
python3 pose_inputs/fetch_rope_scenes.py --scenes 000000 000241 --out data/rope
python3 pose_inputs/rope_tools.py subset --data-root data/rope/ROPE \
  --object-meta models/F2G-Pose/examples/rope/raw/Meta/real_obj_meta.json \
  --every 50 --out pose_inputs/artifacts/rope/subset_2scenes
python3 pose_inputs/rope_tools.py compare pose_inputs/artifacts/rope/subset_2scenes/sample_manifest.jsonl \
  pose_inputs/reference/colab_rope_historical_20261128/candidate_manifest.jsonl
```

**Disk space:** after the checks, `data/rope/` keeps only the 37 frames of the subset (148 files, 22 MB), plus `downloads/SHA256SUMS` and `data_links.json`. The zips and the other frames were deleted. `f2g-pose eval --manifest`, `compare` and `compare-gt` still work.

`subset` picks frames by their **position** in each scene's frame list. On a pruned folder, `--every 50` would take every 50th of the kept frames and silently return a much smaller subset. To prevent this:
- Prune with `rope_tools.py prune --data-root data/rope/ROPE --manifest <manifest>` (add `--dry-run` to preview). It deletes only the frames the manifest does not use, refuses to delete anything if a manifest frame is missing, and writes `<scene>/PRUNED.json`.
- With that marker present, `subset --every N>1` (or `--max-frames-per-sequence`) **stops with an error**. `--every 1` still works and rebuilds the same manifest from the kept frames.
- `fetch_rope_scenes.py` removes the marker after re-downloading a full scene.

The current `data/rope/ROPE/000000` and `000241` folders have this marker, with `frames_before` = 872 and 913.

`--every 50` matches F2G's ROPE "historical" protocol. `compare` checks that our manifest equals the Colab manifest restricted to the same scenes.

**Result (2026-11-29):** `artifacts/rope/subset_2scenes/` has 37 frames and 186 objects, with 0 excluded and 0 failed checks. 25 objects have warnings: their GT centre falls just outside a partly hidden mask, or the frame has far background pixels (up to 26 m). They are kept, as F2G keeps them.

Compared with the Drive data used by the Colab run:
- **Manifest:** identical to the Colab manifest restricted to those 2 scenes, line by line (186/186).
- **Ground truth:** `compare-gt` rebuilds `gt_affine` and `gt_size` from our `meta.json` exactly as `PoseDataset` does. All 186 match bit for bit what the Colab run saved in `parts/000000-000002.npz` and `parts/000013-000017.npz`, downloaded into `reference/…/parts/` (max diff 0.0). Labels match too.
- **Not proven:** byte identity of `color.png`, `depth.exr` and `mask.exr` with `rope_10scenes.tar`. That would need the 5.6 GB tar; the Colab run saves no hash of the RGB or depth inputs. The SHA-256 of our files is in `subset_info.json` and of the zips in `data/rope/downloads/SHA256SUMS`.

```bash
python3 pose_inputs/rope_tools.py compare-gt --data-root data/rope/ROPE \
  --reference pose_inputs/reference/colab_rope_historical_20261128/candidate_manifest.jsonl \
  --parts pose_inputs/reference/colab_rope_historical_20261128/parts --sequences 000000 000241
```

Check rules: **failures** (shape mismatch; masked depth more than one object size from GT z; GT centre farther from the mask box than the object's projected size; `is_valid=false`) block `sample` and are listed under `flagged` in `subset_info.json`. **Warnings** (centre just outside the mask box, far background depth, mask under 50 px) are recorded in `gt.jsonl` and never exclude an object. The subset excludes only what F2G excludes.

**Earlier limitation:** one frame is too small to be a real subset. A larger one needs ROPE scenes, which have not been downloaded. Source: Omni6DPose Dropbox, with per-scene links in `data_links.json` of `github.com/Omni6DPose/Omni6DPoseAPI`. There are 363 scenes of about 500 MB each (meta, color, depth, mask, mask_sam), plus `Meta` (about 4 MB). There is no login and **no published checksum**: our SHA-256 values record provenance, not authenticity. No dataset licence is stated, so the frames must not be redistributed publicly.

Tests (`tests/test_rope_tools.py`, 13 cases):
- the upstream example is reproduced;
- every object is accounted for, and the result is deterministic;
- a missing file is recorded in `excluded.jsonl`;
- a truncated EXR is rejected;
- a wrong mask id is rejected;
- depth in millimetres is caught;
- a shifted mask is caught;
- an intrinsics/RGB aspect mismatch is caught;
- an object absent from the object metadata is excluded;
- a modified file is detected by `verify`;
- `prune` keeps only manifest frames, blocks re-sampling, and refuses when a manifest frame is missing.

## 4. AgiBot: a real RGB-D stream for F2G (no accuracy)

**Answer:** yes for a **run-only stream**: timing, energy and a qualitative pose. **No for accuracy**: there are no object masks and no object 6D poses.

Source: HuggingFace `agibot-world/AgiBotWorld2026` (CC BY-NC-SA 4.0, no login needed). One episode was downloaded: `PhysicalReasoning/opensourcev4-20261001/lerobot/task_69701/01`, episode 0. It is 1,525 frames at 30 fps (50.8 s): a robot puts tools into a toolbox and closes it. Only the meta files, the parquet, `top_head` (6.4 MB) and `head_depth` (184 MB) were fetched, about 206 MB. They are in `data/agibot/` (ignored by git), with hashes in `data/agibot/SHA256SUMS`.

```bash
python3 pose_inputs/agibot_tools.py audit  --root data/agibot/task_69701/01 --episode 0 \
  --out pose_inputs/artifacts/agibot/audit/agibot_audit.json
python3 pose_inputs/agibot_tools.py sample --root data/agibot/task_69701/01 --episode 0 \
  --frame 1091 --baseline -0.035 --out pose_inputs/artifacts/agibot/toolbox_sample
```

| Check | Finding (episode 0) |
|---|---|
| RGB | `top_head`, AV1, 640×400, 1,525 frames. The intrinsics (`intrinsic_head_front_rgb`) include distortion (k1 = −0.028). The sample image is undistorted |
| Depth format | `head_depth`: **one 16-bit grayscale PNG per MP4 sample** (`gray16be`, 640×400). **OpenCV silently truncates it to 8 bits**, so `mp4_samples.py` reads the raw PNG samples instead |
| Depth units | **Millimetres** (inferred): valid values 397–1,444 (1st–99th percentile), median 745, i.e. a table at about 0.75 m. Not stated by the dataset |
| Invalid depth | 0 (about 14 % of pixels) and 65535 (about 0.01 %) |
| Time sync | RGB and depth have the same frame count and identical container timestamps (every 1/30 s). **Capture-time sync is not published** and cannot be checked |
| Intrinsics | Per episode in `meta/info.json` → `camera_parameters[<episode>]`. RGB and depth share one serial number (`CPBHA530009P`) but have different intrinsics (fx 303.4 vs 318.3) |
| RGB/depth alignment | **Depth is not registered to the RGB image**, and **no extrinsics are published**. Fitted model: depth camera = RGB camera shifted along x, with an **estimated baseline of −3.5 cm** and no rotation. Mean distance from depth edges to RGB edges: 2.4 px → **1.5 px** over 5 frames; 3.7 → 1.4 px on the sample |
| Object labels | `affordance_annotations` boxes are **generated by a VLM (`qwen3.7-plus`)**, with free-text targets. No masks, no object 6D pose. Robot joint/effector states are not object poses |

**Paired F2G sample** (`artifacts/agibot/toolbox_sample/`, frame 1091, closed toolbox, arms away):
- `rgb.png`: undistorted RGB;
- `depth.npy`: float32 metres, registered to the RGB image;
- `K.txt`: RGB intrinsics;
- `mask.png`;
- `input.json` and `checks.json`, with provenance and hashes.

Run it with the same `f2g-pose predict` command as the ROPE example, using `--depth-scale 1`.

The **mask is an automatic demo mask, not ground truth**: the VLM box at that frame, keeping the pixels that rise more than 1 cm above a plane fitted around the box. It has 7,810 px, median depth 0.70 m. Its right edge is clipped where the VLM box stops short. A pose predicted from this sample is qualitative only.

**Stream for timing.** `agibot_tools.Episode(root, episode).frames()` yields `(frame_index, t_rgb, t_depth, rgb, raw_depth_mm)` in order, and `register_depth(...)` converts one depth frame. Single-thread CPU cost on an Apple M2 (8 cores, 8 GB), median of 300 frames:

| Stage | Median | p95 |
|---|---|---|
| RGB AV1 decode (OpenCV, may use internal decoder threads) | 0.21 ms | 0.27 ms |
| Depth PNG read + decode | 1.72 ms | 1.88 ms |
| Depth registration (NumPy) | 8.86 ms | 9.10 ms |
| **Total** | **10.8 ms** (about 93 fps) | |

These are CPU-only numbers on this Mac, not pipeline numbers. Registration is the main preprocessing cost: it is a candidate to precompute or move to the GPU.

**Limits:**
- The baseline is estimated from images, not calibrated. Rotation is assumed zero.
- Depth units are inferred, not documented.
- The sync is the container's.
- Only one episode of one task was checked; other tasks or robots may differ.

Tests (`tests/test_agibot_tools.py`, 8 cases, synthetic data):
- PNG-in-MP4 samples and timestamps are exact;
- a truncated file, or one without `moov`, is rejected;
- registration: identity, invalid values, disparity shift, nearest surface;
- demo mask: found on a synthetic block, error when nothing rises;
- the VLM box lookup.
