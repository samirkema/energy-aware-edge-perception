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
  --out pose_inputs/artifacts/rope_teapot_sample
```

Output: `artifacts/rope_teapot_sample/` with the same files as upstream, plus:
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
  --out pose_inputs/artifacts/<subset name>
```

Selection is deterministic: sorted sequences, every Nth sorted frame, all objects in each kept frame. `--every 50` matches F2G's "historical" ROPE protocol.

Outputs:
- `sample_manifest.jsonl`: the eval input;
- `excluded.jsonl`: every rejected object or frame, with its reason;
- `gt.jsonl`: the GT pose and checks of each object;
- `subset_info.json`: the rule, counts, SHA-256 of every source file, `is_full_test: false` and the exact `f2g-pose eval` command;
- `SHA256SUMS`.

**Done so far:** `artifacts/rope_subset_bundled/` uses the only frame we have, which contains 4 objects (teapot, tooth_paste, watermelon, mango), all valid, 0 excluded. Its manifest is **byte-identical to `f2g_pose.data.build_manifest(..., 'rope', 'full')`**.

**Planned 2-scene subset:** scenes `000000` (4 classes) and `000241` (6 classes) are 2 of the 10 scenes of the Colab run `f2g-pose-pytorch-bf16__rope-historical-20261128-143928` (Tesla T4). That run evaluated 185 frames and 872 objects with 0 exclusions; its manifest, SHA-256 `4f6a6746…`, is saved in `reference/colab_rope_historical_20261128/`. Those 2 scenes are 37 frames and 186 objects in that manifest.

```bash
python3 pose_inputs/fetch_rope_scenes.py --scenes 000000 000241 --out data/rope
python3 pose_inputs/rope_tools.py subset --data-root data/rope/ROPE \
  --object-meta models/F2G-Pose/examples/rope/raw/Meta/real_obj_meta.json \
  --every 50 --out pose_inputs/artifacts/rope_subset_2scenes
python3 pose_inputs/rope_tools.py compare pose_inputs/artifacts/rope_subset_2scenes/sample_manifest.jsonl \
  pose_inputs/reference/colab_rope_historical_20261128/candidate_manifest.jsonl
```

**Disk space:** after the checks, `data/rope/` keeps only the 37 frames of the subset (148 files, 22 MB), plus `downloads/SHA256SUMS` and `data_links.json`. The zips and the other frames were deleted. `f2g-pose eval --manifest`, `compare` and `compare-gt` still work.

`subset` picks frames by their **position** in each scene's frame list. On a pruned folder, `--every 50` would take every 50th of the kept frames and silently return a much smaller subset. To prevent this:
- Prune with `rope_tools.py prune --data-root data/rope/ROPE --manifest <manifest>` (add `--dry-run` to preview). It deletes only the frames the manifest does not use, refuses to delete anything if a manifest frame is missing, and writes `<scene>/PRUNED.json`.
- With that marker present, `subset --every N>1` (or `--max-frames-per-sequence`) **stops with an error**. `--every 1` still works and rebuilds the same manifest from the kept frames.
- `fetch_rope_scenes.py` removes the marker after re-downloading a full scene.

The current `data/rope/ROPE/000000` and `000241` folders have this marker, with `frames_before` = 872 and 913.

`--every 50` matches F2G's ROPE "historical" protocol. `compare` checks that our manifest equals the Colab manifest restricted to the same scenes.

**Result (2026-11-29):** `artifacts/rope_subset_2scenes/` has 37 frames and 186 objects, with 0 excluded and 0 failed checks. 25 objects have warnings: their GT centre falls just outside a partly hidden mask, or the frame has far background pixels (up to 26 m). They are kept, as F2G keeps them.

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

Tests (`tests/`, 11 cases):
- the upstream example is reproduced;
- every object is accounted for, and the result is deterministic;
- a missing file is recorded in `excluded.jsonl`;
- a truncated EXR is rejected;
- a wrong mask id is rejected;
- depth in millimetres is caught;
- a shifted mask is caught;
- an intrinsics/RGB aspect mismatch is caught;
- an object absent from the object metadata is excluded;
- a modified file is detected by `verify`.

## 4. Can AgiBot produce equivalent inputs?

**Status: not verified. There is no real AgiBot data on this machine.** `DATASETS.md` reports that the earlier clone held only git-lfs pointers, and no AgiBot directory remains here.

| F2G input | What AgiBot is said to have | What must be checked on one real episode |
|---|---|---|
| RGB | `top_head` video, 640×400 | Decode frames and record their timestamps |
| Metric depth | `head_depth` stream | Is it 16-bit or float, or an 8-bit colourised preview (unusable)? Units (mm?), invalid value (0?), resolution |
| Intrinsics | `camera_parameters`, `data/meta/info.json` | Which camera they belong to, which resolution, distortion model |
| RGB/depth alignment | unknown | Is depth registered to the RGB camera? If not, the depth→RGB extrinsics |
| Time sync | unknown | RGB/depth timestamp gap per frame |
| Object mask | **none** | YOLO boxes are not masks. A hand-made mask is OK for a demo if labelled as such |
| GT object pose | **none** | Robot joint/hand poses are not object poses. **AgiBot cannot measure F2G accuracy**: ROPE stays the labelled evaluation source |

The best AgiBot can give is a **run-only demo** (a qualitative pose, timings) once depth units and alignment are verified. Next step: get **one** episode with real LFS content (`git lfs` + sparse checkout of a single task). Then extend `rope_tools.check_object` with the same unit and alignment checks, without GT.
