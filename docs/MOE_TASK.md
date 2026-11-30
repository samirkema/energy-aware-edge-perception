# Task: speed up F2G-Pose's Mixture-of-Experts layers

**Goal:** make F2G-Pose's MoE transformer faster at batch 1, with **the same output** as the original model. Then measure the gain with the evaluator.

**Why:** once RADIO and the pre-processing are accelerated, the MoE transformer is the largest stage of F2G-Pose. On a Tesla T4 (2026-11-29, optimized configuration, 66.9 ms per object), it took 24.3 ms, or 36 % of the time per object (`results/colab-tesla-t4/optimization-2026-11-29/`).

## 1. What is wrong in the original code

File: `models/F2G-Pose/src/f2g_pose/transformer.py`, class `MoeMlp` (≈ line 102). F2G-Pose is a separate repository, cloned locally and ignored by Git. **Do not edit it**: see section 3.

Setup (`configs/sope.yaml`): 8 transformer blocks, each with one `MoeMlp`. Each `MoeMlp` has 8 experts and routes every token to its top-2 experts. Each expert is an `Mlp`: `fc1` 512 → 1024, GELU, `fc2` 1024 → 512. There are 128 tokens per object, so the input `x` is `(B, 128, 512)`.

```python
for i in range(self.num_experts):
    expert_mask = top_indices == i
    if not expert_mask.any():          # (1) GPU -> CPU synchronisation
        continue
    current_weights = (expert_mask.float() * top_weights).sum(dim=-1)
    expert_output = self.experts[i](x) # (2) the expert runs on ALL tokens
    output += expert_output * current_weights.unsqueeze(-1)
```

1. **64 synchronisations per object.** `expert_mask.any()` is a Python `if` on a GPU tensor, so the CPU waits for the GPU to finish. That happens 8 times per block × 8 blocks. At batch 1, the GPU sits idle between many small kernels.
2. **The model is not sparse in practice.** An expert used by even one token runs on all 128 tokens. With 128 tokens and top-2 of 8, almost every expert is used in every block. Each block therefore computes about 8 full MLPs instead of the work of 2: about 4× too much compute, in 16+ small matmuls.

Tokens that were not routed to an expert get a weight of 0, so the result is correct, just slow.

## 2. What to implement, in order

### Step A (required): batched MoE with no synchronisation, same result

Compute all 8 experts at once with stacked weights, and use a dense routing-weight tensor (0 for experts a token did not pick):

```python
# once, from the original module m (MoeMlp):
W1 = torch.stack([e.fc1.weight for e in m.experts])   # (E, H, D) = (8, 1024, 512)
b1 = torch.stack([e.fc1.bias   for e in m.experts])   # (E, H)
W2 = torch.stack([e.fc2.weight for e in m.experts])   # (E, D, H)
b2 = torch.stack([e.fc2.bias   for e in m.experts])   # (E, D)

def forward(x):                                        # x: (B, N, D)
    g = torch.softmax(m.gate(x), dim=-1)               # (B, N, E)
    w, idx = torch.topk(g, m.top_k, dim=-1)
    w = w / w.sum(dim=-1, keepdim=True)
    dense = torch.zeros_like(g).scatter_(-1, idx, w)   # (B, N, E), 0 for unused experts
    h = torch.einsum("bnd,ehd->bneh", x, W1) + b1      # (B, N, E, H)
    h = m.experts[0].act(h)                            # same GELU as the original
    y = torch.einsum("bneh,edh->bned", h, W2) + b2     # (B, N, E, D)
    return torch.einsum("bned,bne->bnd", y, dense)
```

- Same FLOPs as the original when all experts are used, which is the normal case. But it uses about 3 large kernels instead of 16+ small ones, and **no synchronisation**.
- Same math: only the order of the floating-point sums changes. Expected difference: around 1e-6 in FP32.
- Memory at batch 32, used by the accuracy evaluator: 32 × 128 × 8 × 1024 floats ≈ 134 MB. Fine.
- Dropout is 0 in eval mode, so it can be ignored. Keep the original module for training: replace only `forward`, and only in eval mode.

### Step B (optional): truly sparse top-2

Compute each expert only on the tokens routed to it: sort tokens by expert, run one matmul per expert on its tokens, or a grouped GEMM, then scatter back. That is 4× fewer FLOPs, but it gives data-dependent shapes, so it is harder to do without synchronisation. Do it only if Step A leaves the MLP compute-bound. Check this in the stage table.

### Step C (optional, after A): CUDA Graphs for the transformer

Without the `.any()` synchronisations, the transformer encoder has fixed shapes at batch 1 (128 tokens). That makes it possible to capture it once in a CUDA Graph (`torch.cuda.CUDAGraph`, with static input and output buffers) and replay it per object. One launch replaces hundreds. First check that the encoder has no other synchronisation (`.item()`, `.any()`, `.cpu()`, Python `if` on tensors). `knn_point` uses `topk`, which is fine.

## 3. Where to put the code: follow the existing pattern

Do it the way the GPU pre-processing (`evaluation/bench/pose_prep.py`) and the RADIO swap (`evaluation/bench/pose.py`, `use_radio_fp16`) were done. **Nothing in F2G-Pose's code is modified:**

1. **New file `evaluation/bench/pose_moe.py`:**
   - `enable_batched_moe(est)`: find every `MoeMlp` in `est.model` (`isinstance(module, MoeMlp)`, from `f2g_pose.transformer`), stack its weights once, and replace that instance's `forward` with the batched version.
   - `check_moe_equivalence(est, ...)`: run each `MoeMlp` on real inputs with both versions and return the max abs difference. Better still, run the whole F2G-Pose on a few objects and compare the pose, size and shape outputs.
2. **`evaluation/run.py`:** add `--moe {original,batched}` (default `original`) to `pose-perf` and `pose-accuracy`, like `--prep` and `--radio-backend`. Run the equivalence check before timing, and stop if the difference is larger than about 1e-4 in FP32.
3. **`evaluation/bench/pose.py`:** `make_tag` adds `-moebatched`. `evaluate()` must also swap the MoE inside F2G-Pose's own evaluator. Use the same subclass trick as for RADIO (`_RadioTRT`).
4. **Tests:** a CPU test with a randomly initialised `MoeMlp` (any `B`, `N`, `top_k`) comparing original vs batched to about 1e-6. It runs on a Mac too, no GPU needed.

## 4. How to measure (NVIDIA laptop or Colab)

Install once, then load the environment in each new terminal:

```bash
F2G_TENSORRT=1 bash scripts/install_f2g.sh
source models/F2G-Pose/f2g_env.sh
```

Accuracy: must be the same as without `--moe` (deterministic, so expect identical or nearly identical AUC).

```bash
python evaluation/run.py pose-accuracy --data-root $ROPE_ROOT --protocol historical --precision fp32
python evaluation/run.py pose-accuracy --data-root $ROPE_ROOT --protocol historical --precision fp32 --moe batched
```

Speed: alternate the two configurations in rounds (to spread GPU heating), with the other optimizations on. Run this pair 3 times:

```bash
python evaluation/run.py pose-perf --data-root $ROPE_ROOT --prep gpu --radio-backend pytorch-fp16 --runs 2 --cooldown 30 --tag f2g-moe-original
python evaluation/run.py pose-perf --data-root $ROPE_ROOT --prep gpu --radio-backend pytorch-fp16 --moe batched --runs 2 --cooldown 30 --tag f2g-moe-batched
```

Then build the report:

```bash
python evaluation/run.py report
```

Look at `transformer_mean_ms` in the stage table of `results/report.md` or `pose_perf_summary.csv`, plus end-to-end latency, objects/s and GPU energy per object. Compare with a Welch t-test over runs. The last cell of `notebooks/colab_f2g_optimization.ipynb` does it. Never compare runs from different machines or sessions.

## 5. What to report back (for the paper)

- Transformer time per object, before and after: batched, then each optional step.
- End-to-end latency, objects/s and GPU energy per object, with the number of runs and the p-value.
- The max output difference vs the original, and AUC50 before and after.
- GPU model, driver, CUDA, PyTorch versions.

## Notes

- Do not change `top_k` or the routing: that changes the model and its accuracy. The F2G-Pose paper reports that the number of active experts trades accuracy for speed. That would be a separate, accuracy-checked experiment.
- `WideMlp` (same file) is the non-MoE alternative and is not used by the released weights (`use_moe: true`). Leave it alone.
