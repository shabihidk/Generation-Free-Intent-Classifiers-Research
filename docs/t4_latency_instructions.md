# Optional T4 Latency Run (Colab / Kaggle, Linux, FP16)

`scripts/colab_t4_latency_benchmark.py` repeats the local latency protocol on a free T4 and writes
`results/latency_profile_t4.json` in the same schema as `results/latency_profile.json`.

**Status:** not yet run on a T4. No T4 numbers exist in this repository. The script has only been
exercised on the local RTX 4050 with its output sent to a scratch file.

## Why run it

The local profile uses the pure-PyTorch fallback for the Qwen3.5 Gated DeltaNet layers, because
Windows has no `triton` / `fla` / `causal-conv1d`. `configs/hw_local_6gb.yaml` defers the final
wall-clock table to the T4 in that case (`fallback_policy`). Until this run exists, label every
latency number with its `hardware_tag`, and do not attribute the local Qwen3.5 timings to the
architecture itself.

## Protocol (identical to the local run)

- Batch size 1, `torch.cuda.synchronize()` before and after every timed call.
- 20 warmup calls discarded, 200 measured calls, same `test_id` rows (seed 42, 20 per domain).
- 3 passes with rotated arm order. Each arm reports its median-p50 pass; all passes are recorded.
- One subprocess per arm, trained `checkpoints/<arm>_seed42/` weights, LoRA adapters unmerged.
- Arm 4: greedy decoding, `max_new_tokens=16`, stops on EOS.

`configs/hw_t4_16gb.yaml` lists 30 warmup / 300 timed iterations. The script uses 20 / 200 so that
both machines run the same protocol.

## Steps

1. **Package the checkpoints locally.** They are gitignored, so a clone does not contain them
   (about 700 MB in total).

   ```powershell
   Compress-Archive -Path checkpoints\*_seed42 -DestinationPath checkpoints_seed42.zip
   ```

   Upload the zip to your own Google Drive or a private Kaggle dataset. Do not commit it.

2. **Start a T4 runtime.** Colab: Runtime > Change runtime type > T4 GPU. Kaggle: Accelerator >
   GPU T4 (the script uses only the first GPU).

3. **Clone and install** the library versions used locally:

   ```bash
   git clone https://github.com/shabihidk/Generation-Free-Intent-Classifiers-Research.git repo
   cd repo
   pip install -q "transformers==5.27.1" "peft==0.22.0"
   ```

4. **Install the fused kernels** (needed for the `fused_kernels` tag):

   ```bash
   pip install -q triton flash-linear-attention
   pip install -q --no-build-isolation causal-conv1d
   ```

   `causal-conv1d` compiles against CUDA and can fail if the toolkit and the PyTorch build differ.
   The benchmark still runs without it and records the true state.

5. **Unpack the checkpoints** so that `checkpoints/arm1_modernbert_seed42/` (and the other three)
   exist, then run:

   ```bash
   unzip -q /path/to/checkpoints_seed42.zip -d checkpoints
   python scripts/colab_t4_latency_benchmark.py --repo-root . --checkpoints-dir checkpoints
   ```

6. **Check the output before using it:**
   - `hardware_tag` is `cloud_t4_16gb_linux_fused_kernels`. If it ends in `pytorch_fallback`, the
     kernels did not load.
   - `fast_kernels_bound_qwen35` lists which functions really used a fused implementation.
     `fast_kernels` only says which packages are installed.
   - `prediction_agreement_with_cache` is close to 1.0 for every arm. A low value means wrong
     checkpoints or an FP16 numerical problem.
   - `sampling.measured_example_ids_sha256` equals the value in `results/latency_profile.json`.

7. Download `results/latency_profile_t4.json` and place it in `results/` next to the local file.
   Keep the two profiles separate. Never mix rows from different machines in one latency table.

## Notes

- The script stops with an error if a checkpoint is missing, if a confidence is not finite, or if
  it would write `latency_profile_t4.json` from a GPU that is not a T4.
- Hub kernels stay disabled (`use_kernels=False`), which avoids remote-code trust prompts.
  transformers 5.27.1 binds locally installed `fla` and `causal_conv1d` at import time regardless.
- FP16 support in the `fla` delta-rule kernels has not been tested here. If they reject FP16, run
  with `--precision bf16`. The T4 only emulates BF16, so report that precision with the numbers.
