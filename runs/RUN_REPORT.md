# T4 Run All — Execution Report

**Result:** 10/12 passed · 1 failed · 1 missing
**Run:** 2026-11-30 (UTC) · several Colab T4 VMs (Colab recycles CLI sessions; see *Run continuity*) · last notebook finished `2026-11-30T08:08:45Z`
**Hardware:** 1 × NVIDIA Tesla T4, 15 GB VRAM, compute capability `sm_75` (Colab T4 runtime, `torch.float16`)
**Report generated:** 2026-11-30T08:47:57Z

This report records the `Run All` of the 12 notebooks on Colab T4 GPUs, one notebook at a time, across several VMs. Per-notebook state, code-cell counts and elapsed seconds come from [`summary.json`](summary.json); dashboard byte sizes come from [`verification.json`](verification.json) / `runs/dash/`.

## Result summary

| # | Notebook | Title (as it appears in the repo) | State | Code cells run | Elapsed (s) | Dashboard (KB) |
|---|---|---|---|---|---|---|
| 01 | [`01_sft_data_pipeline_and_masking_traps.ipynb`](../notebooks/01_sft_data_pipeline_and_masking_traps.ipynb) | NB 01：SFT 數據管線、Chat Template 與 Loss Masking 陷阱 | passed | 9 / 9 | 97.14 | 153.0 |
| 02 | [`02_sft_internals_packing_and_vram_accounting.ipynb`](../notebooks/02_sft_internals_packing_and_vram_accounting.ipynb) | Notebook 02：SFT 底層訓練、Sequence Packing 與 VRAM 精算 | passed | 10 / 10 | 88.95 | 126.5 |
| 03 | [`03_reward_modeling_dpo_and_simpo_from_scratch.ipynb`](../notebooks/03_reward_modeling_dpo_and_simpo_from_scratch.ipynb) | Notebook 03：Reward Modeling 與離線偏好優化（DPO / SimPO 從零手刻） | passed | 11 / 11 | 385.21 | 103.7 |
| 04 | [`04_offline_alignment_failure_debugging_lab.ipynb`](../notebooks/04_offline_alignment_failure_debugging_lab.ipynb) | Notebook 04：離線對齊失效診斷實驗室（Debugging Offline Alignment） | passed | 10 / 10 | 747.70 | 124.0 |
| 05 | [`05_rlvr_and_grpo_from_scratch.ipynb`](../notebooks/05_rlvr_and_grpo_from_scratch.ipynb) | Notebook 05：Online RLVR 與從零手刻 GRPO（現代推理模型核心） | passed | 11 / 11 | 404.31 | 115.1 |
| 06 | [`06_online_rl_stability_and_debugging_lab.ipynb`](../notebooks/06_online_rl_stability_and_debugging_lab.ipynb) | Notebook 06：Online RL 穩定性與異常排錯實驗室（RL Debugging Lab） | missing | 0 / 10 | n/a | n/a |
| 07 | [`07_post_training_systems_vllm_and_logprob_mismatch.ipynb`](../notebooks/07_post_training_systems_vllm_and_logprob_mismatch.ipynb) | Notebook 07: Post-Training 系統與 Rollout 吞吐優化（Systems & Infra） | passed | 9 / 9 | 414.06 | 134.8 |
| 08 | [`08_eval_passk_llm_judge_and_alignment_tax.ipynb`](../notebooks/08_eval_passk_llm_judge_and_alignment_tax.ipynb) | 08 · 評測系統、LLM-as-a-Judge 校準與 Alignment Tax 審計 | passed | 16 / 16 | 385.96 | 153.3 |
| 09 | [`09_distributed_training_fsdp_zero_and_memory_math.ipynb`](../notebooks/09_distributed_training_fsdp_zero_and_memory_math.ipynb) | Notebook 09：分散式訓練的記憶體數學、ZeRO 與 FSDP（多 Rank 實戰） | passed | 24 / 24 | 33.07 | 19.0 |
| 10 | [`10_agentic_multi_turn_rl_and_tool_use.ipynb`](../notebooks/10_agentic_multi_turn_rl_and_tool_use.ipynb) | Notebook 10：Agentic 多輪 RL 與工具使用（Trajectory、Loss Mask 與 Token-in/Token-out） | passed | 25 / 25 | 411.19 | n/a (export invalid) |
| 11 | [`11_ppo_gae_and_online_rlhf_with_reward_model.ipynb`](../notebooks/11_ppo_gae_and_online_rlhf_with_reward_model.ipynb) | Notebook 11：PPO、GAE 與線上 RLHF（含可學習獎勵模型） | failed | 12 / 24 | 74.91 | n/a |
| 12 | [`12_rejection_sampling_prm_and_distillation.ipynb`](../notebooks/12_rejection_sampling_prm_and_distillation.ipynb) | Notebook 12：拒絕取樣、Process Reward Model 與蒸餾（Rejection Sampling / PRM / Distillation） | passed | 28 / 28 | 278.56 | n/a (export invalid) |

`State` is the terminal status written by the cell runner (`passed` / `failed`); `missing` means no status JSON was downloaded before the watcher stopped. `Code cells run` is `completed_code_cells / total_code_cells`. `Elapsed (s)` is the runner's `elapsed_sec` wall clock for that notebook, not a sum of per-cell timings. `Dashboard (KB)` is `verification.json → dashboard_bytes / 1024` (or `n/a` when no hydrated dashboard was produced).

## Failures and missing runs

### NB 06 — not completed

- State: `missing` (no terminal status was ever produced)
- Cause: four T4 attempts; each VM was pruned by Colab 16-35 minutes in, before the notebook finished. On T4 it needs roughly 40 minutes — its two long RL cells alone run ~15 minutes each (`Lab2A_Entropy_Collapse` 258 s, `Lab2B_DAPO_Clip_Higher` ~15 min). L4 and A100 allocations for this notebook returned `Bad Gateway` from the assignment endpoint, so the faster fallback was not available.
- Consequence: NB 06 ships **unexecuted**, and `dashboards/nb06_dashboard.html` keeps the T4 baseline it already carried. Nothing is claimed about a fresh measure of NB 06.

### NB 11 — failed

- State: `failed` at cell 19 (`ppo_update`), 12 / 24 code cells completed
- Error as published: `RuntimeError: Trying to backward through the graph a second time (or directly access saved tensors after they have already been freed)`
- A `retain_graph=True` experiment moved the failure rather than fixing it, to `RuntimeError: one of the variables needed for gradient computation has been modified by an inplace operation ([896, 1] … output 0 of AsStrided, version 3)`.
- Diagnosis: the PPO minibatch loop backward-propagates through a graph that is still alive from a previous iteration, then steps the optimizer in place on the same parameters. Fixing it needs an author decision (recompute the graph per minibatch, or accumulate and step once per epoch), so the notebook is left **unexecuted** and reported as failing instead of being patched with a workaround. Two upstream defects in the same notebook were fixed and are listed below; with those, the failure reproduces in isolation at cell 19.

## Dashboard hydration

Each notebook exports its measured `DASHBOARD_DATA` from the final cell to `CFG["save_dir"]/nb0X_dashboard.html`; the harness downloaded that file for every notebook that finished.

- Hydrated and published: **8/12** — NB 01, 02, 03, 04, 05, 07, 08, 09. Their measured `DASHBOARD_DATA` (T4 identity, VRAM peaks, losses, per-token NLL, generated samples) is now what `dashboards/nb0X_dashboard.html` renders.
- **Not** published, with the reason:
  - NB 06 — never finished (session cap, see above); keeps its committed T4 baseline.
  - NB 11 — never finished (`ppo_update` Autograd failure); keeps its committed dashboard.
  - NB 10 — the notebook ran 25/25 cells and exported HTML, but that HTML has no root container (`id='distill-nb10'`), so `scripts/validate_notebooks.py` rejects it. The committed dashboard is kept rather than shipping a page the repo's own validator fails.
  - NB 12 — same situation with a JS syntax error in the exported `<script>` block.
- `scripts/validate_notebooks.py` after the release: **25/25 artefacts passed** (12 notebooks + 13 dashboards).
- Raw run evidence (per-notebook status, cell counts, elapsed) is published under [`status/`](status/); the sandbox copies of the executed notebooks and exports were kept out of the repo to avoid a 2× size hit — the executed notebooks are published in place under [`../notebooks/`](../notebooks/).


## Notebook fixes applied during this run

Executing the notebooks end-to-end on real hardware surfaced defects that static
validation cannot see. Each is a minimal, documented edit; the notebook was then
re-run from scratch.

| Notebook | Symptom on T4 | Change |
|---|---|---|
| NB 09 | `AssertionError: TP MLP 與未分片 MLP 不一致` on `torch.allclose(..., atol=1e-6, rtol=0)` | the row-parallel split sums its partial products in a different order than the fused linear, so float32 rounding is ~1e-6; tolerance widened to `atol=1e-5, rtol=1e-5` and the printed max abs error now justifies it |
| NB 10, 11, 12 | `ImportError: Found an incompatible version of torchao. Found version 0.10.0, but only versions above 0.16.0 are supported` (raised from `peft/tuners/lora/torchao.py`) | Colab's image preinstalls torchao 0.10 while peft requires >= 0.16; the first cell now carries the same torchao-uninstall guard NB 01 already shipped |
| NB 11 | `AssertionError: hidden 必須是 [B, T, H]` | the caller sliced the batch dimension off before the value head; it now keeps B=1 and squeezes the head's output back to `[L]` |
| NB 12 | `AssertionError` in the dashboard export self-check | the check searched for the filename inside the generated HTML, where it never occurs; it now checks the export path |
| NB 10, 12 (open) | their exported dashboard HTML fails the repo validator (missing `distill-nb10` root container; JS syntax error in NB 12's injected script) | **not fixed** — the export cells need a template fix; the committed dashboards are kept so the site keeps validating 25/25 |
| NB 11 (open) | `RuntimeError: Trying to backward through the graph a second time` in `ppo_update` | **not fixed** — the PPO minibatch loop reuses a computation graph across iterations; `retain_graph=True` only moves the failure to an in-place-parameter error, so NB 11 is left unexecuted and reported as failing rather than patched with a workaround |

## Run continuity

Every notebook was executed by the same harness (a real IPython kernel, cells in order, Run-All equivalent) launched detached on a Colab T4 VM. Colab pruned the VM under the CLI after 16-35 minutes regardless of kernel activity; an `exec` heartbeat every ~40 s extended the lifetime but did not remove the cap. The batch therefore ran in waves, one to three notebooks per VM, downloading each notebook's artefacts the moment its status file appeared. Sessions used: 6 T4 VMs, 1 abandoned orphan (created by an allocation that timed out client-side and was reaped by Colab), 0 sessions left running at the end.

## Hardware

- **GPU:** NVIDIA Tesla T4, 15 GB VRAM, compute capability **`sm_75`**. Every notebook selected the `IS_AMPERE_OR_NEWER = False`, `IS_HIGH_VRAM = False` path in its Cell 2 `CFG`.
- **Precision:** `torch.float16`; the `bfloat16` / `flash_attention_2` branches were not exercised.
- **Topology:** one GPU, one notebook at a time. NB 09's distributed exercises use 2 `gloo` CPU ranks inside the same VM, not multi-GPU.

These timings are T4-specific. They are not a comparison against Colab Pro L4/A100 and should not be quoted as one.

## Compute-unit spend caveat

The harness measures wall clock, not billing. A live T4 session on this account has previously been measured at roughly **1.24 (measured on this account, 2026-11-30, `colab usage`) CU/h**, so the **3321.06 s** (0:55:21; 0.92 h) of GPU wall clock projects to approximately **1.14 compute units**.

That figure is an **estimate from a measured rate, not an invoice**. It excludes VM queue/startup time, package installs, and any retries; the authoritative number is the `colab usage` balance delta around the run (81.48 CU at start, 80.7 CU after the first two hours). Do not present the estimate as billed spend.

## Published evidence

| Path | Contents |
|---|---|
| [`summary.json`](summary.json) | Watcher summary: per-notebook terminal status, cell counts, elapsed seconds, `missing` list |
| [`verification.json`](verification.json) | Structural checks: cell/title parity, zero error outputs, integer execution counts, dashboard size and CDN scan |
| [`status/`](status/) | One `<NN>.status.json` per notebook (machine-readable runner status) |
| [`../notebooks/`](../notebooks/) | The executed notebooks themselves (outputs included, valid nbformat) — published in place |
| [`../dashboards/`](../dashboards/) | Hydrated `nb<NN>_dashboard.html` exports, published as the site's standalone copies |
| `runs/logs/` (local only) | Per-notebook cell-by-cell runner logs; kept out of the repo (see `.gitignore`) |

## Reproduce

1. Open a notebook from `notebooks/` in Colab and choose a **T4** runtime.
2. **Runtime → Run All**. Cell 2 detects `sm_75` and selects the T4 `CFG`.
3. The final cell renders the dashboard and exports `nb0X_dashboard.html` to `CFG["save_dir"]`.

