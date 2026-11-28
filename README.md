# Post-Training Engineer Interactive Colab Curriculum

一套面向 **2026 Staff / Senior LLM Post-Training Engineer** 面試與實戰的端到端互動實驗室：包含 **12 本 100% 獨立可執行的 Google Colab PyTorch Notebooks**、每本內嵌的 **Distill.pub 風格互動視覺化學習儀表板（Zero-CDN）**，以及可離線開啟的 **獨立靜態互動門戶（`dashboards/index.html`）**。

所有 Notebook 皆以 **Google Colab Free Tier（NVIDIA T4 15GB VRAM, `sm_75`）** 一鍵 `Run All` 10 分鐘內跑完為設計底線，並在偵測到 **Colab Pro（L4 24GB / A100 40GB, `sm_80+`）** 時自動切換至 `bf16`、更大模型與更大 GRPO Group Size。

---

## 互動視覺化儀表板門戶（Distill.pub Style）

- **主入口（無需啟動 Colab 即可離線瀏覽）**：[`dashboards/index.html`](dashboards/index.html)
- **雙模式設計**：
  1. **離線預載基準（Standalone）**：`dashboards/nb01_dashboard.html` ~ `nb08_dashboard.html` 預先填載 T4 基準遙測數據；新加的 `nb09` ~ `nb12` 預載的是手寫示意數據（未實測，Colab 執行後由 DASHBOARD_DATA 覆蓋）。兩者都可於瀏覽器或 GitHub Pages 立即 60fps 操作所有滑桿、開關與模擬器。
  2. **Colab 實測數據水合（Live Hydration）**：每本 Notebook 的最後一節會將該次 PyTorch 實測指標、Token 序列、Logprobs 與生成樣本打包成 `DASHBOARD_DATA`，透過 `IPython.display.HTML` 直接渲染於 Colab 內，並自動匯出至 `CFG["save_dir"]/nb0X_dashboard.html`。

---

## 完整 12 本課程大綱（Curriculum Roadmap）

> 將連結中的 `cwleung-repo` 替換為你的 GitHub 帳號即可啟用一鍵 Colab 啟動按鈕。

| # | Track | Notebook | 核心實作與除錯重點 | T4 預估耗時 | 互動儀表板 | Open in Colab |
|---|---|---|---|---|---|---|
| **01** | SFT Foundations | [`01_sft_data_pipeline_and_masking_traps.ipynb`](notebooks/01_sft_data_pipeline_and_masking_traps.ipynb) | Chat Template 解剖、手刻 Assistant-Only Loss Masking、Shift CE 數值驗證、Bug A (`pad==eos` 無限生成) 與 Bug B (BPE 邊界錯位)、MinHash 去重與 PPL 過濾 | ~3 mins | [NB 01 Dashboard](dashboards/nb01_dashboard.html) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cwleung-repo/post-training-colab-lab/blob/main/notebooks/01_sft_data_pipeline_and_masking_traps.ipynb) |
| **02** | SFT Foundations | [`02_sft_internals_packing_and_vram_accounting.ipynb`](notebooks/02_sft_internals_packing_and_vram_accounting.ipynb) | 理論 vs 實測 5 種微調模式 VRAM 精算（Full FT / Grad Ckpt / LoRA / QLoRA）、FFD Sequence Packing、Reset Position IDs、4D Block-Diagonal Mask 與跨文件洩漏驗證、LoRA Merge 驗證 | ~6 mins | [NB 02 Dashboard](dashboards/nb02_dashboard.html) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cwleung-repo/post-training-colab-lab/blob/main/notebooks/02_sft_internals_packing_and_vram_accounting.ipynb) |
| **03** | Offline Alignment | [`03_reward_modeling_dpo_and_simpo_from_scratch.ipynb`](notebooks/03_reward_modeling_dpo_and_simpo_from_scratch.ipynb) | Bradley-Terry Reward Model、單卡省顯存 Reference Logprobs 預先快取、從零手刻 DPO（對標 TRL 數值驗證）與 Reference-Free Length-Normalized SimPO 對照 | ~8 mins | [NB 03 Dashboard](dashboards/nb03_dashboard.html) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cwleung-repo/post-training-colab-lab/blob/main/notebooks/03_reward_modeling_dpo_and_simpo_from_scratch.ipynb) |
| **04** | Offline Alignment | [`04_offline_alignment_failure_debugging_lab.ipynb`](notebooks/04_offline_alignment_failure_debugging_lab.ipynb) | 重現與修復三大離線對齊災難：Likelihood Displacement（RPO / NLL 輔助損失修復）、Length Exploitation（長度灌水）、20% 標籤雜訊下的 cDPO（Label Smoothing） | ~8 mins | [NB 04 Dashboard](dashboards/nb04_dashboard.html) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cwleung-repo/post-training-colab-lab/blob/main/notebooks/04_offline_alignment_failure_debugging_lab.ipynb) |
| **05** | Online RLVR & GRPO | [`05_rlvr_and_grpo_from_scratch.ipynb`](notebooks/05_rlvr_and_grpo_from_scratch.ipynb) | Countdown 可驗證數學環境＋安全 AST Verifier、手刻純 PyTorch GRPO 引擎（Rollout、Group Advantage、Clipped Surrogate、Schulman $k_3$ 無偏非負 KL）、TRL `GRPOTrainer` 對照 | ~10 mins | [NB 05 Dashboard](dashboards/nb05_dashboard.html) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cwleung-repo/post-training-colab-lab/blob/main/notebooks/05_rlvr_and_grpo_from_scratch.ipynb) |
| **06** | Online RLVR & GRPO | [`06_online_rl_stability_and_debugging_lab.ipynb`](notebooks/06_online_rl_stability_and_debugging_lab.ipynb) | 四大 Online RL 排錯實驗：Reward Hacking（漏洞正則 vs AST）、Entropy Collapse 與 DAPO Clip-Higher、Zero-Variance Groups 與 Dynamic Sampling、長度偏差與 Dr. GRPO | ~10 mins | [NB 06 Dashboard](dashboards/nb06_dashboard.html) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cwleung-repo/post-training-colab-lab/blob/main/notebooks/06_online_rl_stability_and_debugging_lab.ipynb) |
| **07** | Systems & Evaluation | [`07_post_training_systems_vllm_and_logprob_mismatch.ipynb`](notebooks/07_post_training_systems_vllm_and_logprob_mismatch.ipynb) | CUDA Event Wall-Clock Profiling、KV-Cache（MHA vs GQA）數學與擴展曲線、Subprocess 隔離 vLLM Prefix Caching 基準測試、Train-Inference Logprob Mismatch 與 TIS / Sequence Masking | ~7 mins | [NB 07 Dashboard](dashboards/nb07_dashboard.html) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cwleung-repo/post-training-colab-lab/blob/main/notebooks/07_post_training_systems_vllm_and_logprob_mismatch.ipynb) |
| **08** | Systems & Evaluation | [`08_eval_passk_llm_judge_and_alignment_tax.ipynb`](notebooks/08_eval_passk_llm_judge_and_alignment_tax.ipynb) | Codex 無偏 `pass@k` 與 `maj@k`、1,000 次 Paired Bootstrap 顯著性檢定、100% 本地 4-bit LLM-as-a-Judge 位置/長度偏差審計（Cohen's Kappa）、IFEval 確定性 Alignment Tax 發布門檻表、Part E 安全拒答 vs 過度拒答（Safety Refusal vs Over-Refusal） | ~8 mins | [NB 08 Dashboard](dashboards/nb08_dashboard.html) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cwleung-repo/post-training-colab-lab/blob/main/notebooks/08_eval_passk_llm_judge_and_alignment_tax.ipynb) |
| **09** | Scale & Agentic RL | [`09_distributed_training_fsdp_zero_and_memory_math.ipynb`](notebooks/09_distributed_training_fsdp_zero_and_memory_math.ipynb) | 在 2 個 gloo ranks 上從零手刻 FSDP / ZeRO-1/2/3 分片、顯存數學精算、Tensor Parallel 與 DDP 常見錯誤重現排查 | ~8 mins | [NB 09 Dashboard](dashboards/nb09_dashboard.html) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cwleung-repo/post-training-colab-lab/blob/main/notebooks/09_distributed_training_fsdp_zero_and_memory_math.ipynb) |
| **10** | Scale & Agentic RL | [`10_agentic_multi_turn_rl_and_tool_use.ipynb`](notebooks/10_agentic_multi_turn_rl_and_tool_use.ipynb) | 工具環境（Tool Environment）與多輪 Rollout、Agent Loss Masking、Re-tokenization Drift 重現與修復、Trajectory-level GRPO | ~10 mins | [NB 10 Dashboard](dashboards/nb10_dashboard.html) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cwleung-repo/post-training-colab-lab/blob/main/notebooks/10_agentic_multi_turn_rl_and_tool_use.ipynb) |
| **11** | Scale & Agentic RL | [`11_ppo_gae_and_online_rlhf_with_reward_model.ipynb`](notebooks/11_ppo_gae_and_online_rlhf_with_reward_model.ipynb) | GAE 優勢估計與 Value Head 手刻、以學習型獎勵模型（Reward Model）驅動 PPO-RLHF、Reward Overoptimization 過度優化的偵測與排查 | ~10 mins | [NB 11 Dashboard](dashboards/nb11_dashboard.html) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cwleung-repo/post-training-colab-lab/blob/main/notebooks/11_ppo_gae_and_online_rlhf_with_reward_model.ipynb) |
| **12** | Scale & Agentic RL | [`12_rejection_sampling_prm_and_distillation.ipynb`](notebooks/12_rejection_sampling_prm_and_distillation.ipynb) | Best-of-N、拒絕採樣微調（Rejection Sampling FT）、以 Monte Carlo 標籤訓練過程獎勵模型（PRM），以及離線 / Logit KD / On-policy GKD 三種蒸餾對照 | ~10 mins | [NB 12 Dashboard](dashboards/nb12_dashboard.html) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cwleung-repo/post-training-colab-lab/blob/main/notebooks/12_rejection_sampling_prm_and_distillation.ipynb) |

---

## 硬體自適應規格（Colab Free T4 vs Colab Pro L4 / A100）

每本 Notebook 的 Cell 2 皆內建相同的硬體偵測器 `CFG`，零手動修改即可跨卡無縫執行：

| 設定項目 | Colab Free Tier (NVIDIA T4) | Colab Pro (NVIDIA L4 / A100) |
|---|---|---|
| **Compute Capability** | `sm_75` (`IS_AMPERE_OR_NEWER = False`) | `sm_89` / `sm_80` (`IS_AMPERE_OR_NEWER = True`) |
| **VRAM** | 15.0 GB (`IS_HIGH_VRAM = False`) | 24.0 GB / 40.0 GB (`IS_HIGH_VRAM = True`) |
| **預設精度 `dtype`** | `torch.float16`（搭配 `GradScaler` 或 FP32 LoRA 權重） | `torch.bfloat16` |
| **Attention 實作** | `sdpa`（驗證 4D 自訂遮罩時顯式切換為 `eager`） | `sdpa`（驗證 4D 自訂遮罩時顯式切換為 `eager`） |
| **預設模型 `model_id`** | `Qwen/Qwen2.5-0.5B-Instruct` | `Qwen/Qwen2.5-1.5B-Instruct` |
| **微調策略 `use_lora`** | `True`（LoRA + 必要時 Gradient Checkpointing / 8-bit AdamW） | `False`（或大秩 LoRA） |
| **GRPO `group_size`** | `4`（3-number Countdown, `max_new_tokens=192`） | `8`（4-number Countdown, `max_new_tokens=384`） |
| **跨 Notebook 依賴** | 零硬性依賴：若 `CFG["save_dir"]` 無前置權重會自動現場訓練輕量備援 | 同左 |
| **付費 API Key** | **零需求**（NB 08 預設使用本地 4-bit 裁判模型，僅保留選配開關） | 同左 |

---

## 專案目錄結構

```text
post-training-colab-lab/
├── README.md
├── scripts/
│   └── validate_notebooks.py          # 同時驗證全部 12 本 .ipynb 與 13 份 .html 儀表板
├── dashboards/
│   ├── index.html                     # Distill.pub 風格課程總覽門戶（100% 離線可用）
│   ├── nb01_dashboard.html            # NB 01 獨立互動儀表板
│   ├── ...
│   ├── nb08_dashboard.html            # NB 08 獨立互動儀表板
│   ├── nb09_dashboard.html            # NB 09 獨立互動儀表板
│   ├── nb10_dashboard.html            # NB 10 獨立互動儀表板
│   ├── nb11_dashboard.html            # NB 11 獨立互動儀表板
│   └── nb12_dashboard.html            # NB 12 獨立互動儀表板
└── notebooks/
    ├── 01_sft_data_pipeline_and_masking_traps.ipynb
    ├── 02_sft_internals_packing_and_vram_accounting.ipynb
    ├── 03_reward_modeling_dpo_and_simpo_from_scratch.ipynb
    ├── 04_offline_alignment_failure_debugging_lab.ipynb
    ├── 05_rlvr_and_grpo_from_scratch.ipynb
    ├── 06_online_rl_stability_and_debugging_lab.ipynb
    ├── 07_post_training_systems_vllm_and_logprob_mismatch.ipynb
    ├── 08_eval_passk_llm_judge_and_alignment_tax.ipynb
    ├── 09_distributed_training_fsdp_zero_and_memory_math.ipynb
    ├── 10_agentic_multi_turn_rl_and_tool_use.ipynb
    ├── 11_ppo_gae_and_online_rlhf_with_reward_model.ipynb
    └── 12_rejection_sampling_prm_and_distillation.ipynb
```

---

## 自動化驗證（Validation）

執行單一指令即可驗證全部 12 本 Notebook（JSON Schema、Python AST、T4 安全規則、`CFG`/`clear_vram()`、`assert` 單元測試、Matplotlib 圖表、Dashboard 水合與匯出）以及全部 13 份 HTML 儀表板（Zero-CDN、JS 語法、作用域 ID、繁體中文一致性）：

```bash
python3 scripts/validate_notebooks.py
```

若僅驗證單一 Notebook 或儀表板：

```bash
python3 scripts/validate_notebooks.py notebooks/01_sft_data_pipeline_and_masking_traps.ipynb dashboards/nb01_dashboard.html
```
