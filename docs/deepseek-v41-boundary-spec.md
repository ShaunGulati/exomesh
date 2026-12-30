# DeepSeek-V4.1-Flash-1214 Exact Shard & Boundary Spec (Phase 0)

> Verified directly against Hugging Face `config.json`, `model.safetensors.index.json`, and file-blob metadata for `deepseek-ai/DeepSeek-V4.1-Flash-1214` on **2026-12-29** (reproducible via [inspect_deepseek_v41.py](../scripts/inspect_deepseek_v41.py)).

## 1. Byte-Exact File Layout (48 safetensors, 510,296,712,944 bytes = 510.30 GB)

| Safetensors Shard(s) | Component | Exact Size (decimal GB) | Notes |
|---|---|---|---|
| `00001` | Vision encoder (32 blocks) + aligner | **0.15 GB** | Optional for text-only inference |
| `00002` | `embed.weight` + image special tokens | **1.32 GB** | Vocab `129,280 × 5,120` (BF16) |
| `00003` – `00042` | 40 backbone layers (`layers.0` – `layers.39`), 1 shard/layer | **296.50 GB** (~7.39–7.43 GB/layer) | Mixed FP8 (`block 32×32`, `ue8m0`) + FP4 routed experts (384 experts, 6 active) |
| `00043` | `head.weight` + final `norm.weight` | **1.32 GB** | `tie_word_embeddings: false` |
| `00044` – `00046` | 3 MTP / `dspark` speculative layers (`mtp.0`–`mtp.2`) | **7.93 GB** (2.65 + 2.57 + 2.71 GB) | 128 routed experts, 3 active, targets layers `[37, 38, 39]`, `dspark_block_size: 5` |
| `00047` | **Layer 1 Engram module** (`layers.1.engram.*`) | **101.54 GB** | `384,006,168 × 256` (~98.3B params) + scales/projections |
| `00048` | **Layer 14 Engram module** (`layers.14.engram.*`) | **101.54 GB** | `384,016,682 × 256` (~98.3B params) + scales/projections |
| **Total** | | **510.30 GB** | `index.metadata.total_size = 510,286,023,000` (delta = safetensors headers) |

### Resolving the 15B Parameter Gap (`763B − 748B`)
The missing ~15B parameters reported between `552B backbone + 196B Engram = 748B` and `763B total stored` are accounted for by the **non-backbone modules** visible in `weight_map` and `config.json`:
- **3 MTP / `dspark` layers (`mtp.0–2`):** 7.93 GB of FP8/FP4 weights (128 routed experts each + attention/heads/markov & confidence heads).
- **Vision encoder (32 layers) + aligner:** 0.15 GB.
- **`embed.weight` + `head.weight` (`tie_word_embeddings: false`):** 2.64 GB combined (~1.32B params).
- **Additional quantization scales & Hyper-Connection/indexer tensors** across 96,085 total tensors.

## 2. Non-Uniform Layers & Cross-Stage Dependencies

From `text_config` and the tensor-count histogram (`{2334: 31, 2337: 4, 2340: 1, 2341: 1, 2342: 2, 2348: 1}`):

| Layer(s) | Tensor Count | Special Role | Pipeline Implication |
|---|---|---|---|
| Most layers (31) | 2,334 | Standard HC-MoE layer | Carries 4-stream Hyper-Connection state |
| `1` | 2,340 (+6) | **Engram #1** (`00047`, 101.54 GB) | Requires token IDs / n-gram hash keys + fast NVMe random-read if SSD-offloaded |
| `2, 8` | 2,342 (+8) | **Encoder KV + Indexer source** | Produces compressed global KV + lightning-indexer state consumed downstream |
| `14` | 2,348 (+14) | **Engram #2 + Encoder KV + Indexer source** | Heaviest layer (`00048`, 101.54 GB + token hash + KV/index outputs!) |
| `20` | 2,341 (+7) | **Encoder→Decoder bridge** (`kv`, `index`, `candidate_source_layer_id`) | Emits `candidate_topk_blocks=2048` (`block_size=8`) + global KV + index state |
| `24, 28, 32, 36` | 2,337 (+3) | **Decoder Indexer source** | Emits sparse-attention index state |
| `37, 38, 39` | 2,334 | **`dspark` MTP target layers** | Extra hidden-state taps if running speculative `mtp.0–2` layers |

## 3. Exact Per-Boundary Wire Payload (`BoundarySchema`)

Because **`hc_mult = 4`** and **`hidden_size = 5120`**:
- **Primary residual state per token:** `4 × 5120 = 20,480` elements (**4× larger** than a single `[5120]` hidden vector!).
  - BF16/FP16: **`40,960 bytes` (~40.0 KiB) / token**
  - FP8/INT8 (plus per-token scale): **~20.5 KiB / token**
- **Additional boundary fields (cut-dependent):**
  - Cut before/at Layer `1` or `14`: must forward **current token IDs / rolling 4-gram hash window** (`engram_max_ngram_size = 4`).
  - Cut crossing a `kv_source_layer_id` (`2, 8, 14, 20`): either keep producer/consumers co-located or serialize projected compressed KV (`head_dim = 512`, `num_key_value_heads = 1`, `qk_rope_head_dim = 64` → **exact bytes depend on `compress_ratios` and caching ownership** — must be derived directly from runtime implementation!).
  - Cut crossing `candidate_source_layer_id = 20`: must forward `candidate_topk_blocks` (`2048` block IDs, e.g., 4–8 KB if uint16/uint32, or keep Layer 20 grouped with decoder consumers).
- **Prefill bandwidth impact (residual stream only, before KV/index overhead):**
  - 10,000-token prompt × 40,960 B/token = **409.6 MB per boundary** (at BF16)!
  - On 20 Mbps upload (2.5 MB/s): **~164 seconds per boundary** (at BF16) or **~82 seconds** (at FP8/INT8)!
  - **Key takeaway:** Residential prefill on DeepSeek V4.1 Flash demands **chunked prefill pipelining + aggressive activation compression + keeping cuts strictly minimal (preferring 2–4 high-RAM machines)**!

## 4. Recommended Cut Strategy (Phase 3 Design)
- **Preferred minimal cut:** Avoid cutting right after `kv_source` or `engram` layers unnecessarily.
- **Example 2-node high-RAM split (e.g., 2× 256–512 GB unified machines):**
  - **Node 0:** `embed` + Encoder `layers.0–20` (+ `00047` & `00048` Engram on local NVMe/RAM) — keeps **both** Engram modules and **all** encoder `kv_source_layer_ids` (`2, 8, 14, 20`) + `candidate_source_layer_id` (`20`) local!
  - **Node 1:** Decoder `layers.21–39` + `head` (+ optional `mtp.0–2`) — receives the 4-stream residual state + encoder-projected global KV/candidate references across **one** clean boundary!
- **Example 4-node backbone split** (when total RAM per node is smaller): place cuts between independent layers, e.g. `[0–9]`, `[10–19]`, `[20–29]`, `[30–39]`, **explicitly accounting for** the `00047`/`00048` Engram shards on Node 0 and Node 1 (and KV/index state propagation across Node 0→1→2→3).

## 5. Implication for Phase 0/1 (MacBook Pro M3 Pro 18 GB + M1 Air 8 GB)
- Even a **single** shard of DeepSeek V4.1 Flash FP8/FP4 (`7.42 GB`) nearly maxes out an M1 Air 8 GB (usable ~3–4 GB) — confirming our Phase 1 plan to run **1.5B–3B / 7B–8B / 14B Q4** models on the founder's laptops first while locking this exact `BoundarySchema` contract into the protocol design from Day 1.
