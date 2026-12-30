#!/usr/bin/env python3
"""Analyze DeepSeek-V4.1-Flash-1214 config.json and model.safetensors.index.json.

Produces exact per-component shard and tensor counts to verify parameter totals,
non-uniform modules (Engram, vision, MTP, embeddings), and per-layer file counts.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
cfg = json.loads((ROOT / "deepseek_v41_config.json").read_text())
idx = json.loads((ROOT / "deepseek_v41_index.json").read_text())

weight_map: dict[str, str] = idx["weight_map"]
metadata = idx.get("metadata", {})

print("=== CONFIG SUMMARY ===")
for k in [
    "architectures",
    "model_type",
    "hidden_size",
    "num_hidden_layers",
    "num_attention_heads",
    "num_key_value_heads",
    "vocab_size",
    "max_position_embeddings",
    "n_routed_experts",
    "n_shared_experts",
    "num_experts_per_tok",
    "engram_layer_ids",
    "num_nextn_predict_layers",
    "kv_lora_rank",
    "q_lora_rank",
    "torch_dtype",
    "hc_mult",
    "n_streams",
]:
    if k in cfg:
        print(f"  {k}: {cfg[k]}")

print("\n=== ALL TOP-LEVEL CONFIG KEYS ===")
print(sorted(cfg.keys()))

print("\n=== INDEX METADATA ===")
print(json.dumps(metadata, indent=2))
print(f"Total tensors in weight_map: {len(weight_map)}")
print(f"Unique safetensors shard files: {len(set(weight_map.values()))}")

# Group tensor names by structural component
group_counts: Counter[str] = Counter()
layer_tensors: dict[int, list[str]] = defaultdict(list)
engram_layers: Counter[int] = Counter()
special_prefixes: Counter[str] = Counter()

for name in weight_map:
    m = re.search(r"layers\.(\d+)\.", name)
    if m:
        lid = int(m.group(1))
        layer_tensors[lid].append(name)
        if "engram" in name.lower():
            engram_layers[lid] += 1
        # categorize by module after layer id
        tail = name[m.end() :]
        mod = tail.split(".")[0]
        group_counts[f"layer_mod:{mod}"] += 1
    else:
        prefix = ".".join(name.split(".")[:3])
        special_prefixes[prefix] += 1

print("\n=== NON-LAYER TENSOR PREFIXES ===")
for k, v in sorted(special_prefixes.items()):
    print(f"  {k}: {v} tensors")

print("\n=== PER-LAYER MODULE COUNTS (across all layers) ===")
for k, v in sorted(group_counts.items()):
    print(f"  {k}: {v} tensors")

print("\n=== LAYERS WITH ENGRAM TENSORS ===")
for lid, cnt in sorted(engram_layers.items()):
    print(f"  layer {lid}: {cnt} engram tensors")

print("\n=== NON-UNIFORM LAYER TENSOR COUNTS ===")
cnt_hist: Counter[int] = Counter(len(v) for v in layer_tensors.values())
print(f"  Layer tensor-count histogram: {dict(sorted(cnt_hist.items()))}")
for lid in sorted(layer_tensors):
    if len(layer_tensors[lid]) != cnt_hist.most_common(1)[0][0]:
        print(f"  layer {lid}: {len(layer_tensors[lid])} tensors")

# Print sample tensor names for special components
print("\n=== SAMPLE ENGRAM TENSOR NAMES ===")
for name in sorted(n for n in weight_map if "engram" in n.lower())[:12]:
    print(f"  {name} -> {weight_map[name]}")

print("\n=== SAMPLE NON-LAYER TENSOR NAMES (first 30) ===")
non_layer = sorted(n for n in weight_map if not re.search(r"layers\.(\d+)\.", n))
for name in non_layer[:30]:
    print(f"  {name} -> {weight_map[name]}")
print(f"  ... ({len(non_layer)} total non-layer tensors)")
