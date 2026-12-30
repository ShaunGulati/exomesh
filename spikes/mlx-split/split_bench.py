#!/usr/bin/env python3
"""Phase 0 MLX 2-stage pipeline split, boundary serialization, parity & failover spike.

Proves on real Apple Silicon hardware:
1. Exact layer splitting with serialized byte boundaries (no shared mx.array across stages).
2. FP16 vs per-token INT8 boundary payload size and numerical parity (max diff, cosine sim, KL div, token match).
3. Simulated WAN RTT impact (0 ms, 20 ms, 50 ms one-way hop delay).
4. Path A failover replay: wipe caches mid-generation, re-prefill committed tokens, verify identical continuation.
"""

from __future__ import annotations

import argparse
import json
import time
from typing import Any

import mlx.core as mx
import numpy as np
from mlx_lm import load
from mlx_lm.models.base import create_attention_mask
from mlx_lm.models.cache import make_prompt_cache


def serialize_fp16(h: mx.array) -> bytes:
    mx.eval(h)
    arr = np.array(h.astype(mx.float16), copy=False)
    return arr.tobytes()


def deserialize_fp16(data: bytes, shape: tuple[int, ...]) -> mx.array:
    arr = np.frombuffer(data, dtype=np.float16).reshape(shape)
    return mx.array(arr)


def serialize_int8_per_token(h: mx.array) -> bytes:
    """Symmetric per-token INT8 quantization: [float16 scales (B*S)] + [int8 values]."""
    mx.eval(h)
    x = np.array(h.astype(mx.float32), copy=False)
    max_abs = np.max(np.abs(x), axis=-1, keepdims=True)
    scale = np.where(max_abs > 0, max_abs / 127.0, 1.0).astype(np.float16)
    q = np.clip(np.rint(x / scale.astype(np.float32)), -127, 127).astype(np.int8)
    return scale.tobytes() + q.tobytes()


def deserialize_int8_per_token(data: bytes, shape: tuple[int, ...]) -> mx.array:
    b, s, d = shape
    scale_bytes = b * s * 2
    scale = np.frombuffer(data[:scale_bytes], dtype=np.float16).reshape(b, s, 1).astype(np.float32)
    q = np.frombuffer(data[scale_bytes:], dtype=np.int8).reshape(b, s, d).astype(np.float32)
    return mx.array((q * scale).astype(np.float16))


def run_stage0(inner: Any, tokens: mx.array, cache: list[Any], split_idx: int) -> mx.array:
    h = inner.embed_tokens(tokens)
    mask = create_attention_mask(h, cache[0])
    for layer, c in zip(inner.layers[:split_idx], cache[:split_idx]):
        h = layer(h, mask, c)
    return h


def run_stage1(model: Any, inner: Any, h: mx.array, cache: list[Any], split_idx: int) -> mx.array:
    mask = create_attention_mask(h, cache[split_idx])
    for layer, c in zip(inner.layers[split_idx:], cache[split_idx:]):
        h = layer(h, mask, c)
    h = inner.norm(h)
    if getattr(model.args, "tie_word_embeddings", False):
        return inner.embed_tokens.as_linear(h)
    return model.lm_head(h)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def kl_divergence_from_logits(ref_logits: np.ndarray, test_logits: np.ndarray) -> float:
    r = ref_logits - np.max(ref_logits)
    t = test_logits - np.max(test_logits)
    pr = np.exp(r)
    pr /= np.sum(pr)
    pt = np.exp(t)
    pt /= np.sum(pt)
    eps = 1e-12
    return float(np.sum(pr * np.log((pr + eps) / (pt + eps))))


def run_reference(
    model: Any, prompt_tokens: list[int], max_new_tokens: int
) -> tuple[list[int], np.ndarray, float, float]:
    cache = make_prompt_cache(model)
    inp = mx.array([prompt_tokens])
    t0 = time.perf_counter()
    logits = model(inp, cache=cache)
    first_logits = logits[0, -1, :].astype(mx.float32)
    next_tok = int(mx.argmax(first_logits).item())
    mx.eval(first_logits)
    ttft_ms = (time.perf_counter() - t0) * 1000.0
    ref_first = np.array(first_logits, copy=True)

    generated = [next_tok]
    td0 = time.perf_counter()
    for _ in range(max_new_tokens - 1):
        logits = model(mx.array([[next_tok]]), cache=cache)
        last = logits[0, -1, :]
        next_tok = int(mx.argmax(last).item())
        generated.append(next_tok)
    decode_s = time.perf_counter() - td0
    tok_s = (max_new_tokens - 1) / decode_s if decode_s > 0 else 0.0
    return generated, ref_first, ttft_ms, tok_s


def run_split(
    model: Any,
    prompt_tokens: list[int],
    max_new_tokens: int,
    split_idx: int,
    boundary_mode: str,
    one_way_rtt_ms: float = 0.0,
    inject_fail_at: int | None = None,
) -> dict[str, Any]:
    inner = model.model
    ser = serialize_fp16 if boundary_mode == "fp16" else serialize_int8_per_token
    deser = deserialize_fp16 if boundary_mode == "fp16" else deserialize_int8_per_token

    cache = make_prompt_cache(model)
    inp = mx.array([prompt_tokens])

    t0 = time.perf_counter()
    h0 = run_stage0(inner, inp, cache, split_idx)
    shape = tuple(int(x) for x in h0.shape)
    blob = ser(h0)
    prefill_bytes = len(blob)
    if one_way_rtt_ms > 0:
        time.sleep(one_way_rtt_ms / 1000.0)
    h1 = deser(blob, shape)
    logits = run_stage1(model, inner, h1, cache, split_idx)
    first_logits = logits[0, -1, :].astype(mx.float32)
    next_tok = int(mx.argmax(first_logits).item())
    mx.eval(first_logits)
    ttft_ms = (time.perf_counter() - t0) * 1000.0
    first_np = np.array(first_logits, copy=True)

    generated = [next_tok]
    decode_bytes_samples: list[int] = []
    recovery_ms: float | None = None
    td0 = time.perf_counter()

    for step in range(1, max_new_tokens):
        if inject_fail_at is not None and step == inject_fail_at:
            # Path A failover replay: wipe BOTH stage caches and re-prefill committed tokens.
            tr0 = time.perf_counter()
            cache = make_prompt_cache(model)
            committed = mx.array([prompt_tokens + generated])
            rh0 = run_stage0(inner, committed, cache, split_idx)
            rshape = tuple(int(x) for x in rh0.shape)
            rblob = ser(rh0)
            if one_way_rtt_ms > 0:
                time.sleep(one_way_rtt_ms / 1000.0)
            rh1 = deser(rblob, rshape)
            rlogits = run_stage1(model, inner, rh1, cache, split_idx)
            last = rlogits[0, -1, :]
            next_tok = int(mx.argmax(last).item())
            mx.eval(last)
            recovery_ms = (time.perf_counter() - tr0) * 1000.0
            generated.append(next_tok)
            continue

        h0 = run_stage0(inner, mx.array([[next_tok]]), cache, split_idx)
        shape = tuple(int(x) for x in h0.shape)
        blob = ser(h0)
        decode_bytes_samples.append(len(blob))
        if one_way_rtt_ms > 0:
            time.sleep(one_way_rtt_ms / 1000.0)
        h1 = deser(blob, shape)
        logits = run_stage1(model, inner, h1, cache, split_idx)
        last = logits[0, -1, :]
        next_tok = int(mx.argmax(last).item())
        generated.append(next_tok)

    decode_s = time.perf_counter() - td0
    tok_s = (max_new_tokens - 1) / decode_s if decode_s > 0 else 0.0
    return {
        "boundary_mode": boundary_mode,
        "one_way_rtt_ms": one_way_rtt_ms,
        "generated": generated,
        "first_logits": first_np,
        "ttft_ms": round(ttft_ms, 2),
        "decode_tok_s": round(tok_s, 2),
        "prefill_bytes": prefill_bytes,
        "decode_bytes_per_tok": int(np.median(decode_bytes_samples)) if decode_bytes_samples else 0,
        "recovery_ms": round(recovery_ms, 2) if recovery_ms is not None else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="mlx-community/Qwen2.5-1.5B-Instruct-4bit")
    parser.add_argument("--split-ratio", type=float, default=0.75, help="Fraction of layers on Stage 0 (M3 Pro ~0.75 vs M1 Air 8GB ~0.25)")
    parser.add_argument("--max-tokens", type=int, default=24)
    args = parser.parse_args()

    print(f"Loading {args.model}...")
    model, tokenizer = load(args.model)
    inner = model.model
    num_layers = len(inner.layers)
    hidden_size = model.args.hidden_size
    split_idx = max(1, min(num_layers - 1, round(num_layers * args.split_ratio)))

    prompt = "Explain in two short sentences why pipeline parallelism works better than tensor parallelism over the internet."
    prompt_tokens = tokenizer.encode(prompt)

    mx.reset_peak_memory()
    ref_tokens, ref_logits, ref_ttft, ref_tok_s = run_reference(model, prompt_tokens, args.max_tokens)
    peak_mem_mb = mx.get_peak_memory() / (1024 * 1024)

    results = []
    for mode, rtt in [("fp16", 0.0), ("int8", 0.0), ("fp16", 20.0), ("fp16", 50.0)]:
        r = run_split(model, prompt_tokens, args.max_tokens, split_idx, mode, one_way_rtt_ms=rtt)
        logits_np = r.pop("first_logits")
        gen = r.pop("generated")
        r["max_abs_logit_diff"] = round(float(np.max(np.abs(ref_logits - logits_np))), 5)
        r["cosine_sim"] = round(cosine_similarity(ref_logits, logits_np), 7)
        r["kl_divergence"] = round(kl_divergence_from_logits(ref_logits, logits_np), 7)
        r["exact_token_match"] = gen == ref_tokens
        r["matching_prefix_len"] = next((i for i, (a, b) in enumerate(zip(gen, ref_tokens)) if a != b), len(ref_tokens))
        results.append(r)

    # Path A failover replay test at step 12.
    fo = run_split(model, prompt_tokens, args.max_tokens, split_idx, "fp16", one_way_rtt_ms=0.0, inject_fail_at=12)
    fo.pop("first_logits")
    fo_gen = fo.pop("generated")
    fo["exact_token_match_after_failover"] = fo_gen == ref_tokens

    report = {
        "model": args.model,
        "num_layers": num_layers,
        "hidden_size": hidden_size,
        "stage0_layers": f"0..{split_idx - 1} ({split_idx} layers)",
        "stage1_layers": f"{split_idx}..{num_layers - 1} ({num_layers - split_idx} layers)",
        "prompt_tokens": len(prompt_tokens),
        "generated_tokens": args.max_tokens,
        "reference": {
            "ttft_ms": round(ref_ttft, 2),
            "decode_tok_s": round(ref_tok_s, 2),
            "peak_metal_mem_mb": round(peak_mem_mb, 1),
            "sample_output": tokenizer.decode(ref_tokens),
        },
        "split_runs": results,
        "failover_path_a": fo,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
