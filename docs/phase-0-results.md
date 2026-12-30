# Phase 0 Spike Results (2026-12-29)

**Branch:** `phase-0-spike`  
**Test Machine:** Apple Silicon (12 cores: 6P + 6E, 18 GB unified memory — M3 Pro class), macOS, 181 GiB free disk.  
**Toolchain:** `rustc 1.98.0`, `cargo 1.98.0`, `uv 0.14.0`, `iroh 1.7.0`, `mlx 0.33.0`, `mlx-lm 0.32.2`, `mlx-metal 0.33.0`.

## Summary Verdict: **GO for Phase 1**
All three Phase 0 spikes built, ran, and passed with **exit code 0**:
1. **DeepSeek-V4.1-Flash-1214 boundary spec** ([deepseek-v41-boundary-spec.md](deepseek-v41-boundary-spec.md)) — exact 48-shard layout (`510.30 GB`) verified; resolved the `15B` parameter gap; caught `hc_mult=4` (`40,960 B/token` boundary — 4× naive single-stream estimate!) and isolated `101.54 GB` Engram files (`00047`, `00048`).
2. **Rust + `iroh 1.7.0` transport spike** ([main.rs](../spikes/iroh-ping/src/main.rs)) — confirmed key-addressed QUIC transport, automatic IP path selection, zero-IP advertisement in Relay-Privacy mode (`clear_ip_transports()`), and pre-allocation oversize-frame rejection.
3. **MLX 2-stage split spike** ([split_bench.py](../spikes/mlx-split/split_bench.py)) — confirmed exact layer splitting with serialized byte boundaries (no shared `mx.array`), exact token parity in FP16 (`kl=0.0`), 50% byte reduction with per-token INT8 (`24/24` token match, `kl=0.0027`), simulated WAN RTT scaling, and Path A failover replay (`122.8 ms` recovery, exact token match).

---

## Measured Numbers

### 1. `iroh-ping self-test` (debug build, local loopback — exit 0)
Command: `cargo run --offline --manifest-path spikes/iroh-ping/Cargo.toml -- self-test`

| Payload | Purpose | Path | RTT p50 | RTT p95 | RTT p99 | Throughput (RT) |
|---|---|---|---|---|---|---|
| 64 B | Control / ping | `direct-ip` | 0.53 ms | 1.18 ms | 1.73 ms | 0.24 MB/s |
| 14,336 B | Single-stream decode (`d=7168`, FP16) | `direct-ip` | 1.43 ms | 1.82 ms | 1.88 ms | 20.00 MB/s |
| **40,960 B** | **DeepSeek V4.1 `hc_mult=4` decode (BF16)** | `direct-ip` | **2.52 ms** | 2.87 ms | 2.92 ms | **32.49 MB/s** |
| 1,048,576 B | 1 MiB prefill chunk | `direct-ip` | 53.23 ms | 55.50 ms | 55.62 ms | 39.40 MB/s |

- `RELAY_PRIVACY_CHECK: OK (server_ip_addrs=0, client_ip_addrs=0)` (standard mode advertised 2 server / 3 client IP addresses).
- `OVERSIZE_FRAME_REJECTION: OK (max=16777216 bytes)`.
- *Note:* Release build (`--release`) will raise raw throughput further; loopback excludes real Wi-Fi/WAN latency.

### 2. `mlx-split` (`mlx-community/Qwen2.5-1.5B-Instruct-4bit`, 28L, `d=1536` — exit 0)
Split ratio `0.75`: **Stage 0 = layers `0..20` (21L, M3 Pro)**, **Stage 1 = layers `21..27` (7L, M1 Air 8 GB)**.  
Reference (full model, cold JIT on first call): `peak_metal_mem_mb = 950.0 MB`, `ttft = 1320.48 ms`, `decode = 85.20 tok/s`.

| Boundary Mode | One-Way Hop Delay | TTFT | Decode tok/s | Prefill Bytes (20 tok) | Decode Bytes/tok | Max Abs Logit Diff | Cosine Sim | KL Div | Token Match |
|---|---|---|---|---|---|---|---|---|---|
| **FP16** | 0 ms | 24.79 ms | **113.38** | 61,440 B | 3,072 B | **0.0** | **1.0000001** | **0.0** | **24/24** |
| **INT8 (per-tok)** | 0 ms | 30.08 ms | **110.25** | **30,760 B** | **1,538 B** | 0.84961 | 0.9988477 | 0.002747 | **24/24** |
| FP16 | 20 ms | 50.55 ms | 26.95 | 61,440 B | 3,072 B | 0.0 | 1.0000001 | 0.0 | 24/24 |
| FP16 | 50 ms | 96.29 ms | 14.06 | 61,440 B | 3,072 B | 0.0 | 1.0000001 | 0.0 | 24/24 |

- **Path A failover replay (Stage 1 dropped at token 12, both KV caches wiped):** `recovery_ms = 122.76 ms`, **`exact_token_match_after_failover = true` (24/24)**.
- *Caveat:* `split_bench.py` modeled **one-way forward hop delay only**; a real 2-Mac WAN link also pays the return token hop back to the requester (plus real serialization over Wi-Fi/internet).

---

## How to Run Live Between M3 Pro & M1 MacBook Air (8 GB)
1. **On the M1 Air** (or M3 Pro):
   ```bash
   cargo run --release --manifest-path spikes/iroh-ping/Cargo.toml -- server
   # Or test strict relay-only privacy mode:
   cargo run --release --manifest-path spikes/iroh-ping/Cargo.toml -- server --relay-only
   ```
   Copy the printed JSON `EndpointAddr`.
2. **On the other Mac:**
   ```bash
   cargo run --release --manifest-path spikes/iroh-ping/Cargo.toml -- client '<ENDPOINT_ADDR_JSON>'
   # Or relay-only:
   cargo run --release --manifest-path spikes/iroh-ping/Cargo.toml -- client '<ENDPOINT_ADDR_JSON>' --relay-only
   ```
3. **Bigger MLX model smoke test (optional, ~4.5 GB download):**
   ```bash
   spikes/mlx-split/.venv/bin/python spikes/mlx-split/split_bench.py --model mlx-community/Qwen2.5-7B-Instruct-4bit --split-ratio 0.75
   ```

---

## Open Items Before Phase 1
- **Not yet tested on real M1 hardware:** Verify M1 Air 8 GB peak memory headroom (target ≤ 3–4 GB usable) and FP16 numerical parity between M1 and M3 Pro silicon (plus thermal throttling under sustained prefill on the fanless Air).
- **Not yet tested across real NAT/CGNAT:** Run the live `iroh-ping` server/client commands above across two different networks (e.g., home Wi-Fi vs phone hotspot) to measure real direct-upgrade vs relay latency.
- **Note on `exomeshd` Phase 1 design:** Keep the MLX worker strictly in **FP16/Q4 canonical mode** for M1↔M5 compatibility, keep `iroh` binary protocol frame caps enforced before allocation, and model `BoundarySchema` explicitly per architecture so Phase 3 DeepSeek V4.1 Flash drops in cleanly.
