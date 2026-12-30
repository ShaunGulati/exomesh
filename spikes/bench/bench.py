#!/usr/bin/env python3
"""Measure an OpenAI-compatible chat server: first-token delay, tokens per second, peak memory.

The same client measures one Mac or a split across several, because mlx_lm.server,
llama-server and the split tools all serve this API. Standard library only.

    bench.py [options] -- SERVER COMMAND...   start the server, measure it, stop it
    bench.py --url http://host:port           measure a server that is already running
"""

from __future__ import annotations

import argparse
import ctypes
import http.client
import json
import os
import platform
import re
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

# Prompts and replies must never travel through an HTTP proxy from the environment.
HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))

TEAMS = ["harbour", "orchard", "foundry", "library", "clinic", "depot", "studio", "garage"]
TASKS = ["moved its review to Friday", "ordered new shelving", "closed two old tickets",
         "reported a leaking window", "trained a new starter", "changed its door code rota"]


def made_up_report(lines: int = 120) -> str:
    """Invented text, so no real document is ever needed to test long prompts."""
    return "\n".join(
        f"Week {i + 1}: the {TEAMS[i % len(TEAMS)]} team {TASKS[(i * 5) % len(TASKS)]} "
        f"and logged {17 + (i * 13) % 71} hours."
        for i in range(lines)
    )


PROMPTS = {
    "short": "Explain how a bicycle stays upright, in detail, for a curious adult.",
    "long": "Here is an internal report.\n\n" + made_up_report()
    + "\n\nSummarise what each team did, one paragraph per team.",
}


class RunError(Exception):
    pass


def chat_once(url: str, prompt: str, max_tokens: int, model: str | None, timeout: float) -> dict:
    # A unique first line stops the server reusing the last run's processed prompt.
    body = {
        "messages": [{"role": "user", "content": f"Request {uuid.uuid4().hex}.\n{prompt}"}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if model:
        body["model"] = model
    request = urllib.request.Request(
        url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    first = last = usage = finish = None
    text = []
    start = time.perf_counter()
    try:
        with HTTP.open(request, timeout=timeout) as response:
            for raw in response:
                line = raw.decode().strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                chunk = json.loads(payload)
                if "error" in chunk:
                    raise RunError(f"server error: {chunk['error']}")
                usage = chunk.get("usage") or usage
                for choice in chunk.get("choices") or []:
                    finish = choice.get("finish_reason") or finish
                    delta = choice.get("delta") or {}
                    piece = "".join(delta.get(k) or "" for k in ("content", "reasoning", "reasoning_content"))
                    if piece:
                        last = time.perf_counter()
                        first = first or last
                        text.append(piece)
    except (OSError, ValueError, http.client.HTTPException) as error:
        raise RunError(str(error)) from error

    if first is None:
        raise RunError("the reply was empty")
    if finish is None:
        raise RunError("the stream ended before the reply finished")
    if not usage or not usage.get("completion_tokens"):
        raise RunError("the server did not report a token count")
    tokens = usage["completion_tokens"]
    if tokens < 2 or last <= first:
        raise RunError(f"too few tokens to time ({tokens})")
    return {
        "ttft_s": first - start,
        "tok_s": (tokens - 1) / (last - first),
        "tokens": tokens,
        "prompt_tokens": usage.get("prompt_tokens"),
        "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
        "finish": finish,
        "sample": "".join(text)[:200],
    }


def peak_memory_bytes(pid: int) -> int | None:
    """Highest physical footprint the process has had, which includes GPU memory on Apple Silicon."""
    if sys.platform != "darwin":
        return None
    libproc = ctypes.CDLL("/usr/lib/libproc.dylib")
    buffer = ctypes.create_string_buffer(1024)
    if libproc.proc_pid_rusage(pid, 4, buffer) != 0:
        return None
    # struct rusage_info_v4: a 16-byte uuid, then uint64 fields; index 28 is ri_lifetime_max_phys_footprint.
    return ctypes.c_uint64.from_buffer(buffer, 16 + 28 * 8).value


def output_of(*command: str) -> str:
    try:
        return subprocess.run(command, capture_output=True, text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def swapouts() -> int | None:
    match = re.search(r"Swapouts:\s+(\d+)", output_of("vm_stat"))
    return int(match.group(1)) if match else None


def swapped_since(before: int | None) -> float | None:
    after = swapouts()
    if before is None or after is None:
        return None
    return round((after - before) * os.sysconf("SC_PAGE_SIZE") / 1e9, 3)


def machine() -> dict:
    return {
        "chip": output_of("sysctl", "-n", "machdep.cpu.brand_string") or platform.processor(),
        "memory_gb": round(int(output_of("sysctl", "-n", "hw.memsize") or 0) / 2**30),
        "os": platform.mac_ver()[0] or platform.platform(),
        "power": output_of("pmset", "-g", "batt").split("\n")[0],
        "load_average": [round(x, 2) for x in os.getloadavg()],
    }


def answers(url: str) -> bool:
    for path in ("/health", "/v1/models"):
        try:
            with HTTP.open(url + path, timeout=2) as response:
                return response.status == 200
        except urllib.error.HTTPError as error:
            if error.code != 404:
                return False
        except (OSError, http.client.HTTPException):
            return False
    return False


def start_server(command: list[str], url: str, log: Path, wait: float) -> subprocess.Popen:
    if answers(url):
        raise SystemExit(f"Something is already serving {url}. Stop it, or pick another --url.")
    with log.open("w") as out:
        # Offline, so a missing model fails loudly instead of downloading during a measurement.
        server = subprocess.Popen(command, stdout=out, stderr=out, env={**os.environ, "HF_HUB_OFFLINE": "1"})
    deadline = time.monotonic() + wait
    while time.monotonic() < deadline and server.poll() is None:
        if answers(url):
            return server
        time.sleep(0.2)
    stop(server)
    tail = "\n".join(log.read_text(errors="replace").splitlines()[-15:])
    raise SystemExit(f"The server did not become ready. Last lines of {log}:\n{tail}")


def stop(server: subprocess.Popen) -> None:
    server.terminate()
    try:
        server.wait(timeout=15)
    except subprocess.TimeoutExpired:
        server.kill()
        server.wait()


def spread(values: list[float]) -> dict:
    return {"median": statistics.median(values), "min": min(values), "max": max(values)}


def measure(args: argparse.Namespace) -> dict:
    results = {}
    failures = []
    # Unreported first request: it pays for loading the model and compiling GPU kernels.
    try:
        chat_once(args.url, PROMPTS["short"], 16, args.model, args.timeout)
    except RunError as error:
        failures.append(f"warm-up: {error}")
        return {"prompts": results, "failures": failures}

    runs: dict[str, list[dict]] = {name: [] for name in PROMPTS}
    # Counted from here so that swapping caused by loading the model is kept apart.
    swapped_before = swapouts()
    # Alternate prompts so heat and background load affect both alike.
    for number in range(args.runs):
        for name, prompt in PROMPTS.items():
            try:
                run = chat_once(args.url, prompt, args.max_tokens, args.model, args.timeout)
            except RunError as error:
                failures.append(f"{name} run {number + 1}: {error}")
                continue
            runs[name].append(run)
            print(f"  {name} {number + 1}/{args.runs}: first token {run['ttft_s']:.2f}s, "
                  f"{run['tok_s']:.1f} tok/s, {run['tokens']} tokens", flush=True)
    swapped = swapped_since(swapped_before)

    for name, done in runs.items():
        if done:
            results[name] = {
                "prompt_tokens": done[0]["prompt_tokens"],
                "cached_tokens": max(r["cached_tokens"] or 0 for r in done),
                "ttft_s": spread([r["ttft_s"] for r in done]),
                "tok_s": spread([r["tok_s"] for r in done]),
                "runs": done,
            }
    return {"prompts": results, "failures": failures, "swapped_gb_while_timing": swapped}


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    command = []
    if "--" in argv:
        split = argv.index("--")
        argv, command = argv[:split], argv[split + 1:]

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--label", default="run", help="name for this setup, used in the results file")
    parser.add_argument("--model", help="model name to send; needed only by servers that require it")
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--timeout", type=float, default=600, help="seconds without data before a run fails")
    parser.add_argument("--startup-timeout", type=float, default=300)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "results")
    args = parser.parse_args(argv)
    args.url = args.url.rstrip("/")
    args.out.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")

    report = {"label": args.label, "when": stamp, "url": args.url, "command": command, "machine": machine()}
    server = start_server(command, args.url, args.out / f"{stamp}-{args.label}.log", args.startup_timeout) if command else None
    peak = None
    try:
        report.update(measure(args))
        if server:
            peak = peak_memory_bytes(server.pid)
            if server.poll() is not None:
                report["failures"].append(f"the server exited with code {server.returncode}")
    finally:
        if server:
            stop(server)

    report["peak_memory_gb"] = round(peak / 1e9, 2) if peak else None
    path = args.out / f"{stamp}-{args.label}.json"
    path.write_text(json.dumps(report, indent=2))

    print(f"\n{args.label} on {report['machine']['chip']}, {report['machine']['memory_gb']} GB")
    for name, result in report["prompts"].items():
        t, s = result["ttft_s"], result["tok_s"]
        print(f"  {name:5} ({result['prompt_tokens']} prompt tokens, {len(result['runs'])} runs): "
              f"{s['median']:.1f} tok/s ({s['min']:.1f} to {s['max']:.1f}), "
              f"first token {t['median']:.2f}s ({t['min']:.2f} to {t['max']:.2f})")
    print(f"  peak memory: {report['peak_memory_gb']} GB" if peak else "  peak memory: not measured")
    if report.get("swapped_gb_while_timing"):
        print(f"  WARNING: {report['swapped_gb_while_timing']} GB was swapped to disk during the timed runs, "
              "which can slow them; check the range")
    for failure in report["failures"]:
        print(f"  FAILED {failure}")
    print(f"  saved {path}")
    return 1 if report["failures"] or not report["prompts"] else 0


if __name__ == "__main__":
    sys.exit(main())
