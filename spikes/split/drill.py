#!/usr/bin/env python3
"""Stop the VM in the middle of a reply and record what this Mac does about it.

Starts the same split as split.py, asks for a very long reply, and says when to stop the VM.
From then on it keeps the time itself, so a frozen reply cannot be mistaken for a slow one.
"""

import http.client
import json
import re
import sys
import threading
import time
import urllib.request

import split
import bench  # found through the path that split sets up

URL = "http://127.0.0.1:8080"
# Long enough that the reply is still arriving minutes later, so there is time to stop the VM.
MAX_TOKENS = 6000


def follow(url: str, server, silence_limit: float = 180, quiet_after: float = 5,
           cue_after: int = 20, settle: float = 2) -> dict:
    """Stream one long reply and say how it ended."""
    words: list[float] = []  # when each piece of the reply arrived
    ended: list[str | None] = []  # None for a finished reply, otherwise what went wrong

    def read() -> None:
        body = {"messages": [{"role": "user", "content": bench.PROMPTS["short"]}],
                "max_tokens": MAX_TOKENS, "ignore_eos": True, "stream": True}
        request = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
        finished = False
        try:
            with bench.HTTP.open(request, timeout=silence_limit + 60) as response:
                for raw in response:
                    if not raw.startswith(b"data:"):
                        continue
                    payload = raw[5:].strip()
                    if payload == b"[DONE]":
                        break
                    chunk = json.loads(payload)
                    if "error" in chunk:
                        ended.append(f"server error: {chunk['error']}")
                        return
                    for choice in chunk.get("choices") or []:
                        finished = finished or bool(choice.get("finish_reason"))
                        delta = choice.get("delta") or {}
                        if any(delta.get(k) for k in ("content", "reasoning", "reasoning_content")):
                            words.append(time.monotonic())
            ended.append(None if finished else "the reply stopped before it finished")
        except (OSError, ValueError, http.client.HTTPException) as error:
            ended.append(str(error))

    start = time.monotonic()
    threading.Thread(target=read, daemon=True).start()
    cued, note_at, silent = False, quiet_after, 0.0
    try:
        while True:
            silent = time.monotonic() - (words[-1] if words else start)
            if not cued and len(words) >= cue_after:
                print("\n>>> STOP THE VM NOW, with UTM's stop button. Then leave this window alone. <<<\n",
                      flush=True)
                cued = True
            if ended:
                outcome = "finished" if ended[0] is None else "failed"
                break
            if server.poll() is not None:
                outcome = "quit"
                break
            if silent >= silence_limit:
                outcome = "frozen"
                break
            if silent < quiet_after:
                note_at = quiet_after
            elif silent >= note_at:
                print(f"  no words for {silent:.0f}s", flush=True)
                note_at += 30
            time.sleep(0.05)
        if outcome == "failed":
            # A program that aborts drops the connection a moment before it has exited.
            time.sleep(settle)
            if server.poll() is not None:
                outcome = "quit"
    except KeyboardInterrupt:
        outcome = "interrupted"
    return {"outcome": outcome, "words": len(words), "silent_s": round(silent, 1),
            "error": ended[0] if ended else None, "exit_code": server.poll()}


def describe(result: dict) -> str:
    silent = f"{result['silent_s']:.0f}s"
    return {
        "frozen": f"The reply froze. No words for {silent} and no error.",
        "quit": f"The program on this Mac quit (exit code {result['exit_code']}).",
        "failed": f"The request failed: {result['error']}. The program on this Mac kept running.",
        "finished": "The reply finished before the VM was stopped. Run this again and stop it sooner.",
        "interrupted": f"You stopped the test after {silent} without a word.",
    }[result["outcome"]]


def main() -> int:
    archive = split.fetch(*split.ENGINE, split.FILES / "share")
    model = split.fetch(*split.MODEL, split.FILES)
    engine = split.unpack(archive)
    worker = split.start_worker()

    split.RESULTS.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    log = split.RESULTS / f"{stamp}-VM-drill.log"
    command = split.server_command(engine, model, ["--rpc", f"{worker}:{split.WORKER_PORT}"])
    print(f"The VM at {worker} is ready. Loading the model across both machines...", flush=True)
    server = bench.start_server(command, URL, log, 300)
    try:
        if not split.vm_holds_a_share(log.read_text(errors="replace")):
            return 1
        print("\nAsking for a long reply...", flush=True)
        result = follow(URL, server)
        print("\n" + describe(result), flush=True)
        result["answers_again"] = None
        if result["outcome"] in ("frozen", "failed"):
            try:
                # 20s is under llama-server's 30s ping, which would otherwise keep a stuck request open.
                bench.chat_once(URL, bench.PROMPTS["short"], 16, None, 20)
                result["answers_again"] = "yes"
            except (bench.RunError, KeyboardInterrupt) as error:
                result["answers_again"] = f"no ({str(error) or 'you stopped it'})"
            print(f"A new request afterwards was answered: {result['answers_again']}")
    finally:
        bench.stop(server)

    result["server_said"] = [line for line in log.read_text(errors="replace").splitlines()
                             if re.search(r"Remote RPC|send failed|recv failed|recv returned 0", line)][-5:]
    for line in result["server_said"]:
        print(f"  llama.cpp said: {line}")
    path = split.RESULTS / f"{stamp}-VM-drill.json"
    path.write_text(json.dumps(result, indent=2))
    print(f"  saved {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
