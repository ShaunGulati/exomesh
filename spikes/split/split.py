#!/usr/bin/env python3
"""Split one model between this Mac and a UTM virtual machine over llama.cpp's RPC link.

Start the VM on UTM's Shared Network, run this, and type the one line it prints into the VM.
A VM shares this Mac's chip and memory, so the speeds only show that the split runs.
"""

import functools
import hashlib
import http.server
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "bench"))
import bench  # noqa: E402

# UTM's Shared Network, the private network between this Mac and its VMs. This Mac is .1.
NETWORK = "192.168.64."
HOST = NETWORK + "1"
SERVE_PORT = 8642
WORKER_PORT = 50052
BLOCKED_HINT = ("macOS may be blocking this terminal. Check System Settings > Privacy & Security > "
                "Local Network.")
FILES = HERE / "files"
RESULTS = HERE.parent / "bench" / "results"
ENGINE = (
    "llama.tar.gz",
    "https://github.com/ggml-org/llama.cpp/releases/download/b13842/llama-b13842-bin-macos-arm64.tar.gz",
    "521315441466304bd7af15533003b6f95eb5e0ef6e204c7c5f1b9327a756b3bd",
)
MODEL = (
    "Qwen3.5-4B-Q4_K_M.gguf",
    "https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/resolve/e87f176479d0855a907a41277aca2f8ee7a09523/"
    "Qwen3.5-4B-Q4_K_M.gguf",
    "00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4",
)


def fetch(name: str, url: str, sha256: str, folder: Path) -> Path:
    path = folder / name
    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        part = folder / (name + ".part")
        subprocess.run(["curl", "-L", "--fail", "-C", "-", "-o", str(part), url], check=True)
        part.rename(path)
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while block := file.read(1 << 20):
            digest.update(block)
    if digest.hexdigest() != sha256:
        raise SystemExit(f"{path} is not the expected file. Delete it and run this again.")
    return path


def reach(address: str, port: int) -> str | None:
    """None if something is listening there, otherwise why the connection failed."""
    try:
        socket.create_connection((address, port), timeout=1).close()
        return None
    except OSError as error:
        return error.strerror or str(error)


def find_worker(addresses: set[str]) -> tuple[str | None, str]:
    """The address of a VM that is lending itself, or else why none could be reached."""
    problems = []
    for address in sorted(addresses):
        problem = reach(address, WORKER_PORT)
        if problem is None:
            return address, ""
        problems.append(f"{address}: {problem}")
    return None, "; ".join(problems) or "no VM has asked for the files yet"


def wait_for_worker(addresses: set[str], seconds: float = 900) -> str:
    """Try these addresses, which may grow while waiting, until one has the engine listening."""
    deadline = time.monotonic() + seconds
    said = None
    while time.monotonic() < deadline:
        address, problem = find_worker(addresses)
        if address:
            return address
        if problem != said:
            said = problem
            # "Connection refused" is normal while the VM is still starting the engine.
            print(f"  waiting for the VM ({problem})", flush=True)
            if "No route to host" in problem:
                print("  " + BLOCKED_HINT, flush=True)
        time.sleep(2)
    hint = " " + BLOCKED_HINT if "No route to host" in (said or "") else ""
    raise SystemExit(f"Could not reach the VM's engine ({said}).{hint}")


def start_worker() -> str:
    """Hand the VM the engine and the worker script, then wait until it is listening."""
    # macOS can hide its list of neighbours from Python, so the VM's address is learned from
    # its downloads, and remembered for a VM that is still lending itself on the next run.
    remembered = FILES / "vm-address"
    seen = {remembered.read_text()} if remembered.exists() else set()
    if address := find_worker(seen)[0]:
        return address

    class Handler(http.server.SimpleHTTPRequestHandler):
        def do_GET(self):
            seen.add(self.client_address[0])
            super().do_GET()

    share = FILES / "share"
    shutil.copy(HERE / "worker.sh", share)
    handler = functools.partial(Handler, directory=str(share))
    try:
        server = http.server.ThreadingHTTPServer((HOST, SERVE_PORT), handler)
    except OSError as error:
        raise SystemExit(f"Cannot listen on {HOST}:{SERVE_PORT} ({error}). Is the VM running on Shared Network?")
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print("\nIn the VM, open Terminal, type this line and leave that window open:\n\n"
          f"    curl -sS {HOST}:{SERVE_PORT}/worker.sh | sh\n", flush=True)
    try:
        address = wait_for_worker(seen)
    finally:
        server.shutdown()
        server.server_close()
    remembered.write_text(address)
    return address


def held(log: str) -> dict[str, float]:
    """Which device holds how many MiB of the model, from llama-server's log."""
    parts: dict[str, float] = {}
    for device, size in re.findall(r"(\S+) model buffer size\s*=\s*([\d.]+) MiB", log):
        parts[device] = parts.get(device, 0) + float(size)
    return parts


def server_command(engine: Path, model: Path, extra: list[str]) -> list[str]:
    # -c keeps the context small enough for both machines; -lv 4 logs who holds the model.
    return [str(engine / "llama-server"), "-m", str(model), "--host", "127.0.0.1", "--port", "8080",
            "-c", "8192", "-lv", "4", *extra]


def vm_holds_a_share(log: str) -> bool:
    """Print who holds the model, and say so if the VM got next to none of it."""
    parts = held(log)
    print("\nWho held the model during the split:")
    for device, size in parts.items():
        print(f"  {device}: {size:.0f} MiB")
    on_vm = sum(size for device, size in parts.items() if device.startswith("RPC"))
    # A VM that cannot take the weights still logs a buffer a fraction of a MiB in size.
    if on_vm <= 0.05 * sum(parts.values()):
        print("  FAILED the VM held almost none of the model, so nothing was split")
        return False
    return True


def measure(label: str, engine: Path, model: Path, extra: list[str]) -> tuple[int, str]:
    command = server_command(engine, model, extra)
    code = bench.main(["--label", label, "--runs", "3", "--out", str(RESULTS), "--", *command])
    log = max(RESULTS.glob(f"*-{label}.log"))
    return code, log.read_text(errors="replace")


def unpack(archive: Path) -> Path:
    engine = FILES / "engine"
    engine.mkdir(parents=True, exist_ok=True)
    subprocess.run(["tar", "xzf", str(archive), "-C", str(engine), "--strip-components", "1"], check=True)
    return engine


def main() -> int:
    archive = fetch(*ENGINE, FILES / "share")
    model = fetch(*MODEL, FILES)
    engine = unpack(archive)
    worker = start_worker()
    print(f"The VM at {worker} is ready.\n\nThis Mac alone:", flush=True)
    alone, _ = measure("VM-test-one-mac", engine, model, [])
    print("\nSplit with the VM:", flush=True)
    split, log = measure("VM-test-split", engine, model, ["--rpc", f"{worker}:{WORKER_PORT}"])

    if not vm_holds_a_share(log):
        return 1
    return alone or split


if __name__ == "__main__":
    sys.exit(main())
