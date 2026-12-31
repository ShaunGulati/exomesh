# Speed and split test results (2026-12-30)

**Verdict on llama.cpp.** It splits a model across two machines and runs with the internet off.
It is not usable as it is. Its link is not private, and losing a machine took the whole server
down.

**Test machine:** an Apple Silicon Mac. The second machine was a UTM virtual machine on it.

**Versions:** llama.cpp release `b13842`, `Qwen3.5-4B-Q4_K_M.gguf`, `mlx 0.33.0`,
`mlx-lm 0.32.2`.

All prompts and documents were made up.

## One Mac alone (MLX)

Two passes of 5 runs per prompt, the first with Wi-Fi on and the second with it off. Each cell
gives the medians of both passes.

| Model | Short prompt | Long prompt, 2,200 to 2,500 tokens | First token, long prompt | Peak memory |
|---|---|---|---|---|
| `Qwen3.5-9B-MLX-4bit` | 26.3 and 26.7 tok/s | 25.9 and 26.3 tok/s | 7.2 to 7.3 s | 8.7 GB |
| `gpt-oss-20b-MXFP4-Q4` | 52.5 and 52.9 tok/s | 49.9 and 50.1 tok/s | 3.2 to 3.3 s | 13.0 to 13.1 GB |

## Split with llama.cpp

Four pairs of 3 runs per prompt. The Mac's GPU and processor held 2,240 MiB of the model and
the VM's processor held 861 MiB.

| | Mac alone | Split with the VM |
|---|---|---|
| Short prompt | 37 to 41 tok/s | 32 tok/s |
| Long prompt | 40 tok/s | 28 tok/s |
| First token, short prompt | 0.16 to 0.17 s | 0.72 to 0.78 s |
| First token, long prompt | 4.3 s | 25.6 to 25.9 s |

These speeds show that the split runs. They do not predict two real Macs, because the VM shares
the Mac's chip and memory and computed on its processor. The slow first token is probably the
VM's processor. We did not profile it. The lowest "Mac alone" figure comes from a pass that
swapped 1.8 GB to disk.

UTM's virtual GPU has no `simdgroup reduction`, so llama.cpp cannot run matrix maths on it. The
first attempt left 0.21 MiB on the VM and was not a real split. The script now runs the VM's
engine on its processor and fails when the VM holds almost none of the model.

## Internet off

With Wi-Fi off, the split ran at the same speeds. The VM's engine was already running, so a
start from cold with no internet is untested.

## The network link

The link has no encryption and no password, so do not treat anything sent over it as private.
llama.cpp's own
[documentation](https://github.com/ggml-org/llama.cpp/blob/b13842/tools/rpc/README.md) says
never to run its server on an open network or in a sensitive environment.

## Losing a machine mid-reply

| What happened to the second machine | What the Mac did |
|---|---|
| VM stopped with UTM's stop button | `llama-server` aborted 18 s after the last word |
| Local stand-in process killed | `llama-server` aborted |
| Local stand-in process paused | The reply froze with no error for 40 s, and a new request got no answer |

The abort message was `Remote RPC server crashed or returned malformed response`. We found no
receive timeout or keepalive on the link in `b13842`, so a laptop that leaves the network may
freeze the reply instead. That is untested on real hardware.

An app built on this would need to encrypt the link, set its own time limit and restart the
server without the missing machine.

## Not yet tested

- Two real Apple Silicon Macs, over a cable and over Wi-Fi.
- exo and Mesh LLM.
- llama.cpp inside an encrypted link.
- Which connections the Mac itself makes.

## Repeat the tests

See [the speed tool](../spikes/bench/README.md) and [the split test](../spikes/split/README.md).
