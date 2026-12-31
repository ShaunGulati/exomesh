# Speed benchmark

Measures first-token delay, tokens per second and peak memory against any server with an
OpenAI-style chat API, so one Mac and a split across several are measured the same way.

## Setup (Apple Silicon, once)

```sh
uv venv spikes/bench/.venv --python 3.13
uv pip install --python spikes/bench/.venv/bin/python -r spikes/bench/requirements.txt
spikes/bench/.venv/bin/hf download mlx-community/Qwen3.5-9B-MLX-4bit
spikes/bench/.venv/bin/hf download mlx-community/gpt-oss-20b-MXFP4-Q4
```

## Run

Quit other apps first and plug in power.

```sh
sh spikes/bench/baseline.sh
```

It starts each model, measures it, stops it, and saves a JSON file and the server log in
`spikes/bench/results/`. It works with the network off.

To measure a server that is already running, such as a split across two Macs:

```sh
python3 spikes/bench/bench.py --url http://127.0.0.1:8080 --label two-macs
```

Peak memory is only reported when `bench.py` starts the server itself.

## What the numbers are

- One request at a time, fixed made-up prompts (one short, one of about 1,500 words), temperature 0.
- One unreported warm-up, then 5 runs of each prompt. Median and range are printed.
- Each request starts with a random line so the server cannot reuse the previous processed prompt.
- A failed or cut-off reply is reported as a failure, never as a speed.

## Tests

```sh
python3 -m unittest discover -s spikes/bench
```
