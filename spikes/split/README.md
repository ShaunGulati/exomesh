# Split test with llama.cpp

Splits one model between an Apple Silicon Mac and a UTM virtual machine on it. It answers
whether the split runs. It says nothing about speed, because both share one chip and memory.

## Run

1. Set up [the speed tool](../bench/README.md) once.
2. Start the VM in UTM, with its network set to Shared Network.
3. On the Mac:

   ```bash
   spikes/bench/.venv/bin/python spikes/split/split.py
   ```

4. In the VM's Terminal, type the line the script prints. Leave that window open.

The first run downloads llama.cpp (18 MB) and the model (2.7 GB) and checks both against
pinned checksums. The VM downloads nothing from the internet.

The script times the model on the Mac alone, then split with the VM, and prints how much of
the model each side held. It fails if the VM held none. Results go to `spikes/bench/results`.

Press Ctrl-C in the VM when you are done.

While the script waits, it prints why it cannot reach the VM. `Connection refused` is normal
until the VM line is running. For `No route to host`, check System Settings > Privacy &
Security > Local Network for your terminal app.

If the VM's engine fails to start, run it on the VM's processor only:

```bash
curl -sS 192.168.64.1:8642/worker.sh | sh -s -- -d CPU
```

## Security

llama.cpp's link between machines has no password and no encryption. Both scripts listen only
on UTM's Shared Network, the private network between the Mac and its virtual machines. Do not
change that.

## Tests

```bash
python3 -m unittest discover -s spikes/split
```
