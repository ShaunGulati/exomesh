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
the model each side held. It fails if the VM held 5% or less. Results go to
`spikes/bench/results`. [What we found so far](../../docs/split-test-results.md).

Press Ctrl-C in the VM when you are done.

The script learns the VM's address when the VM downloads from it. While it waits, it prints
why it cannot reach the VM. For `No route to host`, check System Settings > Privacy &
Security > Local Network for your terminal app.

The VM runs the engine on its processor. UTM's virtual GPU cannot do matrix maths, so
llama.cpp would leave that share of the model on the Mac. Splitting across GPUs can only be
tested on real Macs.

## Losing the VM mid-reply

```bash
spikes/bench/.venv/bin/python spikes/split/drill.py
```

Stop the VM with UTM's stop button when the script says to, and leave the Mac alone. It says
whether the reply froze, failed or took the program down, waiting up to three minutes. Boot the
VM and type the line into it again before the next test.

## Security

llama.cpp's link between machines has no password and no encryption. Both scripts listen only
on UTM's Shared Network, the private network between the Mac and its virtual machines. Do not
change that.

## Tests

```bash
python3 -m unittest discover -s spikes/split
```
