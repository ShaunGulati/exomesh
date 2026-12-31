import contextlib
import functools
import io
import os
import socket
import subprocess
import tempfile
import threading
import time
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

import split

# Copied from a real llama-server -lv 4 log.
LOG = """\
0.00.544.061 I load_tensors: offloaded 33/33 layers to GPU
0.00.544.062 I load_tensors:   CPU_Mapped model buffer size =   497.31 MiB
0.00.544.063 I load_tensors: RPC0[127.0.0.1:50052] model buffer size =  2603.50 MiB
0.02.317.259 I llama_kv_cache: RPC0[127.0.0.1:50052] KV buffer size =   256.00 MiB
"""


class SplitTests(unittest.TestCase):
    def test_reads_how_much_of_the_model_each_side_holds(self):
        self.assertEqual(split.held(LOG), {"CPU_Mapped": 497.31, "RPC0[127.0.0.1:50052]": 2603.5})

    def test_finds_only_virtual_machines_on_the_shared_network(self):
        arp = ("? (192.168.64.1) at aa on bridge100\n? (192.168.64.5) at bb on bridge100\n"
               "? (192.168.64.255) at ff on bridge100\n? (10.0.0.9) at cc on en0\n")
        with mock.patch.object(split.subprocess, "run", return_value=mock.Mock(stdout=arp)):
            self.assertEqual(split.vm_addresses(), ["192.168.64.5"])

    def test_finds_the_vm_when_macos_hides_its_neighbours(self):
        def download(url):
            for _ in range(100):
                try:
                    return urllib.request.urlopen(url, timeout=1).close()
                except OSError:
                    time.sleep(0.05)

        with tempfile.TemporaryDirectory() as folder, \
                socket.create_server(("127.0.0.1", 0)) as vm_engine, \
                socket.create_server(("127.0.0.1", 0)) as spare:
            Path(folder, "share").mkdir()
            port = spare.getsockname()[1]
            spare.close()
            # What Python gets from "arp -an" without macOS's Local Network permission.
            hidden = mock.patch.object(split.subprocess, "run", return_value=mock.Mock(stdout=""))
            with hidden, mock.patch.multiple(
                    split, HOST="127.0.0.1", SERVE_PORT=port, FILES=Path(folder),
                    WORKER_PORT=vm_engine.getsockname()[1],
                    wait_for_worker=functools.partial(split.wait_for_worker, seconds=3)), \
                    contextlib.redirect_stdout(io.StringIO()) as printed, \
                    contextlib.redirect_stderr(io.StringIO()):
                vm = threading.Thread(target=download, args=[f"http://127.0.0.1:{port}/worker.sh"])
                vm.start()
                self.assertEqual(split.start_worker(), "127.0.0.1")
                vm.join()
                # Run again while the VM is still lending itself: no need to retype the line.
                self.assertEqual(split.start_worker(), "127.0.0.1")
        self.assertEqual(printed.getvalue().count("type this line"), 1)

    def test_says_why_it_cannot_reach_the_vm(self):
        refused = OSError(65, "No route to host")
        with mock.patch.object(split, "vm_addresses", return_value=["192.168.64.5"]), \
                mock.patch.object(split.socket, "create_connection", side_effect=refused), \
                mock.patch.object(split.time, "sleep"), \
                contextlib.redirect_stdout(io.StringIO()) as printed, \
                self.assertRaises(SystemExit) as stopped:
            split.wait_for_worker(seconds=0.05)
        self.assertIn("192.168.64.5: No route to host", str(stopped.exception))
        self.assertIn("Local Network", str(stopped.exception))
        self.assertEqual(printed.getvalue().count("No route to host"), 1)

    def test_a_wrong_download_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "file").write_text("not what was pinned")
            with self.assertRaises(SystemExit):
                split.fetch("file", "unused", "0" * 64, Path(folder))

    def test_worker_refuses_to_listen_outside_the_shared_network(self):
        with tempfile.TemporaryDirectory() as folder:
            fake = Path(folder, "ifconfig")
            fake.write_text("#!/bin/sh\necho '\tinet 10.0.0.73 netmask 0xffffff00'\n")
            fake.chmod(0o755)
            result = subprocess.run(["sh", str(split.HERE / "worker.sh")], capture_output=True, text=True,
                                    env={**os.environ, "PATH": f"{folder}:{os.environ['PATH']}"}, timeout=20)
        self.assertEqual(result.returncode, 1)
        self.assertIn("Not starting", result.stderr)


if __name__ == "__main__":
    unittest.main()
