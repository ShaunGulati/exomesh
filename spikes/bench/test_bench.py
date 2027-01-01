"""Run with: python3 -m unittest discover -s spikes/bench"""

import contextlib
import io
import json
import socket
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import bench


class FakeServer(BaseHTTPRequestHandler):
    """Streams 11 tokens in 2 chunks, so counting chunks would give the wrong speed."""

    mode = "ok"
    seen: list = []

    def log_message(self, *args):
        pass

    def do_GET(self):
        self.send_response(200)
        self.end_headers()

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeServer.seen.append(body["messages"][0]["content"])
        if self.mode == "http-error":
            self.send_error(500)
            return
        self.send_response(200)
        self.end_headers()
        if self.mode == "empty":
            self.send({"choices": [{"delta": {}, "finish_reason": "stop"}]})
        else:
            time.sleep(0.05)
            self.send({"choices": [{"delta": {"reasoning": "thinking"}}]})
            time.sleep(0.2)
            if self.mode == "cut-off":
                return
            self.send({"choices": [{"delta": {"content": "done"}, "finish_reason": "length"}]})
        if self.mode != "no-usage":
            self.send({"choices": [], "usage": {"prompt_tokens": 7, "completion_tokens": 11}})
        self.wfile.write(b"data: [DONE]\n\n")

    def send(self, chunk):
        self.wfile.write(f": keepalive\n\ndata: {json.dumps(chunk)}\n\n".encode())
        self.wfile.flush()


class LocalServer(ThreadingHTTPServer):
    # HTTPServer looks up its own host name as it binds, which takes 35s on GitHub's macOS runners.
    def server_bind(self):
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class ClientTests(unittest.TestCase):
    def setUp(self):
        FakeServer.mode, FakeServer.seen = "ok", []
        self.server = LocalServer(("127.0.0.1", 0), FakeServer)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_port}"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()

    def chat(self):
        return bench.chat_once(self.url, "hello", 11, None, 5)

    def test_times_first_token_and_speed_from_the_reported_token_count(self):
        run = self.chat()
        self.assertGreaterEqual(run["ttft_s"], 0.05)
        self.assertLess(run["ttft_s"], 0.2)
        # 10 tokens after the first, over about 0.2 s.
        self.assertGreater(run["tok_s"], 30)
        self.assertLessEqual(run["tok_s"], 50)

    def test_every_request_starts_differently(self):
        self.chat()
        self.chat()
        first_lines = {content.splitlines()[0] for content in FakeServer.seen}
        self.assertEqual(len(first_lines), 2)

    def test_bad_replies_are_failures_not_numbers(self):
        for mode in ("http-error", "empty", "cut-off", "no-usage"):
            with self.subTest(mode=mode):
                FakeServer.mode = mode
                with self.assertRaises(bench.RunError):
                    self.chat()

    def measure_with_swap_counter(self, counter):
        with tempfile.TemporaryDirectory() as out, contextlib.redirect_stdout(io.StringIO()) as printed, \
                mock.patch.object(bench, "swapouts", counter):
            bench.main(["--url", self.url, "--runs", "1", "--max-tokens", "11", "--out", out])
        return printed.getvalue()

    def test_swapping_before_the_timed_runs_does_not_cast_doubt_on_them(self):
        printed = self.measure_with_swap_counter(lambda: 1000 if FakeServer.seen else 0)
        self.assertNotIn("WARNING", printed)

    def test_swapping_during_the_timed_runs_is_flagged(self):
        printed = self.measure_with_swap_counter(lambda: 1000 * len(FakeServer.seen))
        self.assertIn("WARNING", printed)

    def test_refuses_to_start_over_a_server_that_is_already_running(self):
        with self.assertRaises(SystemExit):
            bench.start_server([sys.executable, "-c", "pass"], self.url, Path("unused"), 1)


@unittest.skipUnless(sys.platform == "darwin", "peak memory is only read on macOS")
class PeakMemoryTests(unittest.TestCase):
    def test_remembers_memory_that_was_already_freed(self):
        # Guards the hand-written struct offset: a wrong field would not track this allocation.
        code = "x = b'x' * 400_000_000; del x; print('ready', flush=True); input()"
        with subprocess.Popen([sys.executable, "-c", code], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as child:
            child.stdout.readline()
            peak = bench.peak_memory_bytes(child.pid)
            child.communicate(b"\n")
        self.assertGreater(peak, 400_000_000)
        self.assertLess(peak, 500_000_000)


class EndToEndTests(unittest.TestCase):
    def run_bench(self, mode):
        port = free_port()
        code = (
            f"import sys; sys.path.insert(0, {str(Path(__file__).parent)!r}); import test_bench as t; "
            f"t.FakeServer.mode = {mode!r}; t.LocalServer(('127.0.0.1', {port}), t.FakeServer).serve_forever()"
        )
        with tempfile.TemporaryDirectory() as out, contextlib.redirect_stdout(io.StringIO()):
            status = bench.main(["--url", f"http://127.0.0.1:{port}", "--runs", "2", "--out", out,
                                 "--startup-timeout", "20", "--", sys.executable, "-c", code])
            report = json.loads(next(Path(out).glob("*.json")).read_text())
        self.assertFalse(bench.answers(f"http://127.0.0.1:{port}"), "server was left running")
        return status, report

    def test_starts_measures_and_stops_a_server(self):
        status, report = self.run_bench("ok")
        self.assertEqual(status, 0)
        self.assertEqual([len(p["runs"]) for p in report["prompts"].values()], [2, 2])
        if sys.platform == "darwin":
            self.assertGreater(report["peak_memory_gb"], 0)

    def test_a_failing_server_gives_a_non_zero_exit(self):
        status, report = self.run_bench("http-error")
        self.assertEqual(status, 1)
        self.assertTrue(report["failures"])


if __name__ == "__main__":
    unittest.main()
