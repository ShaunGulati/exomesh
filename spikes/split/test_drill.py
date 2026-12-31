import contextlib
import io
import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

import drill


def event(text=None, finish=None):
    choice = {"delta": {"content": text} if text else {}, "finish_reason": finish}
    return f"data: {json.dumps({'choices': [choice]})}\n\n".encode()


@contextlib.contextmanager
def replying(then):
    """A chat server that sends five words and then does what `then` says."""
    release = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.end_headers()
            for _ in range(5):
                self.wfile.write(event("word "))
            if then == "finishes":
                self.wfile.write(event(finish="stop") + b"data: [DONE]\n\n")
            elif then == "goes quiet":
                # llama-server keeps pinging a quiet stream, so silence cannot be a read timeout.
                with contextlib.suppress(OSError):
                    while not release.wait(0.05):
                        self.wfile.write(b": ping\n\n")

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        release.set()
        server.shutdown()
        server.server_close()


def follow(then, exit_code=None):
    process = mock.Mock(poll=mock.Mock(return_value=exit_code))
    with replying(then) as url, contextlib.redirect_stdout(io.StringIO()) as printed:
        result = drill.follow(url, process, silence_limit=0.5, quiet_after=0.1, cue_after=3, settle=0)
    return result, printed.getvalue()


class DrillTests(unittest.TestCase):
    def test_says_when_to_stop_the_vm_and_reports_a_frozen_reply(self):
        result, printed = follow("goes quiet")
        self.assertEqual((result["outcome"], result["words"]), ("frozen", 5))
        self.assertGreaterEqual(result["silent_s"], 0.5)
        self.assertIn("STOP THE VM NOW", printed)

    def test_reports_a_reply_that_was_cut_off(self):
        result, _ = follow("cuts off")
        self.assertEqual(result["outcome"], "failed")
        self.assertIn("before it finished", result["error"])

    def test_reports_a_program_that_quit(self):
        result, _ = follow("cuts off", exit_code=134)
        self.assertEqual(result["outcome"], "quit")

    def test_reports_a_reply_that_finished_before_the_vm_was_stopped(self):
        result, _ = follow("finishes")
        self.assertEqual(result["outcome"], "finished")


if __name__ == "__main__":
    unittest.main()
