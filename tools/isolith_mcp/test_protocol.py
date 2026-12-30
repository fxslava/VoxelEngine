"""Run with py -3.12 -B tools/isolith_mcp/test_protocol.py. No adapter or editor needed."""
import json
import os
from pathlib import Path
import struct
import tempfile
import threading
import time
import unittest
import uuid

from client import Client
from server import Server, TOOLS, instance_name


class Protocol(unittest.TestCase):
    def setUp(self):
        self.instance = "test_" + uuid.uuid4().hex

    def test_stdio(self):
        with Client(self.instance) as client:
            tools = client.request("tools/list", {})["tools"]
            self.assertEqual([item["name"] for item in tools], list(TOOLS))
            self.assertEqual(len(tools), 14)
            with self.assertRaisesRegex(RuntimeError, "Invalid tool"):
                client.call("shell")
            with self.assertRaisesRegex(RuntimeError, "offline"):
                client.call("inspect")
            self.assertEqual(client.request("ping", {}), {})

    def test_instance_required(self):
        for name in ("", ".", "../S03", "remote:8080", "x" * 49):
            with self.assertRaises(ValueError):
                instance_name(name)

    def test_cancel(self):
        started = threading.Event()
        stopped = threading.Event()

        def mock(instance, request, cancelled, deadline):
            started.set()
            if cancelled.wait(2):
                stopped.set()
            return dict(ok=True)

        server = Server(self.instance, 1, mock)
        server.receive(dict(jsonrpc="2.0", method="notifications/initialized"))
        self.assertFalse(server.ready)
        server.ready = True
        server.version = "2025-06-18"
        server.receive(dict(jsonrpc="2.0", id=7, method="tools/call", params={"name": "get"}))
        self.assertTrue(started.wait(1))
        server.receive(dict(jsonrpc="2.0", method="notifications/cancelled", params={"requestId": 7}))
        server.pool.shutdown()
        self.assertTrue(stopped.is_set())
        self.assertFalse(server.pending)

    @unittest.skipUnless(os.name == "nt", "Windows named pipes")
    def test_local_pipe(self):
        import _winapi as win
        path = r"\\.\pipe\isolith-mcp-" + self.instance
        pipe = win.CreateNamedPipe(path, win.PIPE_ACCESS_DUPLEX, 8, 1, 65536, 65536, 0, 0)
        observed = []

        def listen():
            try:
                win.ConnectNamedPipe(pipe, overlapped=False)
                length, = struct.unpack("<I", win.ReadFile(pipe, 4)[0])
                data = bytearray()
                while len(data) < length:
                    data.extend(win.ReadFile(pipe, length - len(data))[0])
                observed.append(json.loads(data))
                reply = json.dumps({"ok": True, "value": "a" * 100000}).encode()
                win.WriteFile(pipe, struct.pack("<I", len(reply)) + reply)
                win.ReadFile(pipe, 1)
            except BrokenPipeError:
                pass
            finally:
                win.CloseHandle(pipe)

        thread = threading.Thread(target=listen, daemon=True)
        thread.start()
        with tempfile.TemporaryDirectory() as folder:
            journal = Path(folder) / "journal.jsonl"
            with Client(self.instance, journal, timeout=3) as client:
                args = dict(op="sample", text="камень" * 10000)
                self.assertEqual(len(client.call("query", **args)["value"]), 100000)
            self.assertEqual(json.loads(journal.read_text(encoding="utf-8"))["args"], args)
        thread.join(1)
        self.assertFalse(thread.is_alive())
        self.assertEqual(observed[0]["tool"], "query")
        self.assertEqual(observed[0]["args"], args)
        self.assertTrue(0 < observed[0]["timeout_ms"] <= 3000)


if __name__ == "__main__":
    unittest.main()
