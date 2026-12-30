"""Synchronous example MCP client, JSONL recorder and fail-fast replay."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time


class Client:
    def __init__(self, instance, journal=None, timeout=120):
        self.journal = Path(journal) if journal else None
        self.argv = [sys.executable, "-B", str(Path(__file__).with_name("server.py")),
                     "--instance", instance, "--timeout", str(timeout)]
        self.sequence = 0

    def __enter__(self):
        self.proc = subprocess.Popen(self.argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        try:
            self.request("initialize", dict(protocolVersion="2025-06-18", capabilities={},
                                            clientInfo=dict(name="isolith-replay", version="1")))
            self.request("notifications/initialized", {}, notify=True)
            return self
        except BaseException:
            self.__exit__()
            raise

    def __exit__(self, *exc):
        self.proc.stdin.close()
        try:
            self.proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        self.proc.stdout.close()

    def request(self, method, params, notify=False):
        frame = dict(jsonrpc="2.0", method=method, params=params)
        if not notify:
            self.sequence += 1
            frame["id"] = self.sequence
        data = json.dumps(frame, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode() + b"\n"
        self.proc.stdin.write(data)
        self.proc.stdin.flush()
        if notify:
            return
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("MCP server disconnected")
        reply = json.loads(line)
        if "error" in reply:
            raise RuntimeError(reply["error"])
        if reply["id"] != self.sequence:
            raise RuntimeError("Unexpected response id")
        return reply["result"]

    def call(self, tool, **args):
        start = time.perf_counter()
        reply = self.request("tools/call", dict(name=tool, arguments=args))
        self.latency_ms = round(1000 * (time.perf_counter() - start), 3)
        result = reply["structuredContent"]
        if reply["isError"]:
            raise RuntimeError(result)
        if self.journal:
            entry = dict(tool=tool, args=args, latency_ms=self.latency_ms)
            with self.journal.open("a", encoding="utf-8") as file:
                file.write(json.dumps(entry, ensure_ascii=False, separators=(",", ":")) + "\n")
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instance", required=True)
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--journal", type=Path)
    parser.add_argument("replay", type=Path)
    options = parser.parse_args()
    if options.journal and options.replay.resolve() == options.journal.resolve():
        parser.error("Choose a separate output journal")
    with Client(options.instance, options.journal, options.timeout) as client:
        for line in options.replay.read_text(encoding="utf-8-sig").splitlines():
            item = json.loads(line)
            print(json.dumps(client.call(item["tool"], **item["args"])))
