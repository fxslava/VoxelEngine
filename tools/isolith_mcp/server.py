"""ISOLITH local MCP server. CPython 3.12, stdio and a single explicit editor pipe."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
import re
import struct
import sys
import threading
import time
import uuid

TOOLS = {
    "inspect": "Discover this editor's capabilities and command schemas. Start with empty arguments.",
    "scene": "Manage the current scene and inspect its state.",
    "view": "Read or change the camera and rendering settings. Capture the viewport.",
    "query": "Sample the world and inspect geometry in batches.",
    "select": "Select by stable identifier or recall a selection.",
    "get": "Read targeted properties from the editor.",
    "set": "Validate and update editor properties.",
    "create": "Add editable geometry or another supported entity.",
    "delete": "Remove explicitly identified entities.",
    "transform": "Move, rotate or scale entities.",
    "asset": "Discover, import and place supported assets.",
    "stroke": "Apply a world-space brush path.",
    "history": "Manage transactions and undo history. Use op=batch with commands [{tool,args}].",
    "status": "Report editor readiness, pending work and performance.",
}
VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")
LIMIT = 1 << 20


def encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()


def instance_name(name):
    if not name or not re.fullmatch(r"[a-zA-Z0-9_-]{1,48}", name):
        raise ValueError("Choose --instance or ISOLITH_MCP_INSTANCE matching [a-zA-Z0-9_-]{1,48}")
    return name


def exchange(instance, request, cancelled, deadline):
    """One bounded frame in each direction. Never retry a submission after writing it."""
    import _winapi as win

    def check():
        if cancelled.is_set():
            raise InterruptedError("Cancelled")
        if time.monotonic() >= deadline:
            raise TimeoutError("Deadline expired. Check editor state before retrying.")

    def complete(operation):
        try:
            while win.WaitForSingleObject(operation.event, 20) != win.WAIT_OBJECT_0:
                check()
            count, error = operation.GetOverlappedResult(True)
            if error or not count:
                raise OSError("Pipe disconnected")
            return count
        except BaseException:
            operation.cancel()
            operation.GetOverlappedResult(True)
            raise

    def read_exact(length):
        data = bytearray()
        while len(data) < length:
            check()
            operation, _ = win.ReadFile(handle, length - len(data), overlapped=True)
            complete(operation)
            data.extend(operation.getbuffer())
        return data

    path = r"\\.\pipe\isolith-mcp-" + instance_name(instance)
    while True:
        check()
        try:
            # SECURITY_SQOS_PRESENT | SECURITY_IDENTIFICATION prevents impersonation.
            handle = win.CreateFile(path, win.GENERIC_READ | win.GENERIC_WRITE, 0, 0,
                                    win.OPEN_EXISTING, win.FILE_FLAG_OVERLAPPED | 0x110000, 0)
            break
        except FileNotFoundError as ex:
            raise ConnectionError(f"Editor instance {instance} is offline") from ex
        except OSError as ex:
            if ex.winerror != win.ERROR_PIPE_BUSY:
                raise
            cancelled.wait(0.01)
    try:
        check()
        data = encode(dict(request, timeout_ms=max(1, int(1000 * (deadline - time.monotonic())))))
        if len(data) > LIMIT:
            raise ValueError("Request exceeds 1 MiB. Split the batch.")
        packet = struct.pack("<I", len(data)) + data
        operation, _ = win.WriteFile(handle, packet, overlapped=True)
        if complete(operation) != len(packet):
            raise OSError("Incomplete write")
        length, = struct.unpack("<I", read_exact(4))
        if not 0 < length <= LIMIT:
            raise ValueError("Invalid editor reply length")
        result = json.loads(read_exact(length))
        if not isinstance(result, dict) or type(result.get("ok")) is not bool:
            raise ValueError("Invalid editor reply")
        return result
    finally:
        win.CloseHandle(handle)


def descriptions():
    return [{"name": name, "description": description,
             "inputSchema": {"type": "object", "properties": {
                 "op": {"type": "string", "description": "Operation name from inspect."}},
                 "additionalProperties": True}}
            for name, description in TOOLS.items()]


class Server:
    def __init__(self, instance, timeout, transport=exchange):
        self.instance = instance_name(instance)
        self.client = uuid.uuid4().hex
        self.timeout = timeout
        self.transport = transport
        self.pending = {}
        self.lock = threading.RLock()
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.version = None
        self.ready = False

    def send(self, ident, result=None, error=None):
        payload = {"jsonrpc": "2.0", "id": ident}
        if error:
            payload["error"] = dict(code=error[0], message=error[1])
        else:
            payload["result"] = result
        with self.lock:
            sys.stdout.buffer.write(encode(payload) + b"\n")
            sys.stdout.buffer.flush()

    def call(self, ident, request, cancelled, deadline):
        try:
            if cancelled.is_set():
                return
            try:
                reply = self.transport(self.instance, request, cancelled, deadline)
            except Exception as ex:
                code = "timeout" if isinstance(ex, TimeoutError) else "transport"
                reply = dict(ok=False, code=code, error=str(ex))
            result = {"content": [{"type": "text", "text": encode(reply).decode()}],
                      "isError": not reply["ok"]}
            if self.version >= "2025-06-18":
                result["structuredContent"] = reply
            if not cancelled.is_set():
                self.send(ident, result)
        finally:
            with self.lock:
                self.pending.pop(ident, None)

    def receive(self, message):
        if not isinstance(message, dict) or message.get("jsonrpc") != "2.0" or not isinstance(message.get("method"), str):
            return self.send(None, error=(-32600, "Invalid JSON-RPC request"))
        method = message["method"]
        ident = message.get("id")
        params = message.get("params", {})
        if "id" not in message:
            if method == "notifications/initialized" and self.version:
                self.ready = True
            if method == "notifications/cancelled" and isinstance(params, dict):
                target = params.get("requestId")
                with self.lock:
                    if type(target) in (str, int) and target in self.pending:
                        self.pending[target].set()
            return
        if type(ident) not in (int, str):
            return self.send(None, error=(-32600, "Invalid request id"))
        if not isinstance(params, dict):
            return self.send(ident, error=(-32602, "Expected object parameters"))
        if method == "initialize":
            if self.version:
                return self.send(ident, error=(-32600, "Already initialized"))
            version = params.get("protocolVersion")
            self.version = version if version in VERSIONS else VERSIONS[0]
            return self.send(ident, {
                "protocolVersion": self.version, "capabilities": {"tools": {}},
                "serverInfo": {"name": "isolith", "version": "1.0.0"},
                "instructions": "Call inspect first for the active editor's command schemas."})
        if method == "ping":
            return self.send(ident, {})
        if not self.ready:
            return self.send(ident, error=(-32002, "Initialize before using tools"))
        if method == "tools/list":
            return self.send(ident, {"tools": descriptions()})
        if method != "tools/call":
            return self.send(ident, error=(-32601, "Method not found"))
        name, args = params.get("name"), params.get("arguments", {})
        if (not isinstance(name, str) or name not in TOOLS or not isinstance(args, dict)
                or not isinstance(args.get("op", ""), str)):
            return self.send(ident, error=(-32602, "Invalid tool or arguments"))
        with self.lock:
            if ident in self.pending or len(self.pending) >= 64:
                return self.send(ident, error=(-32001, "Duplicate id or queue full"))
            cancelled = self.pending[ident] = threading.Event()
            self.pool.submit(self.call, ident, dict(tool=name, args=args, client=self.client), cancelled,
                             time.monotonic() + self.timeout)

    def run(self):
        try:
            stream = sys.stdin.buffer
            while line := stream.readline(LIMIT + 1):
                if len(line) > LIMIT:
                    while line and not line.endswith(b"\n"):
                        line = stream.readline(LIMIT + 1)
                    self.send(None, error=(-32600, "Message exceeds 1 MiB"))
                    continue
                try:
                    self.receive(json.loads(line))
                except (ValueError, RecursionError):
                    self.send(None, error=(-32700, "Parse error"))
        finally:
            with self.lock:
                for cancelled in self.pending.values():
                    cancelled.set()
            self.pool.shutdown(cancel_futures=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instance", default=os.environ.get("ISOLITH_MCP_INSTANCE"))
    parser.add_argument("--timeout", type=float, default=120, help="Seconds per request, including queue time")
    options = parser.parse_args()
    if not 0 < options.timeout <= 600:
        parser.error("--timeout must be in (0,600]")
    try:
        instance_name(options.instance)
    except ValueError as ex:
        parser.error(str(ex))
    Server(options.instance, options.timeout).run()
