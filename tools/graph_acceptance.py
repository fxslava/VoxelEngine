"""Qualify HLSL discovery in an already running native Material Graph editor.

Start EditorDx12 with ISOLITH_GRAPH_TEST=1 under the adapter lease. Use the
private editor content root for --runtime. This script never launches or builds
the editor. It leaves the unique node, graph and all test evidence in that root.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time
import uuid


MOUNTAIN = "assets/materials/Mountain.isograph"
RGBA_SIZE = 384 * 384 * 4


def check(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def atomic_write(path, text):
    temp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    temp.write_text(text, encoding="utf-8")
    temp.replace(path)


def describe(status):
    parts = status.split()
    check(len(parts) >= 3 and parts[0] == "ready", f"Unexpected preview status {status!r}")
    return parts[1], parts[2]


class Driver:
    def __init__(self, runtime, timeout):
        self.root = runtime.resolve(strict=True)
        self.timeout = timeout
        self.run_id = uuid.uuid4().hex[:12]
        self.evidence = self.root / "graph-tests" / self.run_id
        self.evidence.mkdir(parents=True)
        self.graph = f"assets/materials/Acceptance-{self.run_id}.isograph"
        self.asset = self.root / "assets" / "nodes" / f"Acceptance-{self.run_id}.hlsl"
        self.type = f"Acceptance.Live{self.run_id}"
        self.name = f"Live probe {self.run_id}"
        self.node = "probe" + self.run_id
        self.missing = "MissingExpression" + self.run_id
        self.result = dict(run=self.run_id, passed=False, graph=self.graph,
                           node=str(self.asset), frames={}, requests=0)
        self.start = time.monotonic()
        self.previous_tag_time = 0
        self.expected_view = ["0", "1"]
        self.log_path = self.evidence / "requests.jsonl"

    def log(self, **event):
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(dict(t=time.monotonic()-self.start, **event))+"\n")

    def command(self, op, **args):
        command = self.root / "graph-command.json"
        response = self.root / "graph-response.json"
        check(not command.exists(), f"Another request is pending in {command}")
        token = uuid.uuid4().hex
        self.result["requests"] += 1
        self.log(op=op, token=token, args=args)
        atomic_write(command, json.dumps(dict(op=op, token=token, **args)))
        until = time.monotonic()+self.timeout
        while time.monotonic() < until:
            try:
                state = json.loads(response.read_text(encoding="utf-8"))
                if state.get("token") == token:
                    self.log(token=token, ok=state["ok"], status=state.get("status"),
                             pending=state.get("pending"), error=state.get("error"))
                    check(state["op"] == op, "Mismatched editor response")
                    check(state["ok"], f"{op} failed: {state['message']}")
                    return state
            except (OSError, json.JSONDecodeError):
                pass
            time.sleep(.05)
        raise TimeoutError(f"Editor did not respond to {op}. Check ISOLITH_GRAPH_TEST and runtime.")

    def until(self, predicate, reason):
        end = time.monotonic()+self.timeout
        while True:
            state = self.command("status")
            if predicate(state):
                return state
            if time.monotonic() >= end:
                self.save_state("timeout", state)
                raise TimeoutError(f"{reason} / {state['status']} / {state['error']}")
            time.sleep(.15)

    def save_state(self, label, state):
        (self.evidence / (label+".json")).write_text(json.dumps(state, indent=2), encoding="utf-8")

    def snapshot(self):
        text_path = self.root / "graph-preview.txt"
        rgba_path = self.root / "graph-preview.rgba"
        try:
            tag_stamp = text_path.stat().st_mtime_ns
            if tag_stamp <= self.previous_tag_time:
                return None
            before = text_path.read_text(encoding="utf-8").strip()
            pixels = rgba_path.read_bytes()
            after = text_path.read_text(encoding="utf-8").strip()
            # The captured status ends in geometry and channel. A shader key
            # alone cannot distinguish an old sphere frame from plane albedo.
            if (before == after and text_path.stat().st_mtime_ns == tag_stamp and
                    len(pixels) == RGBA_SIZE and before.startswith("ready ") and
                    before.split()[-2:] == self.expected_view):
                return describe(before), pixels
        except (OSError, ValueError, RuntimeError):
            pass
        return None

    def frame(self, label, *, after=None, expected_key=None, changed_key=False, direction=0):
        # Require the UI and delayed GPU readback to agree on both code and data.
        # Recheck through a second editor frame to reject partial writes.
        previous = self.result["frames"].get(after)
        candidate = None

        def received(state):
            nonlocal candidate
            if state["pending"] or state["error"] or not state["image"] or not state["status"].startswith("ready "):
                return False
            key, rev = describe(state["status"])
            if expected_key is not None and key != expected_key:
                return False
            if previous and changed_key and key == previous["key"]:
                return False
            if previous and (key, rev) == (previous["key"], previous["rev"]):
                return False
            snap = self.snapshot()
            if not snap or snap[0] != (key, rev):
                return False
            if previous and digest(snap[1]) == previous["sha256"]:
                return False
            if candidate == snap:
                return True
            candidate = snap
            return False

        state = self.until(received, "Waiting for matched GPU readback " + label)
        self.save_state(label, state)
        (key, revision), pixels = candidate
        (self.evidence / (label+".rgba")).write_bytes(pixels)
        mean = sum(sum(pixels[i::4]) for i in range(3)) / (len(pixels)*.75)
        info = dict(key=key, rev=revision, sha256=digest(pixels), mean_rgb=mean,
                    seconds=time.monotonic()-self.start, status=state["status"])
        self.result["frames"][label] = info
        if previous and direction:
            check((mean-previous["mean_rgb"])*direction > 1,
                  f"{label} mean RGB {mean} changed in the wrong direction or by less than one level")
        print(label, state["status"], f"mean RGB {mean:.2f}", flush=True)
        return info

    def source(self, label, expression):
        text = f"""// @node id="{self.type}"
// @name "{self.name}"
// @category "Acceptance"
// @input factor default=0.25 min=0 max=1
// @output name="Gain"
float Probe{self.run_id}(float factor)
{{
    return {expression};
}}
"""
        if label == "boundary":
            text = '#include "Projection.hlsl"\n' + text
        (self.evidence / (label+".hlsl")).write_text(text, encoding="utf-8")
        atomic_write(self.asset, text)
        self.log(source=label, expression=expression)

    def qualify(self):
        check((self.root / MOUNTAIN).is_file(), "Missing deployed Mountain graph")
        exe = self.root / "EditorDx12.exe"
        before = digest(exe.read_bytes())
        self.result["editor_sha256"] = before
        state = self.command("status")
        check(state["path"] == MOUNTAIN and state["nodes"].get("out") == "Material.Output",
              "Start with Mountain.isograph open")
        check(not state["dirty"], "Refusing to replace an existing draft")
        check(self.type not in state["registry"] and not self.asset.exists(), "Probe already exists")
        check(not (self.root / self.graph).exists(), "Test asset already exists")
        tag = self.root / "graph-preview.txt"
        if tag.exists():
            self.previous_tag_time = tag.stat().st_mtime_ns
        self.command("view", geometry=0, channel=1)
        baseline = self.frame("baseline")

        # The source is first created after a live editor response and a GPU frame.
        self.asset.parent.mkdir(parents=True, exist_ok=True)
        self.source("new", "factor")
        state = self.until(lambda s: self.type in s["registry"], "Discovery of new annotated HLSL file")
        definition = state["registry"][self.type]
        self.save_state("discovery", state)
        check(definition["name"] == self.name and definition["inputs"] == {"factor": "float"} and
              definition["outputs"] == {"result": "float"} and definition["defaults"]["factor"][0] == .25,
              "Reflected metadata or ports differ from the HLSL declaration")
        check(not state["pending"] and not state["error"] and
              describe(state["status"]) == (baseline["key"], baseline["rev"]),
              "Unused file changed the active shader")
        self.command("add", type=self.type, id=self.node, x=720, y=1930)
        wire = {"from": self.node, "to": "out", "output": "result", "input": "gain"}
        connected = self.command("connect", **wire)
        check(wire in connected["edges"], "Connection was not installed")
        dark = self.frame("connected", after="baseline", changed_key=True, direction=-1)

        saved = self.command("save", path=self.graph)
        check(saved["path"] == self.graph and not saved["dirty"], "Draft was not persisted")
        graph_file = self.root / self.graph
        self.result["saved_sha256"] = digest(graph_file.read_bytes())
        self.command("open", path=MOUNTAIN)
        control = self.frame("control", after="connected", expected_key=baseline["key"], direction=1)
        check(control["sha256"] == baseline["sha256"], "Control render changed after opening the original")
        reopened = self.command("open", path=self.graph)
        check(reopened["graph"] == saved["graph"] and reopened["nodes"].get(self.node) == self.type and
              wire in reopened["edges"], "Graph identity, node or connection failed to round-trip")
        restored = self.frame("reopened", after="control", expected_key=dark["key"], direction=-1)
        check(restored["sha256"] == dark["sha256"], "Saved graph produced different pixels")

        self.source("hot", "factor + 0.45")
        hot = self.frame("hot", after="reopened", changed_key=True, direction=1)
        self.command("set", id=self.node, port="factor", value=.50)
        edited = self.frame("parameter", after="hot", expected_key=hot["key"], direction=1)
        check("reused PSO" in edited["status"], "Scalar edit rebuilt the program")
        self.command("set", id="Soil1", port="metres", value=3.3)
        tiled = self.frame("tiling", after="parameter", expected_key=hot["key"])
        check("reused PSO" in tiled["status"], "Tile edit rebuilt the program")
        self.command("undo")
        undo = self.frame("undo", after="tiling", expected_key=hot["key"])
        check(undo["sha256"]==edited["sha256"], "Tile undo differs")
        self.command("redo")
        edited = self.frame("redo", after="undo", expected_key=hot["key"])
        check(edited["sha256"]==tiled["sha256"], "Tile redo differs")
        self.source("invalid", self.missing + "(factor)")
        try:
            def failed(s):
                return self.missing in s["error"] and bool(s["image"]) and not s["pending"]
            failure = self.until(failed, "Expected the broken expression to be reported")
            self.save_state("failure", failure)
            for _ in range(3):
                time.sleep(.2)
                check(failed(self.command("status")), "Expected persistent diagnostic and a valid GPU preview")
                snap = self.snapshot()
                check(snap and digest(snap[1]) == edited["sha256"], "Last-good GPU pixels were lost")
            self.result["retained_last_good"] = True
        finally:
            # Leave the live library in a valid state even if a diagnostic check fails.
            self.source("fixed", "factor * 0.2")
        fixed = self.frame("fixed", after="redo", changed_key=True, direction=-1)
        self.command("open", path=self.graph)
        plain = self.frame("plain", after="fixed", expected_key=fixed["key"])
        instance = self.graph.replace(".isograph", ".isoinstance")
        self.command("save", path=instance)
        self.command("set", id="Soil1", port="pigment", value="assets/materials/Rock.isopbr#pigment")
        texture = self.frame("texture", after="plain", expected_key=plain["key"])
        check("reused PSO" in texture["status"], "Compatible texture edit rebuilt the program")
        self.command("save", path=instance)
        self.command("open", path=self.graph)
        original = self.frame("original", after="texture", expected_key=plain["key"])
        check(original["sha256"] == plain["sha256"], "Instance edit mutated base graph")
        self.command("open", path=instance)
        actual = self.frame("instance", after="original", expected_key=plain["key"])
        check(actual["sha256"] == texture["sha256"], "Instance override failed to round-trip")
        # A real GPU shader probes signed coordinates beyond 24 bits, two
        # representations of one site, and excluded projection inputs.
        self.command("open", path=self.graph)
        self.source("boundary", """
            all(sgPriority(0, float3(1,0,1), 4, .1) == 0)
            && all(sgPriority(float3(0,1,0), float3(1,0,1), 4, .1) == float3(0,1,0))
            && sgPriority(float3(1.e-6,1,0), float3(1,0,0), 4, .1).x < .001
            && abs(frac(sgLatticePhase(int3(67108865,0,0),float3(factor,0,0)))-.25)<.001
            && abs(frac(sgLatticePhase(int3(-67108865,0,0),float3(factor,0,0)))-.75)<.001
            && abs(frac(sgLatticePhase(int3(134217730,0,0),float3(factor*.5,0,0)))-.25)<.001
            ? 1 : 0""")
        try:
            valid = self.frame("boundary", after="instance", changed_key=True)
            check(valid["sha256"] == baseline["sha256"], "GPU blend or lattice identity failed")
        finally:
            self.source("recovered", "factor * 0.2")
        self.frame("recovered", after="boundary", expected_key=plain["key"])
        check(digest(exe.read_bytes()) == before, "Editor executable changed during qualification")
        check(digest(graph_file.read_bytes()) == self.result["saved_sha256"], "Draft edits mutated disk")
        self.result["view"] = dict(geometry="plane", channel="albedo", width=384, height=384,
                                   format="RGBA8_UNORM")
        self.result["passed"] = True

    def run(self):
        try:
            self.qualify()
        except Exception as exc:
            self.result["error"] = str(exc)
            raise
        finally:
            self.result["elapsed_seconds"] = time.monotonic()-self.start
            path = self.evidence / "result.json"
            path.write_text(json.dumps(self.result, indent=2), encoding="utf-8")
            print(path, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, default=Path.cwd())
    parser.add_argument("--timeout", type=float, default=120, help="seconds per editor/GPU transition")
    args = parser.parse_args()
    Driver(args.runtime, args.timeout).run()
