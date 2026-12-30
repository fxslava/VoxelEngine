"""Short live MCP check. Use a disposable Mountain editor. No file or application control."""
from argparse import ArgumentParser
import json
from pathlib import Path
from statistics import median
from time import monotonic

from isolith_mcp.client import Client


def verify(instance, obj=None):
    timings = []
    with Client(instance) as client:
        def call(tool, **args):
            result = client.call(tool, **args)
            timings.append(client.latency_ms)
            return result

        document = call("scene", op="get")
        if (document["dirty"] or document["busy"] or
                Path(document["path"]).name != "Mountain.scene" or
                call("history", op="get")["transaction"]):
            raise RuntimeError("Use a fresh disposable Mountain editor")
        assert "box" in call("inspect", op="author")["create"]["op"]
        baseline = call("get", op="list")["total"]
        center = [-105, 31, 17]
        box = dict(op="box", name="MCP test opening", position=center,
                   size=[3, 3, 4], csg="subtract")
        commands = [dict(tool="create", args=box),
                    dict(tool="create", args=dict(op="sphere", radius=-1))]
        try:
            call("history", op="batch", commands=commands)
        except RuntimeError as err:
            failure = err.args[0]
            assert failure["index"] == 1 and failure["rolledBack"], failure
        else:
            raise AssertionError("Invalid group was accepted")
        assert call("get", op="list")["total"] == baseline
        commands[1]["args"] = dict(op="cylinder", position=center, radius=.3, height=2)
        commands.append(dict(tool="create", args=dict(op="light", position=center, intensity=7, radius=4)))
        results = call("history", op="batch", commands=commands)["results"]
        ids = [row["id"] for row in results]
        assert len(set(ids)) == 3 and all(isinstance(item, str) for item in ids)
        assert call("select", ids=ids, saveAs="author-test")["ids"] == ids
        call("transform", selection="author-test", relative=True, position=[1, 0, 0])
        call("set", id=ids[0], cornerRadius=.25, name="Edited opening")
        row = call("get", id=ids[0], fields=["name", "position", "cornerRadius", "csg"])
        assert row["name"] == "Edited opening" and row["cornerRadius"] == .25
        assert row["position"] == [-104, 31, 17] and row["csg"] == "subtract"
        call("delete", id=ids[1])
        for _ in range(4):
            call("history", op="undo")
        assert call("get", op="list")["total"] == baseline
        call("history", op="redo")
        assert call("get", id=ids[0])["position"] == center
        assert call("get", id=ids[2])["intensity"] == 7
        call("history", op="undo")
        if obj:
            asset = call("asset", op="import", path=str(obj.resolve(strict=True)), **{"async": True})
            deadline = monotonic() + 60
            while asset["state"] != "ready":
                if monotonic() >= deadline:
                    raise TimeoutError("Import timed out")
                asset = call("asset", op="info", id=asset["id"])
            assert not asset["solid"] and asset["triangles"] > 0
            placed = call("asset", op="instantiate", id=asset["id"], position=center)
            assert call("get", id=placed["id"])["asset"] == asset["id"]
            call("history", op="undo")
        assert call("get", op="list")["total"] == baseline
        return dict(ok=True, commands=len(timings), median_ms=median(timings),
                    max_ms=max(timings), static_mesh=bool(obj))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--instance", required=True)
    parser.add_argument("--obj", type=Path, help="Optional processed static OBJ")
    options = parser.parse_args()
    print(json.dumps(verify(options.instance, options.obj)))
