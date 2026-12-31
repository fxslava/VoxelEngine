# ISOLITH MCP

Use CPython 3.12 on Windows. The editor enables automation only when
`ISOLITH_MCP_INSTANCE` is set before startup. Use a distinct instance per editor
and restrict access to trusted clients running under the same Windows account.
A second editor cannot claim the same pipe. Names accept 1–48 ASCII letters,
digits, underscores or hyphens and Windows compares them case-insensitively.

From the development checkout in PowerShell, with the verified map prepared:

```powershell
./tools/isolith_mcp/launch.ps1 -Mode MCP -Instance S03
```

Add this stdio entry to a client that accepts `mcpServers`. Adjust the checkout
and instance together. No package installation, network service or shell is required.

```json
{
  "mcpServers": {
    "isolith": {
      "command": "py",
      "args": ["-3.12", "-B", "C:/ISOLITH/Slots/S03/integration/tools/isolith_mcp/server.py", "--instance", "S03"]
    }
  }
}
```

## Calling and replaying commands

The server relays editor arguments unchanged. Start with `inspect` to check the
active editor's schemas, supported values and operations. Use `scene` for documents,
`view` for cameras and captures, `query` for spatial samples, `select`, `get`
and `set` for properties, `create`, `transform` and `delete` for entities,
`asset` for imports and placement, `stroke` for brushes, `history` for grouping
and undo, and `status` for progress. Use `history` with `op="batch"` and
`commands=[{"tool":"...", "args":{...}}]` for grouped requests where supported.
The editor defines transaction behavior. The transport never retries a submitted edit.

Run Python from this directory. The example uses a real child stdio server.

```python
from client import Client

with Client("S03", journal="session.jsonl") as editor:
    print(editor.call("inspect"))
    print(editor.call("status"))
    print(editor.latency_ms)
```

The optional journal appends only successful requests and wall-clock latency.
Choose a fresh file for each run. To replay from the same initial state with the
same input paths and identifiers, run
`py -3.12 -B client.py --instance S03 session.jsonl`. Replay stops at the first
error. It neither resets the scene nor remaps identifiers. Replaying into an
already modified document can duplicate edits.

## Failure behavior and tests

The server accepts newline-delimited UTF-8 JSON-RPC 2.0. Initialize and send
`notifications/initialized` before using tools. Calls return compact JSON text,
plus structured content for protocol versions from 2025-06-18. Check
`isError` on tool results. The example client raises RuntimeError on failure.
Requests and native replies are limited to 1 MiB each. Each native frame uses
a little-endian uint32 byte length followed by UTF-8 JSON on a local byte pipe.

Calls run in order with up to 64 outstanding per server. The default 120-second
deadline includes queue time. Set `--timeout` in seconds up to 600. Send
`notifications/cancelled` with `params.requestId` to cancel queued work or
disconnect from an active request. Cancellation cannot reverse an edit already
executing on the editor thread. Check the document and operation status before
retrying after a timeout, disconnection or cancellation. Use one authoring
client at a time for multi-call transactions.

Run `py -3.12 -B test_protocol.py -v` for device-free lifecycle, discovery,
cancellation, offline handling and local named pipe framing tests. The pipe test
uses a temporary peer and does not qualify the native editor.

## Native launcher and bunker

Run the following from the integration worktree with a verified Release build.
The launcher obtains the workspace adapter lock for the editor lifetime. Run the
client in a second terminal. The default instance name is the slot ID. Mountain
and Bunker expose a pipe only with `-EnableMcp`. MCP mode opens stock Mountain
with the pipe enabled. Use one editor at a time on this workstation.

```powershell
./tools/isolith_mcp/launch.ps1 -Mode Bunker -EnableMcp
```

The branch includes the editable UndergroundBunker scene, active snapshot,
material recipe and twelve processed prop pairs in Git LFS. From a sparse
integration checkout, fetch the inputs before preparing the private runtime.
Use the normal workspace build procedure for a new build.

```powershell
git lfs fetch origin HEAD
py -3.12 -B tools/isolith_dev.py
```

Bunker mode reads the verified map. Private runtime files take precedence.
Save As to a new scene name to keep the shared snapshot intact. A new replay
defaults to BunkerReplay.scene. Review defaults to UndergroundBunker.scene.

Only to regenerate the processed props from original FBXs, use Blender 5.3's
full executable path if it isn't on PATH. This optional step writes to the
private runtime and requires the original local collection.

```powershell
py -3.12 -B tools/terran_source_audit.py C:/testTripo/Terran_Bunker ../tmp/sources.json
blender --background --factory-startup --python-exit-code 1 --python tools/terran_blender.py -- ../tmp/sources.json out/dev/src/editor
```

To reconstruct the bunker, launch in MCP mode with clean Mountain, then run
the following once with a fresh scene name and evidence directory.

```powershell
py -3.12 -B tools/isolith_mcp/bunker.py --instance S03 --name SecondBunker.scene --output ../reports/second
```

Use bunker.py for replay. It generates modular static mesh inputs, resolves
new asset IDs, samples the actual terrain and waits on specific operations.
Only public MCP calls change the scene. The resulting requests.jsonl records
the successful calls and their measured durations. If interrupted, inspect
the document before starting a fresh run. Scene creation forks the open
document. Keep the document's layer sidecars and imported textures with it.
For review, open the default UndergroundBunker with MCP enabled and run

```powershell
py -3.12 -B tools/isolith_mcp/walk.py --instance S03 --output ../reports/route.json
py -3.12 -B tools/isolith_mcp/bunker.py --instance S03 --review --output ../reports/review-new
```

Review checks clearance, saves three viewport captures and exercises Outliner
duplication, undo and redo. It leaves the object count unchanged and may set
the dirty flag. Close that test session without saving. Review and walk use
session-only free flight and restore contact and flight speed. The final pose
remains in the viewport.

## Command boundaries

See [authoring](../../docs/mcp-author.md) and [spatial operations](../../docs/mcp-spatial.md).
Use history begin, then up to 128 reversible entity edits, then commit or cancel
from the same client. Edits are staged until commit, so reads cannot preview
uncommitted changes. A staging lease expires after two minutes. Prefer a single
batch for short assemblies. Terrain, field and material histories are separate.
Use status waits and operation IDs for asynchronous work. Global streaming can
remain active throughout.
