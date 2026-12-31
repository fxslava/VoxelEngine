# Wave 17 shader graphs

## Add a node to a running editor

Save a UTF-8 **.hlsl** or **.hlsli** file under the private runtime's
`assets/nodes` directory. Create that directory if needed. Engine nodes live
in `shaders/nodes`. Set `ISOLITH_NODE_PATH` before launching to add more
library directories, separated by semicolons. The editor checks the library
roughly every 450 ms. The next menu refresh picks up the declaration.

```hlsl
// @node id="Project.EdgeWear"
// @name "Edge Wear"
// @category "Project/Finish"
// @doc "Reveal the underlying finish on steep faces."
// @input normalWS semantic="SurfaceNormal"
// @input onset id="threshold" name="Onset" default=0.5 min=0 max=1
// @input width default=0.1 min=0.001 max=1
// @output name="Wear"
float ProjectEdgeWear(float3 normalWS, float onset, float width) {
    return 1.0 - smoothstep(onset - width, onset + width, abs(normalWS.y));
}
```

Connect **Wear** to the **gain** input of **Surface Material Output** in a
copy of the Mountain graph. The context supplies the geometric normal. A
connected float3 can override that input. Adjusting **Onset** changes a
runtime parameter. For an implementation change, replace the return with
`return smoothstep(onset - width, onset + width, abs(normalWS.y));` and save
the HLSL file. The visible response should invert when the new program is
ready. Apply changes in the editor and reopen the graph to check persistence.

The stable node type here is `Project.EdgeWear`. The return port's stable ID is
`result` and its display name is **Wear**. The input's HLSL name is `onset`
while saved wires and instance overrides refer to `threshold`. Preserve the
ID when renaming an argument. Each graph occurrence also has a separate
persistent ID.

## Supported declarations

- Place one `// @node` line before each ordinary function definition. The
  available metadata are `id`, `name`, `category`, `doc` and `domain`. All
  except `id` can instead be separate tags such as `// @domain "Material"`.
  Omitting the domain makes the definition available to any compatible
  domain. A domain still needs to supply every requested semantic.
- Declare the real HLSL parameters and return type. Use `// @input argument`
  followed by optional `id`, `name`, `doc`, `semantic`, `editor`, `min`,
  `max`, `default` and `static` attributes. Quote strings with spaces and
  comma-separated vectors. A scalar metadata default broadcasts to all
  vector components. `editor="color"` requests a color edit for a vector.
  Input ranges inform property editors. Constrain values in HLSL too where
  required for mathematical safety.
- Unconnected numeric inputs become slots. `static=1` embeds a specialization
  literal and disallows a wire. An input semantic is an expression from the
  selected domain. In the material adapter these include `WorldPosition`,
  `SurfaceNormal`, `UV`, `Footprint`, `VoxelMask`, `Elevation`, `Slope`,
  `LOD`, `Seed` and the full `Context`.
- Use float, float2 through float4, int, uint, bool, Texture2D, Texture2D<float4>,
  SamplerState, or a named structure known to the selected domain. A resource
  input needs a connection or a texture path. The material domain binds the
  sampler. Structures travel directly along typed connections. Type matching
  is exact. Add an explicit HLSL conversion function to change types.
- Use `out` arguments in any position for multiple outputs. Supply
  `// @output argument name="Label" id="key"` for each optional customization.
  A bare `// @output name="Label"` describes the return value. A `void`
  function must have at least one output. For example, see `sgBreak` in
  [Surface.hlsl](../src/graph/nodes/Surface.hlsl). Split `inout` into separate
  inputs and outputs.
- Keep declarations at file scope and explicit. The discovery grammar does
  not run a preprocessor, expand macros, or understand conditional declarations,
  array parameters, or arbitrary template types. Use pure functions with
  project-prefixed names. The compiler can share identical calls. Read-only
  texture sampling must use explicit gradients or a mip level for compute.
- Share helpers through unconditional `#include "file.hlsli"` directives. A
  library include resolves relative to the including file, then through the
  configured roots in order. Files are emitted once. Cycles and missing
  includes produce diagnostics. The dependency granularity is a file. Keep
  independently edited functions in separate files to avoid rebuilding another
  graph that uses the same file. Symbols inside helper files share HLSL scope.

## From files to a GPU program

[Graph.h](../src/graph/Graph.h) defines the compiler boundary. A `Registry`
snapshots source and declarations together. Save/load uses versioned JSON
with `id`, `root`, `output`, `nodes` and `edges`. A node serializes its type,
ID, coordinates, values and texture references. A wire records stable
`from`, `output`, `to` and `input` identifiers. Version 0 files with
`connections` and implicit return ports migrate in memory. Saving uses a
temporary file followed by rename. The asset stores no DXIL or descriptors.

The compiler walks backward from the selected result in declared input order.
An explicit stack produces dependency-first typed calls, rejects cycles in
the live subgraph, and discards disconnected work. Structural checks such
as duplicate IDs, dangling endpoints and duplicate input drivers apply to the
entire asset. One producer with several consumers runs once. Identical pure
calls reuse an intermediate when their inputs share the same expressions.
Distinct runtime slots stay independently editable. Static literals and
function bodies reach DXC together so its optimizer can fold constants
and remove dead code using HLSL's own semantics.

To implement another execution domain, supply a `Domain` with a name, result
type, HLSL signature, semantic expression map and binding callback. The callback
receives each `Slot` and its ordinal. Emit a typed expression addressing the
corresponding GPU value. Provide structure declarations before the generated
source and a suitable kernel after it. The domain owns dispatch, resources
and synchronization. The compiler has no dependency on editor panels, terrain,
DX12 or a particular output structure. [Material.h](../src/graph/Material.h)
and [graphDomain.hlsli](../src/shaders/graphDomain.hlsli) show one adapter.

The reference project separates metadata parsing, stable endpoint routing and
kernel scheduling in `ShaderMarkupParser`, `SimulationGraphBuilder` and
`UniversalSimulationNode`. Its `GraphSerializerService` stores edges and
positions, and `HLSLCompilerContext` reuses evaluated nodes and bindings. The
ISOLITH registry replaces the reference's handwritten menu list with source
discovery. It also gives ports IDs independent of their labels. The material
domain runs a single compiled evaluation within each preview or page kernel.

## DXC and diagnostics

[Dxc.cpp](../src/graph/Dxc.cpp) implements the Material DX12 adapter. The
cache under `private/GraphCache` contains preprocessed HLSL, DXIL with
reflection and a JSON manifest per key. Identity covers the DXC build, target,
options, binding and output layout versions, and the preprocessed source
including active engine includes, emitted library code and static inputs.
Runtime slot contents and texture paths are separate. The worker compiles
the same source snapshot used for lookup. Every load checks the digest and
reflects the bytecode again. Reflection verifies the allowed register spaces,
push constants, the graph view offset in the lighting buffer when retained,
and dispatch dimensions. An optimized-away lighting buffer is valid for a
parameterless preview. The page and preview contracts are specific to this
adapter. A future domain can use a different execution contract.

Parser errors include the source path and line. Graph errors identify nodes
and ports. DXC location labels `library0/...` refer to the first configured
library root. Labels `node/<id>/<function>` identify generated calls. If
duplicate node IDs are reported, remove the ambiguity in the libraries.
Duplicate declarations are excluded instead of relying on traversal order.

## Reproduce the focused checks

Run `out/dev/GraphTests.exe` after building the `GraphTests` target in the
leased integration checkout. This CPU test creates temporary synthetic HLSL
libraries under the lease's temporary directory. It exercises late discovery,
metadata, interleaved out arguments, graph migration, error paths, resource
rebinding, specialization and cache-independent source stability.

For the adapter check use a Visual Studio x64 developer shell with PowerShell
7 from the same checkout. Set `$slotTool`, `$slot` and `$session` to the
active registry-aware script and lease identity. Keep TMP and TEMP in the
lease. The command below assumes the Release graph library has been built.
The new scratch directory ensures cold lookups. The check needs no GPU.

```powershell
& $slotTool build -Slot $slot -Session $session -Run {
    $PSNativeCommandUseErrorActionPreference=$true
    $root=(Get-Location).Path
    $json=(Select-String '^FETCHCONTENT_SOURCE_DIR_JSON:PATH=' out/dev/CMakeCache.txt).Line -replace '^[^=]*=', ''
    if (!$json) { $json="$root/out/dev/_deps/json-src" }
    $scratch=New-Item -ItemType Directory (Join-Path $env:TEMP ("graph-"+[guid]::NewGuid()))
    New-Item -ItemType Directory "$scratch/shaders" | Out-Null
    Copy-Item src/shaders/*.hlsl* "$scratch/shaders"
    Push-Location $scratch
    try {
        $sources=@("$root/src/graph/Dxc.cpp","$root/tests/graphDxcProbe.cpp","$root/out/dev/isolith_graph.lib")
        cl.exe /nologo /W4 /DNOMINMAX /DWIN32_LEAN_AND_MEAN /std:c++17 /EHsc /MD "/I$root/src" "/I$json/include" @sources /Fe:probe.exe
        ./probe.exe $root | Tee-Object probe.log
    } finally { Pop-Location }
}
```

One focused run on a Ryzen 5 7500F used the Mountain graph with 37 registered
nodes and 112 live slots. Each immediate second load returned identical bytes.
Times include DXC preprocessing, cache I/O and reflection. The first miss
also includes compiler fingerprint initialization. These are single CPU
observations and exclude PSO creation, GPU page generation and frame latency.

| Adapter | Miss ms | Hit ms | DXIL bytes |
|---|---:|---:|---:|
| Preview | 196.14 | 1.38 | 57,524 |
| Page | 949.04 | 3.87 | 165,432 |
| Page with authored geology | 1205.33 | 2.77 | 190,840 |
| P7a page | 978.72 | 2.49 | 163,772 |
| P7a with authored geology | 1266.05 | 2.89 | 189,204 |
