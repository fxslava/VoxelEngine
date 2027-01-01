# Shader material graphs

The native editor supports authored surface graphs and instances. A material graph compiles authoring data into HLSL and bound parameters for preview and terrain baking. The [render graph](rendering.md) records the passes which consume those products.

| Read | Symbols and reason |
| --- | --- |
| [Graph API](../../src/graph/Graph.h), [implementation](../../src/graph/Graph.cpp) | `discover`, `generate`, `Registry`, `Domain`, `Product` discover annotated HLSL definitions, resolve typed nodes, generate source and enumerate bindings/dependencies. |
| [Material domain](../../src/graph/Material.h), [nodes](../../src/graph/nodes) | Read for terrain material semantics, input slot expressions and HLSL function definitions. |
| [Graph editor](../../src/editor/graphPanel.cpp), [instance IO](../../src/graph/Instances.cpp) | `openGraphPanel`, `loadAsset`, `baseGraph`, `saveInstance` trace the editable graph, base asset and overrides. |
| [DXC](../../src/graph/Dxc.cpp), [runtime](../../src/graph/Runtime.cpp) | `compile`, `build`, `update`, `render`, `apply` cover shader compilation/cache, async build, live binding publication and frame ownership. |
| [Runtime API](../../src/graph/Runtime.h), [material pass](../../src/material/materialPass.h) | `assign`, `bakePSO`, `parameters`, `revision` expose the active render binding. The material pass selects stage inputs and synchronizes its field source before dispatch. |
| [Graph tests](../../tests/graphTests.cpp), [graph acceptance](../../tools/graph_acceptance.py) | Node discovery, validation, graph/instance IO and separate interactive checks. |

## Flow and authority

1. The editor edits a CPU graph draft. Instance loading resolves a base graph and applies overrides. Stable node and port identities matter to edge references and instance override keys.
2. Node definitions and domain bindings generate an HLSL product with parameter slots and dependencies. Shader compile/cache and texture bindings are separate work. The runtime keeps preview and assigned terrain drafts separate.
3. During rendering, runtime `update` collects completed work, checks whether the result still matches the request and publishes the usable binding. A value-only edit can reuse a pipeline while updating bindings. Source/layout changes go through generation, compilation and PSO publication.
4. The material pass consumes the published graph revision and native terrain inputs. Fields and stage settings determine where or when products are sampled. The graphics frame retains GPU objects required by submitted work. [GPU lifetime](../contracts/gpu-execution.md), [fields](fields-vegetation.md).

## Changes and diagnosis

- Add a node through the nearby [node definitions](../../src/graph/nodes), then check discovery and domain compatibility in `generate`. Verify graph load, preview and terrain use separately when both should support the node.
- For wrong HLSL or invalid pins, check the graph definition, its node/port types and active domain before examining DXC/cache results. The runtime exposes preview status, source and errors.
- When preview works and terrain remains stale, check assignment, saved base/instance paths, the published revision and bake stage/variant. Observe an actual terrain render and test reopen.
- For unexpected PSO work after a knob edit, compare generated source and slots before comparing cache builds. Inspect binding reuse and frame retirement using the [GPU contract](../contracts/gpu-execution.md).

Run `ctest --test-dir <native-build> -R '^GraphTests$' --output-on-failure`. For GPU validation use the opt-in [`Driver::qualify`](../../tools/graph_acceptance.py) with a mapped native runtime. [Graph authoring history](../w17-graph-editor.md) and [shader graph evidence](../w17-shader-graphs.md) describe particular wave tests.
