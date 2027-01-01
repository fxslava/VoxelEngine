# Machine navigation and maintenance

[`subsystems.json`](subsystems.json) is a maintained routing index. Its source paths and symbols are lookup anchors. Subsystem pages explain behavior and validation scope. The implementation and registered build/test targets resolve disputes.

## Schema version 1

The root object has `schema_version` (integer, currently `1`), `baseline` (full audited Git commit), and `subsystems` (array of records).

| Record field | Type and semantics |
| --- | --- |
| `id` | Stable lowercase hyphenated key. Keep it through renames. |
| `name`, `responsibility` | Short display name and one-sentence ownership summary. |
| `aliases`, `keywords`, `symptoms` | Arrays of search phrases. Match case-insensitively. |
| `docs`, `contracts`, `source_paths` | Arrays of root-relative paths. Include the subsystem page, required contract(s), and the smallest useful set of implementation paths. Directories are allowed in source paths. |
| `entry_points` | Array of objects with root-relative `path` and case-sensitive `symbol`. A symbol can be namespace-qualified. |
| `dependencies` | Subsystem IDs consulted by this subsystem. Keep direct cross-system edges only; runtime feature availability may vary by backend. Cycles are allowed. |
| `consumers` | Subsystem IDs for reverse dependency lookup. This is the inverse of `dependencies` and is checked by the validator. |
| `tests` | Array of objects identifying a `path` and either a `ctest` name in a CMake file or a `symbol` in a runnable test/harness. Confirm device prerequisites through the workflow page. |

Use the task map for symptom-specific routing. For automated retrieval, match aliases, keywords and symptoms, return the top subsystem doc and relevant entry points, then expand contract and dependency links on demand.

## Validation

From the checkout root run `python -B tools/validate_architecture_docs.py`. The command checks navigation pages and their outgoing local links, including Markdown heading anchors. It validates index structure, paths, exact case, CTest registrations, inverse edges, coverage of current architecture pages and representation of all top-level `src` modules. Source symbol checks are lexical and limited to explicit machine entries. Links may target source or legacy documents, whose own outgoing links and historical claims are outside this validation scope. A passing run establishes navigation integrity; runtime behavior still needs the checks named in the routing pages.
