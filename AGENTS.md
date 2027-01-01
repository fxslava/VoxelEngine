# Local ISOLITH work

## Start with the task

- Use the [task map](docs/TASK_MAP.md) to find the minimum reading for a change or symptom, then confirm the linked symbols in the target checkout.
- Use the [subsystem index](docs/INDEX.md) for a module, the [architecture map](docs/ARCHITECTURE.md) for a cross-system trace, and the [glossary](docs/GLOSSARY.md) for project terms.
- Read the contract linked by the route before modifying an interface, key, persistent format, resource owner or update handoff.
- Treat the target checkout's implementation as authoritative. The [baseline notes](docs/decisions/baseline.md) identify branch-local work, design intent, known drift and open questions. Use older architecture packs and wave reports with their revision and test conditions.

## Workspace and delivery

Read the installed `~/.codex/skills/isolith-workspace/SKILL.md` before working on ISOLITH. Follow its registry-aware sparse workspace and shared input procedure, including when a checkout has older instructions. The [repository skill](.agents/skills/isolith/SKILL.md) contains legacy workflow details. Use PowerShell 7.3+ and the Python version required by the active tools.

Inspect Git status, ancestry, existing branches/worktrees, lease and process ownership first. Keep other sessions, older waves and the primary checkout intact. Use the owned session and slot, checkout with LFS smudge disabled per worktree, and route builds, runtime files, temporary files and reports into private lease storage. Resolve shared immutable inputs through the verified map and share only read-only, revision-matched dependency sources. Use private scene copies for editing and verify reopen. Preserve terrain base/delta dependencies.

Serialize device runs with the adapter lock and keep builds separate from measurements. Development is the default. Git integration requests are Git-only unless builds or checks were requested. Build or package into Evaluation or Release scope only on request. Smoke-test each requested portable package from a fresh extraction using its relative launchers and required inputs. Record hashes and preserve prior publications.

Finish a validated wave with its exact integration commit and verify the feature ref. Do not push or merge into `develop` without authorization. Follow the active skill for hold and retirement. Retire only owned, idle work, after verifying durable history, paths, active processes and dependencies. Review cleanup plans, preserve unique evidence/assets, and never follow junctions during cleanup.

## Maintaining this map

- Update the relevant source map and contract whenever implementation ownership, compatibility or behavior changes. Name stable symbols and flag uncertainty.
- Update the [machine index](docs/navigation/subsystems.json) when subsystem routes, ownership, tests or dependencies change. Follow the [schema](docs/navigation/README.md).
- Run `python -B tools/validate_architecture_docs.py` from the checkout root. Record source and runtime verification with the task when applicable.
