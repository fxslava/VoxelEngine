#!/usr/bin/env python3
"""Check the maintained ISOLITH navigation set with the Python standard library."""

import json
import re
import sys
from functools import cache
from pathlib import Path, PurePosixPath
from urllib.parse import unquote, urlsplit


ROOT = Path(__file__).resolve().parents[1]
INDEX = ROOT / "docs/navigation/subsystems.json"
SUBSYSTEM_DIRS = ("systems", "backends", "workflows")
PAGE_DIRS = (*SUBSYSTEM_DIRS, "contracts", "decisions", "navigation")
ENTRY_DOCS = ("AGENTS.md", "docs/INDEX.md", "docs/ARCHITECTURE.md", "docs/TASK_MAP.md", "docs/GLOSSARY.md")
LOCAL_LINK = re.compile(r"\]\(\s*(?:<([^>\n]+)>|([^\s)]+))")
REFERENCE = re.compile(r"(?m)^\s{0,3}\[([^\]\n]+)\]:\s*(?:<([^>\n]+)>|([^\s]+))")
REFERENCE_USE = re.compile(r"\[([^\]\n]+)\]\[([^\]\n]*)\]")
INLINE_CODE = re.compile(r"(?<!\x60)\x60([^\x60\n]+)\x60(?!\x60)")
REPO_PATH = re.compile(r"(?:\./)?(?:src|tests|tools|scripts|cmake|profiler|docs|\.github)/[\w./-]+")
TEMP_PATH = re.compile(
    r"(?i)(?:\b[A-Z]:[\\/]|(?<![\w./])/(?:tmp|mnt/data|var/tmp)/|"
    r"\bISOLITH[\\/]+Slots[\\/]+S\d{2}\b|[\\/]\.codex[\\/]visualizations[\\/])"
)
RECORD_FIELDS = {
    "id", "name", "responsibility", "aliases", "keywords", "symptoms", "docs",
    "contracts", "source_paths", "entry_points", "dependencies", "consumers", "tests",
}


@cache
def read(path):
    return path.read_text(encoding="utf-8-sig")


def markdown_lines(text):
    fence = None
    for line in text.splitlines():
        marker = re.match(r"^\s{0,3}(\x60{3,}|~{3,})(.*)$", line)
        if fence:
            if marker and marker[1].startswith(fence) and not marker[2].strip():
                fence = None
            yield ""
        elif marker:
            fence = marker[1]
            yield ""
        else:
            yield line


@cache
def anchors(path):
    found = set(re.findall(r"""<a\b[^>]*(?:id|name)=["']([^"']+)""", read(path)))
    heading_counts = {}
    previous = ""
    for line in markdown_lines(read(path)):
        heading = re.match(r"^\s{0,3}#{1,6}\s+(.+?)\s*#*\s*$", line)
        title = heading[1] if heading else ""
        if not title and previous.strip() and re.fullmatch(r"\s{0,3}(?:=+|-+)\s*", line):
            title = previous.strip()
        if title:
            slug = re.sub(r"[^\w -]", "", title.lower()).replace(" ", "-")
            count = heading_counts.get(slug, 0)
            candidate = f"{slug}-{count}" if count else slug
            while candidate in found:
                count += 1
                candidate = f"{slug}-{count}"
            heading_counts[slug] = count + 1
            found.add(candidate)
        previous = line
    return found


@cache
def exact_case(relative):
    location = ROOT
    for part in relative.parts:
        if part not in {child.name for child in location.iterdir()}:
            return False
        location /= part
    return True


class Check:
    def __init__(self):
        self.errors = []
        self.links = 0
        self.paths = set()
        self.navigation_targets = set()
        self.symbols = 0
        self.tests = 0

    def error(self, where, message):
        self.errors.append(f"{where}: {message}")

    def path(self, where, relative, base=ROOT):
        if not relative or "\\" in relative or Path(relative).is_absolute():
            self.error(where, f"expected a repository-relative path: {relative!r}")
            return None
        target = (base / relative).resolve()
        if not target.is_relative_to(ROOT) or not target.exists():
            self.error(where, f"missing or out-of-tree path: {relative}")
            return None
        # Preserve the typed components for case checking on Windows.
        logical = []
        for component in (*base.relative_to(ROOT).parts, *PurePosixPath(relative).parts):
            if component == "..":
                if not logical:
                    self.error(where, f"path traverses outside the checkout: {relative}")
                    return None
                logical.pop()
            else:
                logical.append(component)
        repo_path = PurePosixPath(*logical)
        if not exact_case(repo_path):
            self.error(where, f"path has incorrect case: {relative}")
            return None
        self.paths.add(repo_path)
        return target

    def link(self, page, location, destination):
        try:
            url = urlsplit(destination)
        except ValueError:
            self.error(location, f"invalid link: {destination}")
            return
        if url.scheme or url.netloc:
            return
        self.links += 1
        target = self.path(location, unquote(url.path), page.parent) if url.path else page
        if target and page == ROOT / "docs/INDEX.md":
            self.navigation_targets.add(target)
        if target and target.suffix.lower() == ".md" and url.fragment:
            if unquote(url.fragment) not in anchors(target):
                self.error(location, f"missing Markdown heading: {destination}")

    def markdown(self, page):
        name = page.relative_to(ROOT).as_posix()
        text = read(page)
        for number, line in enumerate(text.splitlines(), 1):
            if TEMP_PATH.search(line):
                self.error(f"{name}:{number}", "machine-specific or temporary path")
        for number, line in enumerate(markdown_lines(text), 1):
            location = f"{name}:{number}"
            for match in LOCAL_LINK.finditer(line):
                self.link(page, location, match[1] or match[2])
            for match in INLINE_CODE.finditer(line):
                if REPO_PATH.fullmatch(match[1]):
                    self.path(location, match[1])
        body = "\n".join(markdown_lines(text))
        references = {}
        for match in REFERENCE.finditer(body):
            references[match[1].casefold()] = match[2] or match[3]
        for destination in references.values():
            self.link(page, name, destination)
        for match in REFERENCE_USE.finditer(body):
            key = (match[2] or match[1]).casefold()
            if key not in references:
                self.error(name, f"undefined Markdown reference: {key}")

    def strings(self, row, field, where, empty=False):
        items = row.get(field)
        if not isinstance(items, list) or not all(isinstance(item, str) and item.strip() for item in items):
            self.error(where, f"{field} must be an array of non-empty strings")
            return []
        if (not empty and not items) or len(items) != len(set(items)):
            self.error(where, f"{field} has missing or repeated values")
        return items

    def evidence(self, row, field, where):
        entries = row.get(field)
        if not isinstance(entries, list) or not entries:
            self.error(where, f"{field} requires an array of source evidence")
            return
        shapes = [{"path", "symbol"}]
        if field == "tests":
            shapes.append({"path", "ctest"})
        for entry in entries:
            if not isinstance(entry, dict) or set(entry) not in shapes or not all(
                isinstance(value, str) and value.strip() for value in entry.values()
            ):
                self.error(where, f"invalid {field} entry: {entry!r}")
                continue
            path = self.path(where, entry["path"])
            if not path or not path.is_file():
                self.error(where, f"evidence requires a source file: {entry['path']}")
                continue
            if "ctest" in entry:
                self.tests += 1
                pattern = r"\badd_test\s*\(\s*NAME\s+" + re.escape(entry["ctest"]) + r"(?=\s|\))"
                if not re.search(pattern, read(path)):
                    self.error(where, f"unregistered CTest name: {entry['ctest']} in {entry['path']}")
            else:
                self.symbols += 1
                symbol = entry["symbol"]
                pattern = r"(?<!\w)" + re.escape(symbol) + r"(?!\w)"
                if not re.search(pattern, read(path)):
                    self.error(where, f"source symbol absent: {symbol} in {entry['path']}")

    def index(self):
        if TEMP_PATH.search(read(INDEX)):
            self.error("index", "machine-specific or temporary path")
        index = json.loads(read(INDEX))
        if not isinstance(index, dict) or set(index) != {"schema_version", "baseline", "subsystems"}:
            self.error("index", "unexpected root fields")
            return 0
        if type(index["schema_version"]) is not int or index["schema_version"] != 1:
            self.error("index", "unsupported schema version")
        if not isinstance(index["baseline"], str) or not re.fullmatch(r"[a-f0-9]{40}", index["baseline"]):
            self.error("index", "baseline must be a full Git commit hash")
        records = index["subsystems"]
        if not isinstance(records, list) or not records:
            self.error("index", "subsystems must be a non-empty array")
            return 0
        edges = {}
        docs = set()
        roots = set()
        contract_pages = set()
        for number, row in enumerate(records, 1):
            where = f"subsystem {number}"
            if not isinstance(row, dict) or set(row) != RECORD_FIELDS:
                self.error(where, "unexpected subsystem fields")
                continue
            sid = row["id"]
            if not isinstance(sid, str) or not re.fullmatch(r"[a-z][a-z0-9]*(?:-[a-z0-9]+)*", sid) or sid in edges:
                self.error(where, f"invalid or duplicate ID: {sid!r}")
                continue
            where = sid
            for field in ("name", "responsibility"):
                if not isinstance(row[field], str) or not row[field].strip():
                    self.error(where, f"{field} must be a non-empty string")
            for field in ("aliases", "keywords", "symptoms"):
                self.strings(row, field, where)
            edges[sid] = [set(self.strings(row, f, where, empty=True)) for f in ("dependencies", "consumers")]
            for field in ("docs", "contracts", "source_paths"):
                for value in self.strings(row, field, where):
                    target = self.path(where, value)
                    if not target:
                        continue
                    parts = target.relative_to(ROOT).parts
                    if field == "source_paths" and len(parts) > 1 and parts[0] == "src":
                        roots.add(parts[1])
                    if field == "docs":
                        if target.suffix != ".md" or parts[:1] != ("docs",):
                            self.error(where, f"subsystem docs require a Markdown page under docs: {value}")
                        if target in docs:
                            self.error(where, f"subsystem page belongs to multiple records: {value}")
                        docs.add(target)
                    if field == "contracts":
                        if target.suffix != ".md" or parts[:2] != ("docs", "contracts"):
                            self.error(where, f"expected a contract Markdown page: {value}")
                        contract_pages.add(target)
            self.evidence(row, "entry_points", where)
            self.evidence(row, "tests", where)
        for sid, (dependencies, consumers) in edges.items():
            invalid = (dependencies | consumers) - (edges.keys() - {sid})
            if invalid:
                self.error(sid, f"invalid dependency/consumer edges: {sorted(invalid)}")
            expected = {other for other, (deps, _) in edges.items() if sid in deps}
            if consumers != expected:
                self.error(sid, f"consumers must be the inverse of dependencies: {sorted(expected)}")
        for folder in SUBSYSTEM_DIRS:
            for page in (ROOT / "docs" / folder).rglob("*.md"):
                if page not in docs:
                    self.error("coverage", f"unindexed subsystem page: {page.relative_to(ROOT).as_posix()}")
        for page in (ROOT / "docs/contracts").rglob("*.md"):
            if page not in contract_pages:
                self.error("coverage", f"unindexed contract: {page.relative_to(ROOT).as_posix()}")
        for page in sorted((docs | contract_pages) - self.navigation_targets):
            self.error("coverage", f"missing from docs/INDEX.md: {page.relative_to(ROOT).as_posix()}")
        for item in (ROOT / "src").iterdir():
            if (item.is_dir() or item.suffix in {".cpp", ".h"}) and item.name not in roots:
                self.error("coverage", f"unrepresented source module: src/{item.name}")
        return len(edges)


def main():
    check = Check()
    pages = [ROOT / path for path in ENTRY_DOCS]
    pages.extend(
        page for folder in PAGE_DIRS for page in sorted((ROOT / "docs" / folder).rglob("*.md"))
    )
    try:
        for page in pages:
            check.markdown(page)
        count = check.index()
    except (OSError, UnicodeError, ValueError) as error:
        check.error("input", str(error))
        count = 0
    if check.errors:
        print("\n".join(check.errors), file=sys.stderr)
        return 1
    print(
        f"Validated {len(pages)} Markdown pages, {check.links} local links, {len(check.paths)} distinct "
        f"repository paths, {count} subsystems, {check.symbols} symbol references, "
        f"and {check.tests} CTest registrations."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
