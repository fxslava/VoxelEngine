"""Read-only logical byte inventory. Do not follow junctions or symlinks."""
import collections
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import time


def git(*args, cwd=None):
    return subprocess.check_output(['git', '--no-optional-locks', *args], cwd=cwd,
                                   encoding='utf-8', errors='replace').strip('\n')


def reparse(path):
    return bool(path.lstat().st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT)


def owner(path):
    return subprocess.check_output(['pwsh','-NoProfile','-Command',
        '(Get-Acl -LiteralPath $env:SCAN_ROOT).Owner'], encoding='utf-8',
        env=dict(os.environ, SCAN_ROOT=str(path))).strip()


def scan(root, registration, successor):
    row = dict(path=str(root), owner=owner(root), bytes=0, files=0, linksSkipped=[],
               errors=[], potentialBuildBytes=0, blocked=['No approved cleanup scope',
               'No user acceptance of successor', 'Active use and evidence preservation unverified'])
    groups = collections.Counter()
    caches = {}
    pending = [root]
    while pending:
        parent = pending.pop()
        try:
            for path in parent.iterdir():
                if path in registration:
                    continue
                try:
                    info = path.lstat()
                    if info.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                        row['linksSkipped'].append(str(path))
                        continue
                    if stat.S_ISDIR(info.st_mode):
                        pending.append(path)
                        continue
                    rel = path.relative_to(root)
                    row['bytes'] += info.st_size
                    row['files'] += 1
                    groups['/'.join(rel.parts[:2]) if len(rel.parts)>1 else '.'] += info.st_size
                    if rel.parts[0]=='out' and path.suffix in {'.obj','.lib','.ilk','.pdb','.exe','.dll'}:
                        row['potentialBuildBytes'] += info.st_size
                    if path.name == 'CMakeCache.txt':
                        caches[rel.as_posix()] = [line for line in path.read_text(errors='replace').splitlines()
                            if re.match(r'(CMAKE_HOME_DIRECTORY|FETCHCONTENT_SOURCE_DIR_\w+|VOXEL_ENABLE_CUDA):\w+=.',line)]
                except OSError as exc:
                    row['errors'].append(str(exc))
        except OSError as exc:
            row['errors'].append(str(exc))
    row['groups'] = groups
    row['buildDependencies'] = caches
    if row['linksSkipped'] or row['errors']:
        row['blocked'].append('Skipped reparse point or partial inventory')
    if root not in registration:
        row['blocked'].append('Legacy loose files outside registered worktrees')
        return row
    row.update(registration[root])
    if 'HEAD' not in row:
        row['blocked'].append('Unborn worktree')
        return row
    row['retainedBy'] = git('for-each-ref','--contains='+row['HEAD'],'--format=%(refname)','refs/heads').splitlines()
    row['ancestorOfSuccessor'] = git('merge-base',row['HEAD'],successor)==row['HEAD']
    if not row['ancestorOfSuccessor']:
        row['blocked'].append('Not an ancestor of successor')
    status = git('status','--porcelain','-uall',cwd=root).splitlines()
    row['dirty'] = [s for s in status if not s.startswith('??')]
    row['untracked'] = [s[3:] for s in status if s.startswith('??')]
    if status:
        row['blocked'].append('Dirty or untracked files')
    row['ignored'] = git('ls-files','--others','--ignored','--exclude-standard','--directory',cwd=root).splitlines()
    row['ignoredInputs'] = []
    ignored = git('ls-files','--others','--ignored','--exclude-standard','-z','--','assets','tests','docs',cwd=root)
    for name in filter(None,ignored.split('\0')):
        file = root / name
        if any(reparse(p) for p in (file,*file.parents)):
            continue
        with file.open('rb') as stream:
            row['ignoredInputs'].append(dict(path=name, bytes=file.stat().st_size,
                sha256=hashlib.file_digest(stream,'sha256').hexdigest()))
    if row['ignored']:
        row['blocked'].append('Review ignored data and preserve all unique inputs and evidence')
    return row


def inventory(successor, parent=Path('E:/')):
    registration = {}
    for entry in git('worktree','list','--porcelain').split('\n\n'):
        fields = dict(line.split(' ',1) if ' ' in line else [line,True] for line in entry.splitlines())
        path = Path(fields.pop('worktree'))
        if parent in path.parents:
            registration[path]=fields
    roots = [parent/('ISOLITH'+suffix) for suffix in ('4','41','5','51')]
    rows, skipped = [], []
    for path in [*roots,*registration]:
        if any(os.path.lexists(p) and reparse(p) for p in reversed((path,*path.parents))):
            skipped.append(str(path))
            continue
        if not path.exists() and path in roots and path not in registration:
            continue
        if not path.exists():
            skipped.append(str(path))
            continue
        row = scan(path, registration, successor)
        row['legacy'] = any(root==path or root in path.parents for root in roots)
        if not row['legacy']:
            row['blocked'].append('Current lease or other project worktree outside legacy scope')
        rows.append(row)
    freq = collections.Counter(a['sha256'] for r in rows for a in r.get('ignoredInputs',[]))
    for row in rows:
        for a in row.get('ignoredInputs',[]):
            a['uniqueAmongScannedIgnoredInputs']=freq[a['sha256']]==1
    return dict(dryRun=True, asOfUtc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), successor=successor,
        bytesApprovedForRemoval=0, skipped=skipped, rows=rows,
        legacyLogicalBytes=sum(r['bytes'] for r in rows if r['legacy']),
        legacyPotentialBuildBytes=sum(r['potentialBuildBytes'] for r in rows if r['legacy']),
        note='Logical sizes only. Candidate binary extensions under out/ may include unique evidence or dependencies. '
             'Rebuild, compare and preserve before considering reclamation. No deletion during inventory. '
             'Ignored inputs cover assets, docs and tests. Group keys are first two path components. '
             'Active builds may change during scan. Common repository dependency is '+git('rev-parse','--path-format=absolute','--git-common-dir'))


if __name__ == '__main__':
    print(json.dumps(inventory(git('rev-parse','--verify',sys.argv[1]+'^{commit}')), indent=2))
