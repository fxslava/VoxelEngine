"""Retire only registered legacy ISOLITH checkouts after offline recovery checks.

plan --successor <accepted commit> --output inventory.json
prepare --plan inventory.json --path <absolute path> [...] --archive <fresh directory>
apply --archive <directory> --path <same paths> --accept-successor <full SHA> --idle-verified

Run from the primary repository. Python 3.11+, psutil, Git and PowerShell 7.
The archive contains worktree-relative ZIPs and manifests. Extract to a fresh
scratch directory for inspection. Use retained refs to re-create a checkout.
Large LFS files are checked against the local LFS store. Ignored sidecars
stay at their original paths. If interrupted after a move, inspect journal.jsonl
and git worktree list before doing anything else. Never prune the moved tree.
"""
import argparse
import getpass
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import uuid
import zipfile

from isolith_inventory import git, inventory, owner, reparse


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def plain(p):
    require(p.is_absolute() and '..' not in p.parts, f'Unsafe path {p}')
    for parent in reversed([p, *p.parents]):
        if os.path.lexists(parent):
            require(not reparse(parent), f'Link at {parent}')


def write(p, data):
    with p.open('x', encoding='utf-8') as f:
        json.dump(data, f, indent=2)


def read(p):
    plain(p.absolute())
    return json.loads(p.read_text(encoding='utf-8-sig'))


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def common(path):
    return Path(git('rev-parse', '--path-format=absolute', '--git-common-dir', cwd=path))


def registered():
    rows = {}
    for entry in git('worktree', 'list', '--porcelain', '-z').strip('\0').split('\0\0'):
        fields = dict(line.partition(' ')[::2] for line in entry.split('\0'))
        rows[Path(fields.pop('worktree'))] = fields
    return rows


def check_idle(paths):
    import psutil
    needles = [p.as_posix().lower() for p in paths]
    for proc in psutil.process_iter(['pid', 'cwd', 'exe', 'cmdline'], ad_value=None):
        d = proc.info
        if d['pid'] in {os.getpid(), os.getppid()}:
            continue
        for arg in [d['cwd'], d['exe'], *(d['cmdline'] or [])]:
            if arg and any(re.search(re.escape(n) + r'($|[/\s"\\])', arg.lower().replace('\\', '/'))
                           for n in needles):
                raise ValueError(f'Active user PID {proc.pid}')


def identity(path, parent, successor, expected):
    plain(path)
    trees = registered()
    require(path in trees and path != next(iter(trees)), f'Not a linked checkout {path}')
    w = trees[path]
    prefix = {'ISOLITH4': 'wave4', 'ISOLITH41': 'wave4.1',
              'ISOLITH5': 'wave5', 'ISOLITH51': 'wave5.1'}
    area = path.parent.name
    require(path.parent.parent == parent and area in prefix, 'Outside legacy scope')
    name = 'integration' if area == 'ISOLITH4' and path.name == 'main' else path.name
    require(re.fullmatch('[a-z][a-z0-9-]*', name), 'Invalid worker name')
    ref = f'refs/heads/{prefix[area]}/{name}'
    require(w.get('branch') == ref == expected.get('branch') and
            'locked' not in w and 'prunable' not in w, 'Branch or lock mismatch')
    require(w['HEAD'] == expected['HEAD'] == git('rev-parse', '--verify', ref), 'Tip changed')
    require(successor == git('rev-parse', 'refs/heads/develop'), 'Successor moved')
    require(common(path) == common(Path.cwd()) and (path/'.git').is_file(), 'Wrong repository')
    who = owner(path)
    require(who == expected['owner'] and who.split('\\')[-1].lower() == getpass.getuser().lower(),
            'Owner mismatch')
    require(not any(path in p.parents for p in trees), 'Nested checkout')
    require(not any(path.parent.glob('*.lease.json')), 'Legacy lease')
    require(not any((parent/'ISOLITH'/'Slots').glob('*.lease.json')), 'Check active slot dependencies')
    gitdir = Path(git('rev-parse', '--absolute-git-dir', cwd=path))
    plain(gitdir)
    for marker in ('index.lock','MERGE_HEAD','CHERRY_PICK_HEAD','REVERT_HEAD','rebase-apply',
                   'rebase-merge','BISECT_LOG','sequencer'):
        require(not (gitdir/marker).exists(), 'Active Git operation')
    require(not git('status', '--porcelain', '-uall', cwd=path), 'Dirty or untracked work')
    entries = git('ls-files', '-v', '-z', cwd=path).strip('\0').split('\0')
    require(all(x.startswith('H ') for x in entries), 'Hidden changes or special index')
    return {x[2:] for x in entries}


def files(path):
    def fail(error):
        raise error
    for d, dirs, names in os.walk(path, onerror=fail):
        for name in dirs + names:
            p = Path(d)/name
            require(not reparse(p), f'Unsafe link {p}')
            if p == path/'.git' and p.is_file():
                continue
            require(name != '.git', f'Nested repository {p}')
            if name in names:
                require(stat.S_ISREG(p.stat().st_mode), f'Special file {p}')
                yield p


def layout(path, tracked):
    # No ignored path is silently discarded. Restore entire sidecar directories
    # by same-volume rename, including artifacts, recordings and unique fixtures.
    ignored = git('ls-files','--others','--ignored','--exclude-standard','--directory','-z',
                  cwd=path).strip('\0').split('\0')
    keep = []
    for key in sorted(filter(None, ignored), key=len):
        key = key.rstrip('/')
        if key == 'out' or key.startswith('out/') or any(key.startswith(k+'/') for k in keep):
            continue
        require(not any(t == key or t.startswith(key+'/') for t in tracked), 'Mixed tracked paths')
        plain(path/key)
        keep.append(key)
    require(not any(t == 'out' or t.startswith('out/') for t in tracked), 'Tracked build root')
    return keep


def lfs_store(path):
    for line in git('lfs','env', cwd=path).splitlines():
        if line.startswith('LocalMediaDir='):
            return Path(line.split('=',1)[1])
    raise ValueError('Cannot identify LFS store')


def verify_lfs(path, key, digest):
    pointer = git('show', 'HEAD:'+key, cwd=path)
    require(('oid sha256:'+digest) in pointer.splitlines(), 'Unverified large tracked file')
    obj = lfs_store(path)/digest[:2]/digest[2:4]/digest
    plain(obj)
    require(sha(obj) == digest, f'Missing or corrupt LFS object {digest}')


def snapshot(path, tracked, keep, archive=None):
    state = {}
    for file in files(path):
        key = file.relative_to(path).as_posix()
        info = file.stat()
        if any(key == k or key.startswith(k+'/') for k in keep):
            # Kept files never enter the Git removal target. Verify file identity
            # and metadata on each side of the same-volume rename.
            state[key] = ['retain', info.st_ino, info.st_size, info.st_mtime_ns]
            continue
        require(key in tracked or key.startswith('out/'), f'Unclassified file {key}')
        digest = sha(file)
        if key in tracked and info.st_size > 64*1024**2:
            verify_lfs(path, key, digest)
            state[key] = ['lfs', digest, info.st_size]
        else:
            if archive:
                archive.write(file, key)
            state[key] = ['zip', digest, info.st_size]
    require(tracked <= state.keys(), 'Missing tracked inputs')
    return state


def verify_backup(backup, state):
    expected = {k:v[1] for k,v in state.items() if v[0] == 'zip'}
    with zipfile.ZipFile(backup) as z:
        require(set(z.namelist()) == expected.keys(), 'Incomplete archive')
        for k, digest in expected.items():
            with z.open(k) as f:
                require(hashlib.file_digest(f,'sha256').hexdigest() == digest, 'Backup mismatch')


def validate_scope(paths, parent, archive):
    require(len(paths) == len(set(paths)), 'Duplicate path')
    plain(parent)
    plain(archive)
    require(all(archive != p and p not in archive.parents and archive not in p.parents
                for p in paths), 'Overlapping archive')
    primary = next(iter(registered()))
    require(Path.cwd() == primary, 'Run from primary checkout')
    require(primary not in archive.parents and common(primary) not in archive.parents,
            'Keep recovery archives outside the primary repository')
    for p in paths:
        plain(p)
    check_idle(paths)


def prepare(args):
    data = read(args.plan)
    require(data['dryRun'] and not data['skipped'], 'Incomplete inventory')
    selected = {Path(r['path']):r for r in data['rows'] if r['legacy'] and 'branch' in r}
    validate_scope(args.path, args.parent, args.archive)
    for p in args.path:
        require(p in selected, f'Not inventoried {p}')
        r = selected[p]
        require(not any(r[k] for k in ('linksSkipped','errors','dirty','untracked')),
                f'Unsafe inventory entry {p}')
        for other in data['rows']:
            if Path(other['path']) == p:
                continue
            for values in other['buildDependencies'].values():
                for v in values:
                    require(p.as_posix().lower() not in v.replace('\\','/').lower(),
                            f'Dependent checkout {other["path"]}')
    args.archive.mkdir(parents=True)
    records = []
    for path in args.path:
        row = selected[path]
        tracked = identity(path, args.parent, data['successor'], row)
        keep = layout(path, tracked)
        backup = args.archive/(path.parent.name+'-'+path.name+'.zip')
        with zipfile.ZipFile(backup,'x',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
            state = snapshot(path, tracked, keep, z)
        verify_backup(backup, state)
        records.append(dict(path=str(path), HEAD=row['HEAD'], branch=row['branch'], owner=row['owner'],
                            keep=keep, state=state, backup=backup.name, sha256=sha(backup)))
        print('Verified',path,len(state),backup.stat().st_size,flush=True)
    write(args.archive/'prepared.json',dict(repository=str(common(Path.cwd())),
          successor=data['successor'], records=records))

def apply(args):
    validate_scope(args.path, args.parent, args.archive)
    data = read(args.archive/'prepared.json')
    require(args.idle_verified and args.accept_successor == data['successor'] and
            data['repository'] == str(common(Path.cwd())), 'Missing approval or foreign repository')
    journal = args.archive/'journal.jsonl'
    plain(journal)
    if args.resume:
        # Resume is per path. Never try to repair or delete a half-moved checkout.
        history = {}
        for line in journal.read_text(encoding='utf-8').splitlines():
            event = json.loads(line)
            history[Path(event['path'])] = event
        for path in args.path:
            if path in history:
                event = history[path]
                require(event['event']=='begin' and not os.path.lexists(event['quarantine'])
                        and path in registered(), 'Inspect partial or completed move')
        data['records'] = [r for r in data['records'] if Path(r['path']) in args.path]
    else:
        require(not journal.exists(), 'Inspect prior retirement journal')
    require(args.path == [Path(r['path']) for r in data['records']], 'Scope mismatch')
    for row in data['records']:
        backup = args.archive/row['backup']
        require(backup.parent == args.archive, 'Unexpected archive path')
        plain(backup)
        require(sha(backup) == row['sha256'], 'Changed backup')
        verify_backup(backup, row['state'])
    def record(event, path, quarantine):
        with journal.open('a', encoding='utf-8') as f:
            print(json.dumps(dict(event=event, path=str(path), quarantine=str(quarantine))),file=f)
            f.flush()
            os.fsync(f.fileno())
    blocked = []
    for row in data['records']:
        path=Path(row['path'])
        tracked=identity(path,args.parent,data['successor'],row)
        keep=layout(path,tracked)
        require(keep == row['keep'] and snapshot(path,tracked,keep) == row['state'], 'Local files changed')
        check_idle([path])
        # Moving the registered checkout lets us put everything except the
        # source and verified out/ files back BEFORE git worktree remove.
        q=path.with_name('.retiring-'+uuid.uuid4().hex)
        record('begin',path,q)
        if keep:
            try:
                git('worktree','move',str(path),str(q))
            except subprocess.CalledProcessError:
                if os.path.lexists(q) or path not in registered():
                    raise
                blocked.append(str(path))
                print('Retained unmoved checkout',path,flush=True)
                continue
            record('moved',path,q)
            for k in keep:
                dst=path/k
                plain(dst)
                dst.parent.mkdir(parents=True,exist_ok=True)
                require(not dst.exists(), 'Sidecar destination collision')
                (q/k).rename(dst)
            for key,entry in row['state'].items():
                if entry[0] == 'retain':
                    st=(path/key).stat()
                    require(entry[1:]==[st.st_ino,st.st_size,st.st_mtime_ns], 'Sidecar changed')
            record('restored',path,q)
        else:
            q=path
        require(not git('status','--porcelain','-uall',cwd=q), 'Checkout changed')
        require(git('rev-parse','HEAD',cwd=q)==row['HEAD']==git('rev-parse',row['branch']),
                'Branch changed')
        require({f.relative_to(q).as_posix() for f in files(q)} ==
                {k for k,v in row['state'].items() if v[0]!='retain'}, 'File set changed')
        check_idle([q])
        git('worktree','remove','--',str(q))
        require(git('rev-parse',row['branch']) == row['HEAD'] and q not in registered(),
                'Check retention')
        record('removed',path,q)
        print('Retired',path,flush=True)
    require(not blocked, f'Unable to relocate {blocked}')


def main():
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--parent',type=Path,default=Path('E:/'),help='Drive root, override only for fixtures')
    commands=parser.add_subparsers(dest='action',required=True)
    plan=commands.add_parser('plan')
    plan.add_argument('--successor',required=True)
    plan.add_argument('--output',type=Path,required=True)
    for name in ('prepare','apply'):
        cmd=commands.add_parser(name)
        cmd.add_argument('--path',type=Path,nargs='+',required=True)
        cmd.add_argument('--archive',type=Path,required=True)
        if name=='prepare':
            cmd.add_argument('--plan',type=Path,required=True)
        else:
            cmd.add_argument('--accept-successor',required=True)
            cmd.add_argument('--idle-verified',action='store_true')
            cmd.add_argument('--resume',action='store_true',help='After journal review, retry only unmoved prepared paths')
    a=parser.parse_args()
    if a.action=='plan':
        write(a.output,inventory(git('rev-parse','--verify','--end-of-options',a.successor+'^{commit}'),a.parent))
    elif a.action=='prepare':
        prepare(a)
    else:
        apply(a)


if __name__=='__main__':
    try:
        main()
    except (OSError,ValueError,KeyError,subprocess.CalledProcessError,zipfile.BadZipFile) as exc:
        sys.exit(f'Refused or interrupted. Inspect recovery records. {exc}')
