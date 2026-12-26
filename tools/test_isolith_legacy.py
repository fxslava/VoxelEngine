"""Offline disposable Git checkouts only. Run with Python 3.11 and psutil."""
from pathlib import Path
import tempfile
import json
import subprocess
import sys
import unittest
import zipfile


TOOL=Path(__file__).with_name('isolith_legacy.py')


class LegacyRetirement(unittest.TestCase):
    def run_cmd(self,*args,ok=True):
        result=subprocess.run(args,cwd=self.repo,text=True,capture_output=True)
        self.assertEqual(result.returncode==0,ok,result.stdout+result.stderr)
        return result.stdout.strip()

    def git(self,*args):
        return self.run_cmd('git',*args)

    def cli(self,*args,ok=True):
        return self.run_cmd(sys.executable,'-B',TOOL,'--parent',self.root,*args,ok=ok)

    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name).resolve()
        self.repo=self.root/'primary'
        self.repo.mkdir()
        self.git('init','-q','-b','develop')
        self.git('config','user.name','Local fixture')
        self.git('config','user.email','fixture@example.invalid')
        (self.repo/'.gitignore').write_text('out/\nartifacts/\n*.trace\n')
        (self.repo/'doc').write_text('tracked\n')
        self.git('add','.')
        self.git('commit','-qm','base')
        self.sha=self.git('rev-parse','HEAD')
        self.path=self.root/'ISOLITH51'/'worker'
        self.git('worktree','add','-qb','wave5.1/worker',self.path)
        self.store=self.root/'recovery'
        self.plan=self.root/'plan.json'
        self.prepare=['prepare','--plan',self.plan,'--archive',self.store,'--path',self.path]
        self.apply=['apply','--archive',self.store,'--path',self.path,'--accept-successor',self.sha]
        (self.path/'artifacts').mkdir()
        (self.path/'artifacts'/'prior.zip').write_bytes(b'unique evidence')
        (self.path/'out').mkdir()
        (self.path/'out'/'result').write_bytes(b'build log')
        (self.path/'replay.trace').write_bytes(b'replay')
        self.cli('plan','--successor',self.sha,'--output',self.plan)

    def test_retirement(self):
        self.cli(*self.prepare)
        self.cli(*self.apply,ok=False)
        self.cli(*self.apply[:-1],'0'*40,'--idle-verified',ok=False)
        journal=self.store/'journal.jsonl'
        journal.write_text(json.dumps(dict(path=str(self.path),event='begin',
                                           quarantine=str(self.root/'absent'))) + '\n')
        self.cli(*self.apply,'--idle-verified',ok=False)
        self.cli(*self.apply,'--idle-verified','--resume')
        self.assertNotIn(str(self.path.as_posix()),self.git('worktree','list','--porcelain'))
        self.assertEqual(self.git('rev-parse','wave5.1/worker'),self.sha)
        self.assertEqual((self.path/'artifacts'/'prior.zip').read_bytes(),b'unique evidence')
        self.assertEqual((self.path/'replay.trace').read_bytes(),b'replay')
        with zipfile.ZipFile(next(self.store.glob('*.zip'))) as z:
            self.assertEqual(z.read('out/result'),b'build log')
            self.assertEqual(z.read('doc').strip(),b'tracked')
        self.cli(*self.apply,'--idle-verified',ok=False)
        self.cli(*self.apply,'--idle-verified','--resume',ok=False)

    def test_rejections(self):
        self.cli(*self.prepare[:-1],self.repo,ok=False)
        self.cli(*self.prepare[:-1],self.root/'ISOLITH51'/'foreign',ok=False)
        self.cli(*self.prepare)
        slots=self.root/'ISOLITH'/'Slots'
        slots.mkdir(parents=True)
        record=slots/'S01.lease.json'
        record.write_text('{}')
        self.cli(*self.apply,'--idle-verified',ok=False)
        record.unlink()
        for option in ['untracked','doc','out/result']:
            file=self.path/option
            old=file.read_bytes() if file.exists() else None
            file.write_bytes(b'new')
            self.cli(*self.apply,'--idle-verified',ok=False)
            self.assertTrue((self.path/'.git').is_file())
            if old is None:
                file.unlink()
            else:
                file.write_bytes(old)
        self.git('worktree','lock',self.path)
        self.cli(*self.apply,'--idle-verified',ok=False)
        self.git('worktree','unlock',self.path)
        next(self.store.glob('*.zip')).write_bytes(b'corrupt')
        self.cli(*self.apply,'--idle-verified',ok=False)
        self.assertTrue((self.path/'.git').exists())

    def test_foreign_registration(self):
        data=json.loads(self.plan.read_text())
        for row in data['rows']:
            if row.get('branch'):
                row['branch']='refs/heads/another'
        self.plan.write_text(json.dumps(data))
        self.cli(*self.prepare,ok=False)
        self.assertTrue((self.path/'.git').exists())


if __name__=='__main__':
    unittest.main(verbosity=2)
