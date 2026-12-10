"""Local event and publication-scope tests. No credentials or network in this test."""
import os, tempfile, subprocess, json, pathlib, multiprocessing as mp
from pathlib import Path
from unittest.mock import patch
import journal as j
def main():
    assert j.extract('Training: 0% | Epoch 101: Loss=0.1202 [L_arm]')==[(101,.1202)]
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp).resolve()
        q=root/'queue';q.mkdir();(q/'events.tsv').write_text('2026-01-01\tweight\tstart\n')
        (root/'offline').mkdir()
        (root/'offline/serial.sh').write_text('read x\n')
        (root/'daily').mkdir()
        sh=subprocess.Popen(['bash','offline/serial.sh',str(root)],cwd=root,stdin=subprocess.PIPE,text=True)
        recv,send=mp.Pipe(False)
        def watch():
            j.daily_on_output=lambda base,*args:send.send(args)
            j.issue=lambda *args:send.send(('unexpected publish',))
            oldprint=print
            def log(*args,**kwargs):
                if args[0]=='Attached to the active training output':send.send('ready')
            with patch('builtins.print',log):j.watch(q,sh.pid)
        proc=mp.get_context('fork').Process(target=watch)
        proc.start()
        try:
            assert recv.poll(8) and recv.recv()=='ready'
            with (q/'weight.log').open('w') as f:
                f.write('Training weight_all\nEpoch 100: Loss=3.5000 [checked]\n')
            assert recv.poll(8) and recv.recv()==('R2','weight','weight_all',100,3.5)
        finally:
            sh.communicate('done\n')
            proc.join(8)
        assert proc.exitcode==0
        exported=root/'export';exported.mkdir()
        (exported/'scores.tsv').write_text('task\tvalue\ncase\t1\n')
        assert j.check_tree(exported)==[Path('scores.tsv')]
        def reject(file,text):
            t=exported/file;t.write_text(text)
            try:j.check_tree(exported)
            except AssertionError:pass
            else:raise AssertionError('leak accepted')
            t.unlink()
        reject('weights.pkl','not a real checkpoint')
        reject('leak.json','{"source":"/home/example/file"}')
        # Test Git staging, append-only note, and isolation on a scratch repository.
        def cmd(*args):return subprocess.check_output(['git',*args],cwd=root,text=True).strip()
        cmd('init','-q','-b','main')
        cmd('config','user.name','local test');cmd('config','user.email','test@example.invalid')
        cmd('remote','add','origin','https://github.com/kaiwen123-yang/NeuralActuator.git')
        (root/'.gitignore').write_text('queue/\nexport/\n')
        cmd('add','--','.gitignore','offline');cmd('commit','-qm','initial')
        before=cmd('rev-parse','HEAD')
        calls=[]
        def fakegit(base,*args):
            if args[0]=='ls-remote':return before+'\trefs/heads/main'
            return cmd(*args)
        def local(command):
            if 'push' in command or 'fetch' in command:
                calls.append(command);return
            cmd(*command[1:])
        with patch.object(j,'KIT',root),patch.object(j,'git',fakegit),patch.object(j,'run',local),patch.object(j,'verify',lambda:None),patch.object(j,'remote_head',lambda:before):
            j.deliver('R2-fixture','Synthetic status',exported)
            assert cmd('rev-parse','HEAD^')==before
            assert len(cmd('show','--format=','--name-only').splitlines())==2
            assert calls[0][-2]==j.REMOTE
            (root/'unrelated').write_text('protected')
            try:j.deliver('refuse-dirty','not to send')
            except AssertionError:pass
            else:raise RuntimeError('dirty user workspace accepted')
            assert (root/'unrelated').read_text()=='protected'
    # Simulate a lost response after a successful push, then a concurrent remote change.
    def broken(cmd):
        if 'push' in cmd:raise subprocess.CalledProcessError(1,cmd)
    with patch.object(j,'git',return_value='new'),patch.object(j,'run',side_effect=broken) as sent,patch.object(j,'verify'),patch.object(j,'remote_head',side_effect=['old','new']):
        j.publish_commit('old','new')
        assert sum('push' in x.args[0] for x in sent.call_args_list)==1
    with patch.object(j,'remote_head',return_value='different'),patch.object(j,'run') as sent:
        try:j.publish_commit('old','new')
        except RuntimeError:pass
        else:raise AssertionError('unexpected remote revision accepted')
        assert not sent.called
    print('PASS: output wakeup, process-bound exit, file allowlist, path screening, scoped Git staging, dirty tree refusal. No network.')
if __name__=='__main__':main()
