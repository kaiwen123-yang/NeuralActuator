"""Check the remote head and all Git object IDs without uploading any local data."""
import json, shutil, subprocess, sys
from pathlib import Path
repo='kaiwen123-yang/NeuralActuator'
root=Path(__file__).resolve().parents[1]
def run(*cmd):
    return subprocess.check_output(cmd,cwd=root,text=True).strip()
def remote_head():
    gh=shutil.which('gh.exe') or shutil.which('gh')
    if not gh:raise RuntimeError('A signed-in GitHub CLI is required.')
    for i in range(3):
        try:return run(gh,'api',f'repos/{repo}/git/ref/heads/main','--jq','.object.sha')
        except subprocess.CalledProcessError:
            if i==2:raise

def verify():
    gh=shutil.which('gh.exe') or shutil.which('gh')
    head=run('git','rev-parse','HEAD')
    assert run('git','remote','get-url','--push','origin')==f'https://github.com/{repo}.git'
    assert remote_head()==head
    data=json.loads(run(gh,'api',f'repos/{repo}/git/trees/{head}?recursive=1'))
    assert not data['truncated']
    remote={x['path']:x['sha'] for x in data['tree'] if x['type']=='blob'}
    local={line.split('\t',1)[1]:line.split()[2] for line in run('git','-c','core.quotepath=false','ls-tree','-r',head).splitlines()}
    if local!=remote:
        raise RuntimeError(set(local.items())^set(remote.items()))
    print(f'{repo} main {head} verified {len(remote)} Git blob identities')
if __name__=='__main__':verify()
