"""Independent check with the actual upstream four-axis validator run on two overlapping slices."""
import contextlib
import inspect
import io
import numpy as np
from recordings import UP, HERE, Split, config, require, sha, dump,CONFIG
from plant import make
from range_check import report,MARGIN
from train_actuator_diffsim import validate_mujoco_joint_limits as author

class Window:
    def __init__(self,m,start):
        self.m=m
        self.start=start
        self.jnt_range=m.jnt_range[start:start+4]
    def joint(self,i):
        return self.m.joint(self.start+i)

def check():
    config('fixed')
    require(sha(inspect.getsourcefile(author))==sha(UP/'train_actuator_diffsim.py'),'source')
    require(inspect.signature(author).parameters['margin'].default==MARGIN,'margin default')
    result={}
    for name in CONFIG:
        q=np.vstack([Split(name,k).Q[:,:6] for k in ('train','validation')])
        result[name]={}
        for original in (True,False):
            m=make(audit_original=original)
            per=[]
            for offset in (0,2):
                block=Window(m,offset)
                inputs=np.zeros((len(q),9))
                inputs[:,5:9]=q[:,offset:offset+4]
                try:
                    with contextlib.redirect_stdout(io.StringIO()):
                        author(block,inputs)
                    ok=True
                except ValueError as exc:
                    require('Joint limit validation failed' in str(exc),'unrelated error')
                    ok=False
                require(ok==(not original),'unexpected source outcome')
                per.append(ok)
            require(all(per)==report(q,m.jnt_range[:6])['passed'],'validator mismatch')
            result[name]['original' if original else 'offline']=dict(
                  rows=len(q),source_check_j1_j4=per[0],source_check_j3_j6=per[1])
    print(result)
    dump(HERE.parent/'reports/piper5080-r2/oracle.json',result)

if __name__=='__main__':check()
