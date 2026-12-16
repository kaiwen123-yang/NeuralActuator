from common import *
import eve15_replay as cpu
cpu.BASE=ROOT/'review16'
cpu.OUT=PUBLIC/'parallel/morning-20261216'
cpu.CASES={'U2':23200,'W2':8000,'W4':8900,'S1':12100}
if __name__=='__main__':
    assert os.environ['JAX_PLATFORMS']=='cpu' and os.environ['CUDA_VISIBLE_DEVICES']==''
    if sys.argv[1:] == ['freeze']:cpu.freeze()
    else:cpu.main(sys.argv[1])
