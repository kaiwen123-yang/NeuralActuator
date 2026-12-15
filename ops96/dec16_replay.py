from common import *
import eve15_replay as cpu
cpu.BASE=ROOT/'dec16am'
cpu.OUT=PUBLIC/'parallel/check-20261216'
cpu.CASES={'U2':21200,'W2':6000,'W4':6900,'S1':10200}
if __name__=='__main__':
    assert os.environ['JAX_PLATFORMS']=='cpu' and os.environ['CUDA_VISIBLE_DEVICES']==''
    if sys.argv[1:] == ['freeze']:cpu.freeze()
    else:cpu.main(sys.argv[1])
