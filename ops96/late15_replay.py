from common import *
import eve15_replay as cpu
cpu.BASE=ROOT/'late15'
cpu.OUT=PUBLIC/'parallel/late-20261215'
cpu.CASES={'U2':20700,'W2':5500,'W4':6400,'S1':9800}
if __name__=='__main__':
    assert os.environ['JAX_PLATFORMS']=='cpu' and os.environ['CUDA_VISIBLE_DEVICES']==''
    if sys.argv[1:] == ['freeze']:cpu.freeze()
    else:cpu.main(sys.argv[1])
