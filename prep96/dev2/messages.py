"""Offline ROS 1 payload roundtrips for five pinned .msg files; no node or bus."""
import csv,sys,hashlib,json,subprocess,importlib.metadata as md
from pathlib import Path
from rosbags.typesys import Stores,get_types_from_msg,get_typestore
import numpy as np, serial, dynamixel_sdk

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def run(src,out,wheels):
    assert sys.flags.isolated and not sys.flags.optimize
    assert subprocess.check_output(['git','-C',str(src),'rev-parse','HEAD'],text=True).strip()=='3926da3d8631fbe7d7f42ac6f6d116608a001d03'
    assert not subprocess.check_output(['git','-C',str(src),'status','--porcelain','--untracked-files=no'])
    out.mkdir(exist_ok=False)
    store=get_typestore(Stores.ROS1_NOETIC)
    prefix='soft_hand_control/msg/'
    files=sorted((src/'teleop/omx/msg').glob('*.msg'))
    assert len(files)==5
    for f in files:store.register(get_types_from_msg(f.read_text(),prefix+f.stem))
    stamp=store.types['builtin_interfaces/msg/Time']
    def roundtrip(k,*args):
        ty=prefix+k
        b=store.serialize_ros1(store.types[ty](*args),ty)
        obj=store.deserialize_ros1(b,ty)
        assert bytes(b)==bytes(store.serialize_ros1(obj,ty))
        return len(b),obj
    a=np.zeros(3,dtype=np.float32);d=np.zeros(5,dtype=np.float32)
    # Non-actuating schema fixtures only.
    checks={k:roundtrip(k,*v)[0] for k,v in [
      ('MotorPosCmd',(a,)),('MotorPosTraj',(a,a)),('FingerMeasure',(a.astype(np.int16),)),('MotorMonitor',(d,)*6)]}
    count=0
    for path in sorted((src/'data/weight').glob('*/test/*.csv')):
        with path.open() as f:
            for row in csv.DictReader(f):
                def values(s):return np.asarray([row[s+str(i)] for i in range(1,6)],dtype=np.float32)
                force=np.asarray([row['force_'+k] for k in 'xyz'],dtype=np.float32)
                t=float(row['timestamp']);ns=round(t*1e9)
                # CSV has relative time only. This time field is a synthetic serialization fixture.
                n,result=roundtrip('MotorMonitorNoLength',values('pos'),values('temp'),values('current'),
                    values('vel'),values('volts'),values('pwm'),float(row['aperture']),force,t,stamp(*divmod(ns,10**9)))
                assert np.array_equal(result.current,values('current')) and np.array_equal(result.force,force)
                assert result.stamp.sec*10**9+result.stamp.nanosec==ns
                checks['MotorMonitorNoLength']=n;count+=1
    assert count==7248
    inventory=dict(serialized_bytes=checks,messages={f.name:sha(f) for f in files},
       fixtures_OMX_rows=count,source_records='9 OMX weight test CSVs, including final row; synthetic ROS timestamp from relative time',
       wire_type='ROS1_NOETIC offline only',ros_master=False,bus_opened=False,sent_commands=0,
       python=sys.version.split()[0],packages={n:md.version(n) for n in ['dynamixel-sdk','rosbags','numpy','pyserial']},
       wheel_sha256={f.name:sha(f) for f in sorted(wheels.glob('*.whl'))})
    (out/'wire.json').write_text(json.dumps(inventory,indent=2)+'\n')
    print(checks,count)
if __name__=='__main__':run(*(Path(v).resolve() for v in sys.argv[1:]))
