"""Synthetic negative cases plus optional cross-checks on original non-device files."""
import unittest as ut
import os,json,struct,subprocess,sys,tempfile
from pathlib import Path
import numpy as np
from piper_offline import (omx36,SIZES,history9,validate,decode,joint6,windows,quality,pair_index,command_value)

def synthetic():
    ids=dict(boot='test',session='test',episode='test',segment='one')
    meta=dict(**ids,format='piper_h/1',model='piper_h',clock='monotonic_ns',source='test',force_kind='none',
              joint_order=['joint'+str(i) for i in range(1,7)],max_gap_ns=100,max_age_ns={k:50 for k in SIZES},
              bounds={'q_rad':[[-1]*6,[1]*6]})
    rows=[]
    for j in range(10):
        t=100*(j+1)
        r=dict(**ids,valid=True,t_ns=t,tx_id='a'+str(j),grip_tx_id='g'+str(j),wire_verified=True,
               cmd_source='host_submitted',fault_free_verified=True,tx_ns=[t-20,t-12],grip_tx_ns=[t-18,t-12],
               rx_first_ns=t-15,rx_last_ns=t-5,source_ns={k:[t-12]*n for k,n in SIZES.items()},
               **{k:[0]*n for k,n in SIZES.items()})
        r['q_rad']=[j/100]*6
        rows.append(r)
    return meta,rows

class Check(ut.TestCase):
    def setUp(self):self.m,self.r=synthetic()
    def reject(self):self.assertRaises((ValueError,KeyError),validate,self.m,self.r)
    def test_01_units(self):
        np.testing.assert_allclose(joint6(struct.pack('>6i',90000,-90000,0,0,0,0))[:2],[np.pi/2,-np.pi/2])
        self.assertAlmostEqual(decode(0x2a8,struct.pack('>ihBB',42230,0,64,0))['width_m'],.04223)
        self.assertIsNone(decode(0x2a8,struct.pack('>ihBB',42230,0,64,1))['width_m'])
    def test_02_sign_conflict(self):
        d=decode(0x252,struct.pack('>hHi',-50,65535,-20))
        self.assertEqual((d['current_u16'],d['current_i16'],d['motor_rad_s']),(65535,-1,-.05))
        self.assertNotIn('torque',d)
    def test_03_state(self):
        z=decode(0x262,struct.pack('>HhbBH',246,-3,39,164,0))
        self.assertEqual((z['overcurrent'],z['driver_C'],z['motor_C']),(True,-3,39))
        self.assertRaises(ValueError,decode,0x262,b'')
    def test_04_timestamps(self):
        x=quality([1,11,11,10,41],10)
        self.assertEqual([x[k]for k in ('backwards','same_time','gap_candidates')],[1,1,1])
    def test_05_pairs(self):
        self.assertEqual(pair_index(20,[3,21,31]),1)
        self.assertIsNone(pair_index(20,[3,21,31],21))
        self.assertIsNone(pair_index(20,[3,31],max_delay_ns=10))
    def test_06_command(self):
        c=dict(id='a',kind='arm',actual=[0]*6,result='host_submitted',frames=3,start_ns=1,submitted_ns=8)
        tx=[dict(can_id=hex(0x155+i),command_id='a',start_ns=2*i+1,end_ns=2*i+2,result='host_submitted',error='',data='00'*8) for i in range(3)]
        self.assertEqual(command_value(c,tx),[0]*6)
        for seq in (tx[:2],tx[::-1],tx+[tx[0]]):self.assertRaises(ValueError,command_value,c,seq)
        c['actual'][0]=.03
        self.assertRaises(ValueError,command_value,c,tx)
    def test_07_nine(self):
        a,b=history9(self.r,self.m)
        self.assertEqual(a['q_rad'].shape,(9,6))
        self.assertEqual(b['arm_error_rad'][-1,0],-.09)
        self.assertFalse(validate(self.m,self.r)['training_authorized'])
    def test_08_split(self):
        self.r[4]['episode']='other'
        self.assertEqual(list(windows(self.r,100)),[])
        self.reject()
    def test_09_gap(self):self.r[5]['t_ns']+=1;self.reject()
    def test_10_future(self):self.r[0]['source_ns']['motor_C'][1]=120;self.reject()
    def test_11_proxy(self):self.r[1]['cmd_source']='future_measured_joint_positions';self.reject()
    def test_12_missing(self):del self.r[0]['current_A'];self.reject()
    def test_13_nan(self):self.r[2]['q_rad'][1]=np.nan;self.reject()
    def test_14_bounds(self):self.r[1]['q_rad'][0]=2;self.reject()
    def test_15_fault(self):self.r[2]['drive_status'][1]=0xa4;self.reject()
    def test_16_stale(self):self.r[2]['source_ns']['driver_C'][1]=100;self.reject()
    def test_17_force(self):self.m['force_kind']='sensor_xyz';self.r[0]['force_N']=[0,0,0];self.reject()
    def test_18_bad_tx(self):self.r[3]['tx_ns']=[401,400];self.reject()
    def test_19_duplicate(self):self.r[3]['tx_id']='a0';self.reject()
    def test_20_invalid(self):
        self.r[4]['valid']=False
        self.assertEqual(list(windows(self.r,100)),[])
        self.reject()
    def test_21_cli(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            (p/'metadata.json').write_text(json.dumps(self.m))
            (p/'frames.jsonl').write_text('\n'.join(map(json.dumps,self.r)))
            cmd=[sys.executable,'-B',Path(__file__).with_name('piper_offline.py'),p,'--out',p/'windows.jsonl']
            r=json.loads(subprocess.check_output(cmd))
            self.assertFalse(r['ready_for_manual_review'])
            self.assertEqual(len((p/'windows.jsonl').read_text().splitlines()),2)
            self.assertNotEqual(subprocess.run(cmd,capture_output=True).returncode,0)
    @ut.skipUnless(os.environ.get('NA_CHECK_OMX'),'requires pinned original data')
    def test_22_original_features(self):
        import ast,yaml
        root=Path(os.environ['NA_CHECK_OMX'])
        cfg=yaml.safe_load((root/'configs/motor_condition.yaml').read_text())
        tree=ast.parse((root/'evaluate_actuator.py').read_text())
        functions=[f for f in tree.body if isinstance(f,ast.FunctionDef) and f.name in ('load_csv_data','build_features')]
        import pandas as pd
        scope=dict(np=np,pd=pd,os=os)
        exec(compile(ast.Module(body=functions,type_ignores=[]),'upstream','exec'),scope)
        n=0
        for path in cfg['test_datasets'].values():
            z=scope['load_csv_data'](root/path)
            for i in range(z['n_samples']):
                args=[z['goal_positions'][i],z['positions'][i],1000*z['aperture'][i],z['currents'][i],
                      z['velocities'][i],z['volts'][i],z['temps'][i],z['goal_aperture'][i]]
                np.testing.assert_array_equal(omx36(*args),scope['build_features'](*args))
                n+=1
        self.assertEqual(n,5066)
if __name__=='__main__':ut.main(verbosity=2)
