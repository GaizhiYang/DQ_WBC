"""Matched kinematic comparison. Run at repo root with dqwbc active."""
import csv, sys, json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
import torch

HERE=Path(__file__).resolve().parent
HIGH=HERE.parents[2]/'DQ_high-level'
sys.path.insert(0,str(HIGH))
from tools.piper_bank_ik import solve_paths
from tools.piper_mesh import as_piper_tcp_bank,orient_tcp_x_down
from utils.conveyor import conveyor_objects
from utils.config import load_cfg
from utils.d1_piper_ik import PiperIK
from modules.hybrid_grasp import align_jaws

torch.set_num_threads(1)
bank=HIGH/'data/asset/d1_shapes'
ik=PiperIK()
objects=conveyor_objects(load_cfg(str(HIGH/'data/cfg/DQ_teacher_d1_piper_shapes.yaml'))['env']['asset']['asset_multi'])
with np.load(bank/'inputs_v2_45.npz') as b:
    v2=as_piper_tcp_bank(dict(b))
v3=np.load(bank/'inputs_v3_45_xdown.npz')
poses={}
for name,entry in objects.items():
    x, _ = orient_tcp_x_down(v2['grasp/'+name],entry)
    y=v3['grasp/'+name]
    top=(Rotation.from_quat(entry['orientation']).as_matrix()@x[:,:3,:3])[:,2,2]<=-np.cos(np.pi/6)
    assert len(x)==len(y)==30
    poses[name]=(x,y,top)

def write(name,rs):
    with (HERE/name).open('w',newline='') as f:
        fw=csv.DictWriter(f,list(rs[0]),lineterminator='\n')
        fw.writeheader()
        fw.writerows(rs)

def transform(r,p):
    t=np.tile(np.eye(4),(*r.shape[:-2],1,1))
    t[...,:3,:3]=r
    t[...,:3,3]=p
    return t

def point(t):
    flat=t.reshape(-1,4,4)
    # Grasp point only. Check position, rotation, reach and all six joint limits.
    yes=[]
    for start in range(0,len(flat),8192):
        a=torch.tensor(flat[start:start+8192],dtype=torch.float32)
        q,valid=ik.branches(a[:,:3,3],a[:,:3,:3],a.new_zeros(len(a),6))
        yes.append(valid.any(1).numpy())
    return np.concatenate(yes).reshape(t.shape[:-2])

def solve(t):
    reach=point(t)
    flat=t.reshape(-1,4,4)
    # Repeat the repository's original 6 cm pregrasp / 12 cm lift screen for each direction.
    s=solve_paths(flat,allow_flip=False)
    smooth=(np.abs(np.diff(s['q'],axis=1)).max(2)<[.59,.83]).all(1)
    path=(s['valid'] & smooth).reshape(reach.shape)
    assert not (path&~reach).any()
    return {'point':reach,'path':path}

def compare(names,obj,cmd=None):
    x,y,top=(np.stack(v) for v in zip(*(poses[k] for k in names)))
    d=obj[:,None]@np.concatenate([x,y],axis=1)
    u=d.copy()
    u[:,:,:3,:2]*=-1
    result=solve(np.concatenate([d,u],axis=1))
    if cmd is not None:
        r=torch.tensor(d[:,:,:3,:3],dtype=torch.float32)
        aligned=align_jaws(r,torch.tensor(cmd[:,None],dtype=torch.float32))
        flip=((aligned[...,0]*r[...,0]).sum(-1)<0).numpy()
    data={}
    for kind,mask in result.items():
        x0,y0,x1,y1=np.split(mask,4,axis=1)
        both2,both3=x0|x1,y0|y1
        values=dict(v2_both=both2,v2_oblique_only=both2&~top,v2_down=x0,
                    v3_both=both3,v3_down=y0,v3_up=y1)
        if cmd is not None:
            values.update(v2_cmd=np.where(flip[:,:30],x1,x0),v3_cmd=np.where(flip[:,30:],y1,y0))
        else:
            for label,val in [('down',y0),('up',y1)]:
                if kind=='path':
                    np.testing.assert_array_equal(val,v3['ik/'+label+'/'+names[0]].T)
        data[kind]=values
    return data

def grid():
    rows=[]
    for name,ent in objects.items():
        a=np.tile(np.arange(8)*np.pi/4,3)
        r=(Rotation.from_euler('z',a)*Rotation.from_quat(ent['orientation'])).as_matrix()
        p=np.zeros((24,3))
        p[:,0]=np.repeat([.42,.35,.51],8)
        p[:,2]=.40-.54+ent['height']+.002
        score=compare([name]*24,transform(r,p))
        for i in range(24):
            rows.append(dict(object=name,dx=p[i,0],yaw=int(round(np.degrees(a[i]))),
                             top_v2=poses[name][2].sum(),
                             **{k+'_'+label:int(v[i].sum()) for k,m in score.items() for label,v in m.items()}))
    write('grid.csv',rows)

def live(folder):
    meta=json.loads((folder/'summary.json').read_text())
    step=meta['checkpoint_step']
    assert step in (15000,30000) and 'hybrid_wide_v3_xdown_' in meta['run_dir']
    assert meta['settings']['envs_per_object']==meta['settings']['episodes_per_object']==60
    with (folder/'episodes.csv').open() as f:
        episodes=sorted(csv.DictReader(f),key=lambda x:int(x['env_id']))
    import gzip
    original=HERE.parent/'wide_v3_xdown_20261221'/f'w3_{step//1000}_{folder.name}.csv.gz'
    with gzip.open(original,'rt') as f:
        prior=sorted(csv.DictReader(f),key=lambda x:int(x['env_id']))
    print('matching outcomes',sum((a['object'],a['success'],a['steps'])==(b['object'],b['success'],b['steps'])
                                  for a,b in zip(episodes,prior)),len(episodes),flush=True)
    z=np.load(folder/'record.npz')
    t=np.load(folder/'traces.npz')
    mode,dist,choice=z['mode'],z['dist'],z['choice']
    assert len(t['ticks'])==len(mode)+1
    ids=np.arange(len(episodes))
    names=t['names'][ids%len(t['names'])]
    assert names.tolist()==[row['object'] for row in episodes]
    np.testing.assert_array_equal(t['g'],np.stack([poses[name][1] for name in t['names']]))
    active=np.arange(len(dist))[:,None]<np.array([int(row['steps']) for row in episodes])[None]
    lock=active&(mode==0)&(dist<.30)
    close=active&(mode!=31)&(dist<.20)&(z['grip']<0)
    rows=[]
    for phase,used in [('lock',lock),('close',close)]:
        idx=ids[used.any(0)]
        tick=used[:,idx].argmax(0)
        ix=tick,idx
        selected=choice[ix]
        hz=selected//30
        gid=selected%30
        assert ((hz==0)|z['valid'][ix]).all()
        actual=names[idx]
        source=np.stack([poses[k][1] for k in actual])
        # Invert the first reference grasp to reconstruct the full rigid set in the
        # actor's arm frame. Grasp 1 is an independent transform consistency check.
        anchor=transform(z['r'][tick,idx,hz,0],z['p'][tick,idx,hz,0])
        obj=anchor@np.linalg.inv(source[:,0])
        all_targets=obj[:,None]@source
        second=transform(z['r'][tick,idx,hz,1],z['p'][tick,idx,hz,1])
        np.testing.assert_allclose(all_targets[:,1],second,atol=2e-5)
        # All distinct grasp IDs across valid horizons. Future targets still use the same frozen arm base.
        anchors=transform(z['r'][tick,idx,:,0],z['p'][tick,idx,:,0])
        obj_all=anchors@np.linalg.inv(source[:,None,0])
        inputs=obj_all[:,:,None]@source[:,None]
        # Cross-check h=0 against the measured robot and object poses before acting.
        from utils.d1_piper_robot import load_d1_piper_spec
        actual_states=t['h'][ix]
        base=Rotation.from_quat(actual_states[:,19:23])
        offset=np.array(load_d1_piper_spec().arm_base_position)
        local_xyz=base.inv().apply(actual_states[:,3:6]-actual_states[:,16:19])-offset
        local_r=(base.inv()*Rotation.from_quat(actual_states[:,6:10])).as_matrix()
        error=np.abs(obj_all[:,0]-transform(local_r,local_xyz)).max(axis=(1,2))
        print('anchor versus simulation',np.quantile(error,[.5,.99,1]),flush=True)
        np.testing.assert_allclose(inputs[:,:,:2],transform(z['r'][ix],z['p'][ix]),atol=2e-5)
        assert np.isfinite(inputs).all()
        available=point(inputs)
        available[:,1:] &= z['valid'][ix][:,None,None]
        union=available.any(1)
        dest=all_targets[np.arange(len(source)),gid]
        dpos=np.linalg.norm(dest[:,:3,3]-z['center'][ix],axis=1)
        dang=np.degrees(Rotation.from_matrix(dest[:,:3,:3].transpose(0,2,1)@z['target_rotation'][ix]).magnitude())
        assert dpos.max()<.0601 and dang.max()<60.01
        cmd=z['cmd_r'][ix]
        scores=compare(actual,obj,cmd)
        np.testing.assert_array_equal(scores['point']['v3_down'],available[np.arange(len(source)),hz])
        correct=solve(transform(z['target_rotation'][ix],z['center'][ix]))
        for j,e in enumerate(idx):
            record=dict(phase=phase,object=actual[j],slot=episodes[e]['slot'],env_id=e,
                        success=int(episodes[e]['success']=='True'),step=tick[j],distance=dist[ix][j],
                        horizon_s=z['horizon'][ix][j],choice=gid[j],point_now=available[j,0].sum(),
                        point_anytime=union[j].sum(),chosen_anytime=int(union[j,gid[j]]),
                        pos_mm=1000*dpos[j],rot_deg=dang[j])
            for kind,options in scores.items():
                record.update({kind+'_'+key:value[j].sum() for key,value in options.items()})
                record[kind+'_chosen']=int(options['v3_down'][j,gid[j]])
                record[kind+'_corrected']=int(correct[kind][j])
                record[kind+'_either_chosen']=int(options['v3_both'][j,gid[j]])
            rows.append(record)
        print(folder.name,phase,len(idx),'point both2 cmd2 both3 cmd3 down',
              [round(scores['point'][k].sum(1).mean(),2) for k in ('v2_both','v2_cmd','v3_both','v3_cmd','v3_down')],flush=True)
    prefix='live' if step==30000 else 'early'
    write(f'{prefix}_{folder.name}.csv',rows)

if __name__=='__main__':
    if len(sys.argv)==1: grid()
    for directory in sys.argv[1:]: live(Path(directory))
