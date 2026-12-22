"""Run the original V4 measurements in scratch space. Check alignment, timing and feedback masks."""
import sys, re, shutil, subprocess
from pathlib import Path
import numpy as np
import pandas as pd

here = Path(__file__).resolve().parent
scratch = Path(sys.argv[1]).resolve()
keys = sys.argv[2:]
assert keys[0] == "W"
source = here.parent/"assets/wide_v4_20261222/measure.py"
shutil.copy2(source, scratch/"measure.py")
subprocess.run([sys.executable,str(scratch/"measure.py"),str(scratch),*keys],check=True)
out = here/scratch.name
out.mkdir(exist_ok=True)
w = pd.read_csv(scratch/"W.csv.gz")
if scratch.name == "42201":
    print("Reproduction of earlier W episodes", w.equals(pd.read_csv(source.parent/"W.csv.gz")))
for key in keys:
    frame = pd.read_csv(scratch/(key+".csv.gz"))
    assert np.array_equal(w.object,frame.object) and np.array_equal(w.belt_vy_mps,frame.belt_vy_mps)
    with np.load(scratch/key/'trace.npz') as z:
        assert z["raw"].shape[2] == (10 if key=="W" else 15)
        dt = z["dt"][:, None]
        live = np.arange(len(dt))[:,None]<frame.steps.to_numpy()
        assert np.isfinite(z["u"][live]).all()
        if key!="W":
            vv = z['raw'][live,10:]
            assert (np.abs(vv[:,:3]).max() == 0) == (key in ('Zero','NoR'))
            assert (np.abs(vv[:,3:]).max() == 0) == (key in ('Zero','NoJ'))
        margin = z["gap"].min(axis=-1)
        for deg in (1,2,3,5,10):
            frame[f"under_{deg}_s"] = (live*(margin < deg)*dt).sum(axis=0).round(6)
        np.testing.assert_allclose(frame.under_5_s,frame.near_s,atol=1e-6)
        frame["min_gap_deg"] = np.where(live,margin,np.inf).min(axis=0)
        frame["arm_cost_s"] = (live*np.square(np.clip(1.-z["gap"]/10.,0.,1.)).sum(-1)*dt).sum(axis=0)
        frame["enter_sat"] = np.nan
        transition = live & (z['mode']!=31) & (z['next']==31)
        ids = np.flatnonzero(transition.any(0))
        t = transition.argmax(0)[ids]
        frame.loc[ids,"enter_sat"] = (np.abs(z['u'][t,ids,3:6]).max(1)>.999).astype(int)
        frame["near_enter"] = np.nan
        frame.loc[ids,"near_enter"] = (margin[t,ids]<5).astype(int)
        # Peak object tilt from the first lock through the first transition to POST.
        from scipy.spatial.transform import Rotation
        q = z["cube"][:,:,3:7]
        axis = Rotation.from_quat(q.reshape(-1,4)).as_matrix()[:,2].reshape(*q.shape[:2],3)
        tilt = np.rad2deg(np.arccos(np.clip((axis*axis[:1]).sum(2),-1.,1.)))
        lk = live & (z["mode"]==0) & (z["next"]>0) & (z["next"]<31)
        i = np.arange(len(dt))[:,None]
        window = (i>=lk.argmax(0)) & (i<=transition.argmax(0)) & lk.any(0) & transition.any(0)
        frame["tilt_peak_deg"] = np.where(window,tilt,-1.).max(axis=0)
        frame.loc[~window.any(0),"tilt_peak_deg"] = np.nan
    cfg = 20000 if key=='F20' else 25000
    for step,ids in re.findall(r'\[PhysX\].*?env_step=(\d+).*?env=\[([^\]]+)\]',(scratch/(key+'.log')).read_text()):
        for idx in map(int,ids.split(',')):
            print(key,'PhysX check',idx,int(step)-cfg,frame.steps[idx],frame.outcome[idx])
            assert int(step)-cfg>frame.steps[idx], "PhysX warning in the measured episode"
    frame["seed"] = int(scratch.name)
    frame.to_csv(out/(key+".csv.gz"),index=False,float_format='%.8g')
