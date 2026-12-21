"""Extract mean rewards per training step. TensorBoard tags are scaled contributions."""
from pathlib import Path
from csv import DictWriter
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

d=Path(__file__).resolve().parent
run=d.parents[2]/'DQ_high-level/DQ_teacher/d1-piper-pick-shapes45-ekf/hybrid_wide_v3_xdown_current_time_level02_shapes45_s44'
tb=EventAccumulator(str(run),size_guidance={'scalars':0}).Reload()
tags={k:'Reward components / '+k+' (mean)' for k in ('approaching','ee_orn','base_approaching','margin_shaping','lifting','pick_up','command_reward','action_rate','acc_penalty')}
tags.update(post='Hybrid grasp / post close fraction',locked='Hybrid grasp / locked fraction',total='SuccessRate / total')
x={k:{s.step:s.value for s in tb.Scalars(t)} for k,t in tags.items()}
steps=sorted(x['total'])
assert all(sorted(z)==steps for z in x.values())
with (d/'training.csv').open('w') as f:
    w=DictWriter(f,lineterminator="\n",fieldnames=['start','end',*tags])
    w.writeheader()
    for end in (2400,4800,7200,10080,15120,19920,24960,30000):
        idx=[t for t in steps if t<=end][-10:]
        assert len(idx)==10
        row=dict(start=idx[0],end=idx[-1],**{k:round(sum(values[i] for i in idx)/len(idx),7)
                                                for k,values in x.items()})
        w.writerow(row)
