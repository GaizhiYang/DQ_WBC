"""Check signal implementations on saved grids and actual task methods with mock poses.
Run with dqwbc Python. No simulator, environment reset or optimization.
"""
import sys,os
from pathlib import Path
import numpy as np,torch
from variants import HERE,OPTIONS,load_base,install,make_score,coefficients
from calibrate import basis
from shadow_metrics import solve
from paired import RAW,save
from utils.margin_task import InterceptionMarginMixin as M
def reference(key,rows,h,state,goals):
    if key=='GATE':
        current=goals[:,0]
        ee=state[:,None,:3]
        r=np.linalg.norm(current-ee,axis=2).min(1)
        alpha=np.minimum(1,np.maximum(0,(r-.1)/.4))
        w=np.exp((1-alpha[:,None])*np.array([[3.,2.,1.]]))
        w=w/w.sum(1)[:,None]
        forecast=np.einsum('nh,nhcd->ncd',w,goals[:,1:4])
        target=alpha[:,None,None]*current+(1-alpha[:,None,None])*forecast
        return np.linalg.norm(target-ee,axis=2).min(1)/.8
    if key=='CAP09':return solve(rows[:,:4],h[:4])
    all_terms=basis(rows,h)
    if key.startswith('SOFT'):return all_terms['h15_b'+key[-1]]
    return np.stack(list(all_terms.values()),axis=1)@np.array(coefficients()[key])
def test_kernel():
    torch.set_num_threads(1)
    torch.manual_seed(22013)
    inputs=[]
    for j in (0,1):
        with np.load(RAW/'speed45_standard'/f'shadow_{j}.npz') as z:
            inputs.append(z['cv'].reshape(-1,16))
            h=z['h']
    const=np.broadcast_to(np.linspace(0.,8.,701)[:,None],(701,16))
    x=np.random.default_rng(581).uniform(0.,8.,(2000,16))
    q=np.vstack([*inputs,x,const]).astype('float32')
    hz=torch.tensor(h)
    state=torch.randn(len(q),8)*.2
    goals=torch.randn(len(q),16,3,3)*.55
    times=torch.tensor(q)[:,:,None]+torch.as_tensor([.1,0.,.01])[None,None,:]
    stats=[]
    for name in OPTIONS:
        used=make_score(name)(name,state,times,goals,hz,None)
        gold=reference(name,q.astype(float),h.astype(float),state.numpy(),goals.numpy())
        err=np.max(abs(used.numpy()-gold))
        assert err<3e-5 and torch.isfinite(used).all(),(name,err)
        if name!='GATE':assert np.max(abs(used.numpy()[-len(const):]-const[:,0]))<3.e-5
        stats.append(dict(group=name,n=len(q),max_error_s=err))
    return stats
def test_hooks(stats):
    raw=M()
    n=7
    raw.margin_all_ids=torch.arange(n)
    raw.num_margin_tokens=0
    raw.margin_goal='position'
    raw.margin_grasp_in_object=torch.eye(4).view(1,1,4,4).expand(n,30,4,4).clone()
    raw.margin_horizons=torch.arange(16)*.3
    raw.margin_priv_intercept=torch.rand(n)
    raw.margin_intercept_max_time=8.
    raw.margin_settings={'reward':True}
    raw.margin_enabled=True
    raw.reward_options={'shapingGamma':.99}
    raw.margin_phi_prev=torch.linspace(.1,.9,n)
    raw.lifted_object=torch.tensor([0,0,1,0,1,1,0],dtype=torch.bool)
    raw.reset_buf=torch.tensor([0,0,0,1,1,0,1],dtype=torch.bool)
    state=torch.randn(n,8)*.1
    obj=torch.randn(n,16,3)*.23
    quat=torch.zeros(n,16,4);quat[:,:,3]=1.
    orig=torch.randn(n,3)*.1
    yaw=torch.zeros(n)
    model=lambda state,goals:(goals-state[:,None,:3]).norm(dim=-1)*1.3
    args=(model,state,orig,yaw,obj,quat,raw.margin_all_ids)
    times,goals=raw._margin_times(*args)
    pristine=(M._margin_times,M._margin_potential)
    base=load_base()
    for r in stats:
        key=r['group']
        try:
            install(key,base)
            t,g=raw._margin_times(*args)
            assert torch.equal(t,times) and torch.equal(g,goals)
            gold=make_score(key)(key,state,times,goals,raw.margin_horizons,model)
            phi=1.-gold.clamp(0,8)/8.;phi[raw.lifted_object]=1.
            mask=torch.tensor([2,4,5])
            assert torch.allclose(raw._margin_potential(mask),phi[mask])
            cached=raw.margin_phi_prev.clone()
            reward,new=raw._reward_margin_shaping()
            err=(reward-(.99*phi*(~raw.reset_buf)-cached)).abs().max().item()
            assert err<2.e-6 and torch.equal(new,raw.margin_phi_prev)
            assert torch.allclose(reward[raw.reset_buf],-cached[raw.reset_buf])
            r['task_hook_max_error']=err
        finally:
            M._margin_times,M._margin_potential=pristine
def gae_test():
    # Synthetic nonterminal rollout boundary plus true resets, raw units before normalization.
    rng=np.random.default_rng(80)
    T,n=24,128
    rew=rng.normal(size=(T,n))
    V=rng.normal(size=(T+1,n))
    ph=rng.uniform(0,1,size=(T+1,n))
    done=rng.uniform(size=(T,n))<.11
    gamma,lam=.99,.95
    def gae(r,v):
        d=r+gamma*(~done)*v[1:]-v[:-1]
        a=d.copy()
        for j in range(T-2,-1,-1): a[j]+=gamma*lam*(~done[j])*a[j+1]
        return a
    r2=rew+gamma*(~done)*ph[1:]-ph[:-1]
    gap=np.max(abs(gae(rew,V)-gae(r2,V-ph)))
    wrong=np.max(abs(gae(rew,V)-gae(r2,V)))
    assert gap<1.e-11 and wrong>1.e-2
    return gap,wrong
if __name__=='__main__':
    stats=test_kernel()
    test_hooks(stats)
    print('checked',[(r['group'],r['n'],round(r['max_error_s'],8)) for r in stats])
    print('GAE max difference with and without value shift',gae_test())
    out=Path(sys.argv[1]) if len(sys.argv)>1 else HERE
    save(out/'kernel_checks.csv',stats)
