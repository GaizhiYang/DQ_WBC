"""At identical initial states, compare a speed change to continuing at the initial speed.
Use low (20 ms) samples. Orient +y along initial belt travel in each episode.
"""
import numpy as np,sys
from pathlib import Path
from analyse import output
def main(root):
    lines=[];details=[]
    for m in ('G','I'):
        for src,dst in [('slow','up'),('fast','down')]:
            pre=f'4d6083a-{m}20000-28181-'
            orig=np.load(root/(pre+src)/'wave0.npz')
            sw=np.load(root/(pre+dst)/'wave0.npz')
            t0=int(orig['t'][8]);assert t0==sw['t'][8]==59
            t_end=int(orig['t'][20]);assert t_end==sw['t'][20]==151
            assert np.array_equal(orig['q0'],sw['q0']) and np.array_equal(orig['belt'],sw['belt'])
            assert np.array_equal(orig['high'][:9],sw['high'][:9])
            a=orig['low'][:t_end].astype(float);b=sw['low'][:t_end].astype(float)
            assert np.array_equal(a[:t0],b[:t0])
            def flag(z):
                f=(np.linalg.norm(z[:,:,:3]-z[:,:,3:6],axis=-1)<.15)&(np.max(z[:,:,6:8],axis=-1)>1.)
                return np.maximum.accumulate(f,axis=0)
            alert=flag(a)|flag(b)
            assert np.array_equal(orig['high'][9,:,36:45],sw['high'][9,:,36:45])
            stop=np.minimum(*[np.genfromtxt(root/'reduced'/(pre+name+'.csv.gz'),delimiter=',',names=True,
                              dtype=None,encoding='utf-8')['steps'] for name in (src,dst)])
            assert stop.min()>=16
            theta=np.sign(orig['belt'])
            diff=(b-a)*theta[None,:,None]
            # object resampling, keep paired trajectories and the 20 resets of a shape together
            rng=np.random.default_rng(11)
            weights=rng.multinomial(45,np.ones(45)/45,size=4000)/45
            for i in range(t0,t_end+1):
                for clean in (0,1):
                    j=(orig['t'][stop.clip(max=len(orig['t'])-1)]>=i)&(sw['t'][stop.clip(max=len(sw['t'])-1)]>=i)
                    if clean:j&=~alert[i-1]
                    if not j.any():continue
                    obj,ee,base=diff[i-1,:,4],diff[i-1,:,1],diff[i-1,:,10]
                    delta=np.mean(obj[j])
                    ratio=np.mean(ee[j])/delta if abs(delta)>.02 else np.nan
                    lo=hi=np.nan
                    if not clean and j.all() and abs(delta)>.02:
                        v=weights@ee.reshape(20,45).mean(0)
                        u=weights@obj.reshape(20,45).mean(0)
                        lo,hi=np.quantile(v/u,[.025,.975])
                    lines.append(dict(model=m,control=src,switched=dst,tick=i,elapsed_s=i*.02,since_s=(i-t0)*.02,no_flag=clean,n=j.sum(),
                                      delta_object_m=delta,delta_hand_m=np.mean(ee[j]),delta_base_m=np.mean(base[j]),
                                      ratio=ratio,lo=lo,hi=hi))
                    if i==120 and not clean:
                        for k in range(len(ee)):
                            details.append(dict(model=m,control=src,switched=dst,id=k,object_shift=obj[k],hand_shift=ee[k],
                                                base_shift=base[k],near_force=int(alert[i-1,k])))
    output('reaction.csv',lines)
    output('reaction_240.csv',details)
if __name__=='__main__':main(Path(sys.argv[1]))

