"""Source data and deterministic examples for the report and viewer. Run after study.py."""
from pathlib import Path
import csv,json
import numpy as np
ROOT=Path(__file__).resolve().parent
E=ROOT/'eval'
data=np.genfromtxt(E/'pairs.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
def read(model):
    z=np.load(E/('ed992c5-%s30000-31001-natural.paths.npz'%model))
    return z['xyz'],z['t']
G,t=read('G')
I,u=read('I')
assert np.array_equal(t,u)
classes=[('仅 ITG 稳抓',0,1),('双方稳抓',1,1),('仅 GFM 稳抓',1,0),('双方失败',0,0)]
def choose():
    # Minimize the sum of normalized absolute deviations from the stratum median.
    features=np.column_stack([abs(data['belt'])]+[data[m+'_'+k] for m in 'GI' for k in
           ['qs4_10','lag10','hires20','hires_vy','pre_g']])
    selected=[]
    with (E/'examples.csv').open('w',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['outcomes','direction','n','both_measured','id','object','speed'])
        for name,g,i in classes:
            for s in [-1,1]:
                match=(data['G_held']==g)&(data['I_held']==i)&(np.sign(data['belt'])==s)
                ok=np.where(match&np.isfinite(features).all(1))[0]
                x=features[ok]
                score=abs(x-np.median(x,axis=0))/np.maximum(1e-5,np.percentile(x,75,axis=0)-np.percentile(x,25,axis=0))
                j=int(ok[np.argmin(score.sum(1))])
                selected.append(j)
                w.writerow([name,s,match.sum(),len(ok),j,data['object'][j],data['belt'][j]])
    return selected
def payload(j):
    r=data[j]
    def series(x,m):
        xyz=x[:,j,:6].copy()
        xyz=xyz[np.isfinite(xyz[:,0])]
        assert abs(t[len(xyz)-1]-r[m+'_duration'])<1.e-5
        xyz[:,[0,3]]-=x[0,j,3]
        xyz[:,[1,4]]=(xyz[:,[1,4]]-x[0,j,4])*np.sign(r['belt'])
        xyz[:,[2,5]]-=x[0,j,5]
        return dict(x=np.rint(xyz*1000).astype(int).tolist(),y=int(r[m+'_held']),end=r[m+'_outcome'],
                    close=round(float(np.nan_to_num(r[m+'_close_s'])),2))
    return dict(id=int(j),label=str(r['object']),v=round(r['belt'],4),G=series(G,'G'),I=series(I,'I'))
if __name__=='__main__':
    selected=choose()
    print(selected)
    rows=[payload(j) for j in range(len(data))]
    for small in [True,False]:
        source=(ROOT/'viewer.fragment').read_text()
        if not small:source=(ROOT/'wrapper.html').read_text().replace('@@CONTENT@@',source)
        settings=dict(t=t.round(2).tolist(),examples=selected,rows=[rows[j] for j in selected] if small else rows)
        html=source.replace('@@DATA@@',json.dumps(settings,separators=(',',':'),ensure_ascii=False))
        if small:
            import sys
            if len(sys.argv)>1:Path(sys.argv[1]).write_text(html)
        else:(ROOT/'trajectory-viewer.html').write_text(html)

