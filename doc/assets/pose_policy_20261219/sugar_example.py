"""Two measured frames and an illustrative pose command. No policy rollout in panel 3."""
from pathlib import Path
import csv,gzip
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation as Rot
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

D=Path(__file__).resolve().parent
C=np.array([[0.,1,0],[-1,0,0],[0,0,1]])
def command(p_obj,R_obj,G,local_shift,local_deg,stand_off):
    """G uses saved raw convention. Stand-off in metres along negative approach Z."""
    grip=G[:3,:3]@C
    R=R_obj@grip@Rot.from_rotvec(np.radians(local_deg)).as_matrix()
    p=p_obj+R_obj@(G[:3,3]+grip@local_shift)
    return p,R,p-stand_off*R[:,2]

def angle(v):
    return (np.degrees(np.arctan2(v[1],v[0]))+90)%180-90
if __name__=='__main__':
    z=np.load(D/'sugar_pair.npz')
    observed=z['obs']; obj=observed[:,3:6];ee=observed[:,:3]
    R=Rot.from_quat(observed[:,6:10]).as_matrix()
    E=Rot.from_quat(z['ee_xyzw']).as_matrix()
    with gzip.open(D.parent/'shapes26_hard_20261219/episodes/offset.csv.gz','rt') as f:
        rows={int(r['env_id']):r for r in csv.DictReader(f)}
    for i,j in enumerate(z['ids']):
        row=rows[j]
        assert abs(angle(E[i,:,1])-float(row['pre_finger_deg']))<.001
        print(j,row['outcome'],'jaw angle',angle(E[i,:,1]),'TCP relative to object origin (mm)',(ee[i]-obj[i])*1000)
    G=z['G']
    # Arbitrary example offsets, not estimates of an optimal grasp.
    delta=np.array([.008,0,0])
    theta=np.array([0,0,5.])
    def target(p,Q):
        return command(p,Q,G,delta,theta,.08)
    p2,R2,pre=target(obj[1],R[1])
    print('example target jaw angle',angle(R2[:,1]),'center (mm)',(p2-obj[1])*1000)
    Q=Rot.from_euler('z',90,degrees=True).as_matrix()
    p3,R3,pre3=target(obj[1],Q@R[1])
    for a,b in [(p2,p3),(pre,pre3)]:
        np.testing.assert_allclose(Q@(a-obj[1]),b-obj[1],atol=1e-7)
    np.testing.assert_allclose(Q@R2,R3,atol=1e-7)
    np.testing.assert_allclose(np.linalg.norm(pre-p2),.08,atol=1e-7)
    font=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    def label(ax,x,y,text,size,color,weight='normal'):
        ax.text(x,y,text,ha='center',va='center',fontproperties=font,fontsize=size,
                transform=ax.transAxes,color=color,weight=weight)
    fig,axes=plt.subplots(1,3,figsize=(12,4.55))
    fig.subplots_adjust(top=.79,bottom=.16,wspace=.15,left=.03,right=.97)
    colors=['#1c547f','#bf4b30','#08765e']
    titles=['A   旧策略抓稳','B   盒子转了 90°，物体掉落','C   同一失败帧，换成明确的目标']
    ink='#243952'
    for i,ax in enumerate(axes):
        j=min(i,1)
        ax.set_xlim(-110,110);ax.set_ylim(-110,110);ax.set_aspect('equal');ax.axis('off')
        v=(z['hull']@R[j].T)[:,:2]*1000.
        xy=v[ConvexHull(v).vertices]
        ax.fill(xy[:,0],xy[:,1],color='#efe3c8',ec='#b99c64',linewidth=1.3)
        axis=R[j,:2,0]; line=np.outer([-80,80],axis)
        ax.plot(*line.T,ls='--',color='#b49a6b',lw=1.15)
        cen=((ee[j] if i<2 else p2)-obj[j])[:2]*1000.
        vec=(E[j] if i<2 else R2)[:,1]
        direction=vec[:2]/np.linalg.norm(vec[:2])
        edge=np.array([-direction[1],direction[0]])
        color=colors[i]
        line=cen+np.outer([-46,46],direction)
        ax.plot(*line.T,color=color,lw=2.8)
        for dot in line:
            ax.plot(*(dot+np.outer([-11,11],edge)).T,color=color,lw=4.5,solid_capstyle='round')
        ax.scatter(*cen,s=85,color=color,edgecolor='white',linewidth=1.8,zorder=10)
        label(ax,.5,1.13,titles[i],14,ink)
        label(ax,.5,-.01,('实测闭合轴  ' if i<2 else '示例目标轴  ')+f'{angle(vec):+.1f}°',13,color)
    label(axes[1],.5,-.18,'俯视图    浅色区域为糖盒投影，圆点为夹爪中心，彩线表示两指闭合方向，线长仅作示意。',10,'#556b7e')
    fig.savefig(D/'sugar_example.png',dpi=160)

