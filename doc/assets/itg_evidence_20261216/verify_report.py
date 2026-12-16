"""Independently check the report tables, command syntax, links and anchors.
Requires the original workspace for local source links. No simulation or training.
"""
from pathlib import Path
import itertools, csv, re, functools, subprocess
if not __debug__:raise ValueError('Use Python without -O')
q=Path(__file__).resolve().parent
doc=q.parents[1]
report=doc/'ITG_顶会潜力判断与方法优化方案_20261216.md'
literature=doc/'ITG_文献借鉴与创新边界_20261216.md'
a=report.read_text(encoding='utf8')
@functools.lru_cache(maxsize=None)
def rows(file):
    with (q/(file+'.csv')).open(encoding='utf8',newline='') as f:
        return list(csv.DictReader(f))
def one(file,**kw):
    r=[r for r in rows(file) if all(r[k]==str(v) for k,v in kw.items())]
    assert len(r)==1,(file,kw,len(r))
    return r[0]
def data(table):
    b=a.split('| '+table,1)[1].split('\n\n')[0].splitlines()[2:]
    assert b and all(line.startswith('|') for line in b)
    return [[s.strip() for s in line.split('|')[1:-1]] for line in b]
checks=0
def check(line,vals):
    global checks
    s=' '.join(line[1:]).replace(',','').replace('−','-')
    nums=re.findall(r'[+-]?(?:\d+(?:\.\d+)?|\.\d+)',s)
    assert len(nums)==len(vals),(line,nums,vals)
    for num,x in zip(nums,vals):
        thr=5e-7+.5*10**(-len(num.split('.')[-1])) if '.' in num else 0.5000001
        assert abs(float(num)-float(x))<=thr,(line[0],num,x,vals)
        checks+=1
def keys(r,s):
    return [float(r[y]) for y in s.split()]
M=data('同组配对')
for col,(group,model) in enumerate([('v1','I45'),('v1','C45'),('std','I30'),('std','B30'),('hard','I30'),('hard','B30')],1):
    u=one('totals',group=group,model=model,subset='all')
    h=one('totals',group=group,model=model,subset='hard8')
    check([model]+[z[col] for z in M], keys(u,'n by4.5 by5 by6 by8 S')+[float(u['success'])*100]+keys(h,'S n')+keys(u,'E8 G99'))
for k,model in [(30,'B30'),(45,'C45')]:
    u=data(str(k)+' 件 I'+str(k))
    for line,mode in zip(u,['still','cross18','cross43','away18','away43','toward43','standard']):
        g=f'speed{k}_{mode}'
        r=one('paired',group=g,subset='all')
        uv=[one('totals',group=g,model=m,subset='all') for m in ['I'+str(k),model]]
        def both(k):return [p[k] for p in uv]
        def diff(k):return (float(r[k+'_A'])-float(r[k+'_B']))*1000
        res=both('S')+[r['delta_pp']]+(both('by4.5') if k==30 else [])+both('by6')+[diff('pre_rel_mps')]
        if k==45:res.append(diff('pre_distance_m'))
        check(line,res+[diff('closure_s')])
for line,k in zip(data('组合 | 最终成功'),('II','BB','IB','BI','Iwait','Bwait')):
    r=one('transfer_totals',case=k,subset='all');h=one('transfer_totals',case=k,subset='hard8')
    check(line,[r['S'],h['S']]+keys(r,'by4.5 by6')+[100*float(r['G99'])]+keys(r,'pre_rel_mps closure_s'))
for line in data('策略 | 照常稳持'):
    r=one('trial_effects',model=line[0],subset='all',outcome='final')
    t=one('trial_effects',model=line[0],subset='all',outcome='by6')
    h=one('trial_effects',model=line[0],subset='hard8',outcome='final')
    check(line,keys(r,'original original_percent wait wait_percent delta_pp lower_pp upper_pp')+keys(t,'original wait')+keys(h,'original wait'))
for line,(flip,shift) in zip(data('新增 19 件，共 570'),[(False,0),(False,35),(True,0),(True,35),(True,40)]):
    r=one('closure_sweep',object='all',rotation=('reverse_about_jaw' if flip else 'as_saved'),shift_mm=shift)
    check(line,keys(r,'inside_at_either clear_along_close unknown objects_with_clear objects'))
for line,obj in zip(data('原候选，'),('conditioner','repellent','pudding_box','soap')):
    z=[]
    for mode,model in itertools.product(('standard','still'),('I45','C45')):
        r=one('fixture_mass',object=obj,model=model,mode=mode,variant='saved',subset='all')
        z+=keys(r,'S100 S500')
    check(line,z)
for line,variant in zip(data('评分 | 开发'),('static','fixed06','one','full','cap09','soft2','soft4','soft8','level','step','joint')):
    z=[]
    for split in ('development','fresh','hard','early'):
        r=one('calibration',split=split,wave='all',step='all',model=variant)
        z+=[t*1000 for t in keys(r,'time_mae F_mae')]
    check(line,z)
for line,split in zip(data('条件 | 转移数'),('fresh','hard','early','cross43','away43')):
    r=one('state_blend',split=split)
    check(line,[r['pairs']]+[t*1000 for t in keys(r,'hard_mae soft4_mae equal_mae state_blend_mae abs_switch_mean')])
for line,split in zip(data('回放条件 | 硬解换路径'),('fresh','hard','branch','cross43','away43')):
    t=lambda score:one('envelope',split=split,score=score,unit='shaping')
    r=t('soft4')
    check(line,[z*1.e3 for z in keys(t('hard'),'total_mae')+keys(r,'same_score_path_mae replay_score_mae mean_cancellation total_mae')+keys(t('mid4'),'total_mae')])
for line,split in zip(data('参考运动 | 硬搜索'),('keep','half','stop','native')):
    t=lambda k:float(one('branch_scores',reference=split,wave='all',subset='all',score=k)['mae'])
    r=one('branch_contrasts',reference=split,contrast='all')
    check(line,[z*1.e3 for z in [t(k) for k in ('full','one','soft2','soft4','half_weight')]+keys(r,'mean_gain q025 q975')])
for line,c in zip(data('配对和末段窗口'),('45','30','30_legacy','30_sup','30_r')):
    u=[r for r in rows('windows') if r['comparison']==c]
    assert len(u)==2
    assert u[0]['lo']==u[1]['lo'] and u[0]['hi']==u[1]['hi']
    check(line,[float(t[k])*100 for k in ('rolling','macro','hard8','other','auc_macro') for t in u])
for line,c in zip(data('配对 | 仅前者'),('v1','std','hard')):
    u=one('paired',group=c,subset='all')
    both=[one('totals',group=c,subset='all',model=u[y]) for y in ('A','B')]
    check(line,keys(u,'wins losses')+[r[k] for k in 'FCL' for r in both]+[int(u['wins'])-int(u['losses'])])
for j,line in enumerate(data('条件与策略')):
    modes=['still','cross18','cross43','away18','away43','toward43'] if j<4 else ['standard']
    u=[one('selection',group='speed30_'+m,subset='all',cutoff='0.9',model=['I30','B30','select','equal_size_random'][j%4]) for m in modes]
    check(line,[sum(float(r[k])*100 for r in u)/len(u) for k in ('by4_5','by6','final','G99')])
for line in data('物体 | 新库候选'):
    r=one('candidates',object=line[0])
    check(line,keys(r,'median_center_mm median_width_mm v1_I45_hold v1_C45_hold speed45_still_I45_hold speed45_still_C45_hold speed45_still_I45_lift speed45_still_C45_lift'))
for line,step in zip(data('25k 取样'),['4','8','12']):
    r=one('information',checkpoint='25k',step=step,lambda_ridge=10,task='Brier6dead')
    check(line,keys(r,'n base one full soft one_full_vs_one_pct'))
for line,m in zip(data('原生运动开发集'),['e_cv_p50_mm','e_cv_p90_mm']):
    check(line,[one('forecast_errors',motion='standard',wave='all',step='all',horizon_s=k)[m] for k in (.3,.6,.9,1.5,2.1,3.0,4.5)])
for line,s in zip(data('条件 | 恒为零'),('fresh','hard','early')):
    check(line,[1000*float(one('direction',threshold='0.0',split=s,model=m)['mae']) for m in ('zero','full','full_L2gain','soft4','joint')])
for key in ('B','NS','DIST'):
    assert one('recipes',group=key,seed=44)['command'] in a
assert checks==674,checks
print('Confirmed',checks,'numeric entries and the 3 primary native launcher lines')
for file in [report,literature,q/'README.md',q/'allinone.md']:
    b=file.read_text(encoding='utf8')
    assert b.count('```')%2==0 and b.splitlines().count('$$')%2==0
    for link in re.findall(r'\]\(([^)]+)\)',b):
        if link.startswith(('http://','https://','#')):continue
        target,_,anchor=link.partition('#')
        path=(file.parent/target).resolve()
        assert path.exists(),link
        if anchor.startswith('L') and anchor[1:].isdigit():
            assert len(path.read_text(encoding='utf8').splitlines())>=int(anchor[1:]),link
    for name in re.findall(r'\]\(#([^)]*)\)',b):
        assert b.count('<a id="'+name+'"></a>')==1
    shell=re.findall(r'```bash\n(.*?)```',b,re.S)
    for script in shell:
        subprocess.run(['bash','-n'],input=script,text=True,check=True)
    print(file.name,len(shell),'shell blocks OK')
    try:
        import markdown
        result=markdown.markdown(b,extensions=['fenced_code','tables'])
        print('Tables',result.count('<table>'),'images',result.count('<img '),'links',result.count('<a href='),'rendered')
        assert result.count('<table>')==len(re.findall('(?m)^\\|[-:]',b))
        assert result.count('<img ')==b.count('![')
    except ImportError:pass
