"""Build a self-contained view of examples. Open in a local browser."""
from audit import D,np,csv,json
cases=[]
for run,ckpt in [('level03','25k'),('early','10k')]:
    z=np.load(D/run/'grid_0.npz')
    for row in csv.DictReader(open(D/run/'spikes.csv')):
        i,k=int(row['env_id']),int(row['step_pre'])
        cases.append(dict(name=f"{ckpt} · {row['object']} · 环境 {i} · "+('稳持' if row['held']=='True' else '失败'),
                          data=z['m'][k-1:k+2,i].astype(float).round(7).tolist()))
cases.sort(key=lambda a: '25k · plastic_banana · 环境 184 ·' not in a['name'])
assert len(cases)==33
page='''<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>合爪前的拦截时间 · ITG 信号复核</title>
<style>
*{box-sizing:border-box}body{background:#f4f6f6;color:#142e42;font:16px/1.58 system-ui,sans-serif;margin:0}
main{max-width:1000px;padding:32px 20px;margin:auto}h1{font-size:clamp(23px,4vw,33px);margin:4px 0 8px} small,.sub{color:#496175}
section{background:white;border:1px solid #dce4e4;border-radius:14px;padding:18px;margin:18px 0}
select,button{font:inherit;max-width:100%;padding:7px;color:inherit;background:white;border:1px solid #bdced3;border-radius:7px}button{cursor:pointer}
.grid{display:grid;grid-template-columns:1.45fr 1fr 1fr;gap:14px;margin:15px 0}
select,input{display:block;width:100%}input{accent-color:#006f69}b{font-size:clamp(19px,4vw,33px);display:block;font-variant-numeric:tabular-nums}
#orig,.rust{color:#af431f}#soft,.teal{color:#006f69}svg{display:block;width:100%;font-size:14px}
p{margin:9px 0}#feedback{background:#edf5f3;padding:10px;border-radius:6px}
@media(max-width:640px){main{padding:14px 9px}.grid{grid-template-columns:1fr 1fr}.grid>*:first-child{grid-column:1/-1}section{padding:12px}svg{font-size:19px}}
</style><main><small>DQ_WBC &nbsp; / &nbsp; Level03 &nbsp; / &nbsp; 冻结策略诊断</small>
<h1>到达耗时只差 20 毫秒，为什么拦截时间会差几秒？</h1>
<p>每个点表示小车运动到该时刻时，机器人预计能提前多少秒到达。原算法取第一次从负到非负的插值时刻。若始终为负，就改用到达最后一个目标位置的估计用时。</p>
<section><label>选择案例<select id="case"></select></label>
<div class="grid"><label>给所有到达耗时加上 <strong id="bias"></strong><input aria-label="估计偏差" type="range" min="-80" max="80" value="0" step="1" id="offset"></label>
<label>状态<select id="frame"><option value="0">再前一步</option><option value="1" selected>合爪动作前</option><option value="2">动作执行后</option></select></label>
<label>网格间隔<select id="stride"><option value="4">0.30 秒</option><option value="2">0.15 秒</option><option value="1">0.075 秒</option></select></label></div>
<button id="apply">耗时减 20 ms</button> <button id="reset">偏差归零</button>
<div class="grid" aria-live="polite"><div>原方法的时间估计<b id="orig"></b></div><div>允许迟到的评分 β = 4<b id="soft"></b></div><div>最大裕度<b id="margin"></b></div></div>
<svg viewBox="0 0 820 305" role="img" aria-label="预测时域与裕度的关系" id="plot"></svg>
<div id="feedback"></div><p class="sub">迟到评分取原估计和每个网格点的“时刻 + 4 × 迟到秒数”中的最小值。它可以接受轻微错过的机会，不能当作已证实可行的抓取时刻。</p></section>
<p>取自两个检查点各 1,020 个回合，训练种子同为 44。仅展示首次合爪且尚未举升、未终止、原塑形值绝对值超过 0.2 的 33 个案例。主动筛选了极端样本，不能用这个列表推断总体发生率。</p>
<p class="sub">仅在记录的网格上调整到达耗时，未改变控制动作。显示的稳持或失败是原始仿真结果。毫秒偏差为人为敏感性测试。</p>
<script>
const cases=DATA, el=id=>document.getElementById(id);
cases.forEach((s,i)=>el('case').add(new Option(s.name,i)));
function draw(){
 const b=+el('offset').value, step=+el('stride').value;
 const raw=cases[+el('case').value].data[+el('frame').value].filter((_,i)=>i%step===0);
 const h=raw.map((_,i)=>i*.075*step), m=raw.map((v,i)=>h[i]-Math.max(0,Math.min(8,h[i]-v+b/1000)));
 let j=m.findIndex(v=>v>=0),t=j<0?4.5-m.at(-1):j===0?0:h[j-1]-m[j-1]*(h[j]-h[j-1])/(m[j]-m[j-1]);
 let soft=Math.min(t,...m.map((s,i)=>h[i]+4*Math.max(0,-s)));
 el('orig').textContent=t.toFixed(3)+' s';el('soft').textContent=soft.toFixed(3)+' s';
 el('margin').textContent=(1000*Math.max(...m)).toFixed(1)+' ms'; el('bias').textContent=b+' ms';
 const lo=Math.min(-.08,...m)*1.13,hi=Math.max(.08,...m)*1.14,x=v=>78+v/4.5*710,y=v=>225-(v-lo)/(hi-lo)*188;
 let g='<g fill="#526877"><text x="12" y="19">裕度（秒）</text><text x="402" y="292" text-anchor="middle">向前外推时长（秒）</text>';
 [lo,0,hi].forEach(a=>g+='<line x1="78" x2="788" y1="'+y(a)+'" y2="'+y(a)+'" stroke="'+(a==0?'#182e44':'#dce4e4')+'"/><text x="65" y="'+(y(a)+5)+'" text-anchor="end">'+a.toFixed(2)+'</text>');
 for(let i=0;i<=5;i++)g+='<text x="'+x(i*.9)+'" y="255" text-anchor="middle">'+(.9*i).toFixed(1)+'</text>';
 g+='</g><polyline fill="none" stroke="#1b6995" stroke-width="2.7" points="'+m.map((s,i)=>x(h[i])+','+y(s)).join(' ')+'"/>';
 m.forEach((s,i)=>g+='<circle r="4" cx="'+x(h[i])+'" cy="'+y(s)+'" fill="'+(s>=0?'#00786a':'#b64620')+'"><title>'+h[i].toFixed(3)+' s · '+(1000*s).toFixed(1)+' ms</title></circle>');
 if(j>=0)g+='<circle r="7" cx="'+x(t)+'" cy="'+y(0)+'" stroke="#172b44" fill="white" stroke-width="3"/>';
 el('plot').innerHTML=g;el('feedback').textContent=(j<0?'所有采样时刻都来不及，触发 4.5 秒边界回退。':'空心圆是首次估计可行的时刻。')+'橙点表示晚到，绿点表示不晚于目标。';
}
document.querySelectorAll('input,select').forEach(a=>a.oninput=draw);
el('apply').onclick=()=>{el('offset').value=-20;draw()}; el('reset').onclick=()=>{el('offset').value=0;draw()};draw();
</script></main></html>'''
(D/'explore.html').write_text(page.replace('=DATA,','='+json.dumps(cases,ensure_ascii=False)+','))
