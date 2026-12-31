"""Build a single offline page with selectable real and simulated W1 latencies."""
from pathlib import Path
from html import escape
import csv
from math import ceil, log10
from statistics import median

root = Path(__file__).resolve().parent
def read(name):
    with (root / name).open() as f:
        return list(csv.DictReader(f))

rows = read("summary.csv")
clean = {r["policy"] for r in read("cache_audit.csv") if not r["warning"] and r["reset_count"]=="12"}
assert len(clean)==len(rows) and all(r["routing"]+"-"+r["engine"] in clean for r in rows)
assert all([r[k] for k in ("sample","seed","dram_gib","requests")]==["5","7","512","3137"] for r in rows)
tt, tp = "ttft_p90_ms", "tpot_p90_ms"

def pair(row, key, unit=1):
    return tuple(float(row[p+key])/unit for p in ("","sim7_"))

def agreement(key):
    vals = [pair(r,key) for r in rows]
    signs = [(a-x)*(b-y) for i,(a,b) in enumerate(vals) for x,y in vals[:i] if x!=a and b!=y]
    wins = sum(s>0 for s in signs)
    error = median(abs(b/a-1) for a,b in vals)
    return f"两两排序一致 <b>{wins/len(signs):.1%}</b>　绝对相对误差中位数 <b>{error:.1%}</b>"

secs = max(3,ceil(log10(max(max(pair(r,tt,1000)) for r in rows))))
millis = 50*ceil(max(max(pair(r,tp)) for r in rows)/50)
def metric(r,k):
    values = pair(r,k,1000 if k==tt else 1)
    x,y = [100*(log10(v)/secs if k==tt else v/millis) for v in values]
    a,b = values
    return (f'<div class="metric"><div class="axis">'
            f'<span style="left:{min(x,y):.3f}%;width:{abs(x-y):.3f}%"></span>'
            f'<i class="sim" style="left:{y:.3f}%"></i><i class="live" style="left:{x:.3f}%"></i>'
            f'</div><div class="nums"><b>{a:.2f}</b> <em>{b:.2f}</em></div></div>')

def row_html(r):
    name = escape(r["routing"]+" × "+r["engine"])
    extra = []
    for title,key,unit in (("排队 P90（秒）","queue_p90_ms",1000),("预填 P90（秒）","prefill_p90_ms",1000),
                           ("TTFT P99（秒）","ttft_p99_ms",1000),("KV 复用率（%）","kv_reuse_pct",1),
                           ("联合达标率（%）","slo_pct",1),("排空（秒）","drain_ms",1000)):
        a,b = pair(r,key,unit)
        extra.append(f'<div>{title}<br><b>{a:.2f}</b> / <em>{b:.2f}</em></div>')
    a,b = pair(r,tt)
    attrs = dict(route=escape(r["routing"]),engine=escape(r["engine"]),ttft=a,
                 tpot=pair(r,tp)[0],err=abs(b/a-1),epoch=int(r["epoch"]))
    props = " ".join(f'data-{k}="{v}"' for k,v in attrs.items())
    return (f'<details {props}><summary class="grid"><strong><small>{int(r["rank_"+tt])}</small>'
            f'{name}</strong>{metric(r,tt)}{metric(r,tp)}</summary>'
            f'<div class="more">{"".join(extra)}</div></details>')

def options(key):
    return "".join(f'<option>{escape(v)}</option>' for v in sorted({r[key] for r in rows}))

def scale(labels):
    return '<div class="scale">'+"".join(f'<span>{l}</span>' for l in labels)+'</div>'

css = """
*{box-sizing:border-box}body{margin:0;background:#f4f6f7;color:#192d40;font:14px/1.6 system-ui,"PingFang SC",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1280px;margin:auto;padding:30px 3vw}h1{font-size:28px;letter-spacing:-.7px;margin:6px 0}p{color:#465b70;margin:6px 0}
.top{font-size:12px;letter-spacing:2px;font-weight:750;color:#166456}header{padding-bottom:14px}
nav,.legend{display:flex;align-items:center;flex-wrap:wrap;gap:12px}nav{margin:10px 0 15px}select{border:1px solid #b8c5cd;padding:7px;border-radius:6px;color:inherit;background:white;font:inherit}
.legend{margin-left:auto;gap:9px}.legend i{display:inline-block}section{border:1px solid #dce4e8;border-radius:9px;background:white}
.grid{display:grid;grid-template-columns:220px 1fr 1fr;gap:26px;align-items:center;padding:10px 20px}
.head{position:sticky;top:0;z-index:3;background:#e9f0f3;font-size:13px;border-bottom:1px solid #cdd9dc;border-radius:8px 8px 0 0}
.scale{display:flex;justify-content:space-between;margin-right:147px;font-size:11px;color:#526476;padding-top:4px}
details{border-bottom:1px solid #edf0f1}summary{list-style:none;cursor:pointer}summary::-webkit-details-marker{display:none}
summary:hover,details[open]{background:#f1f8f6}strong{font-size:13px}strong:after{content:"+";float:right;color:#768899}details[open] strong:after{content:"−"}
small{display:inline-block;width:30px;font-size:12px;font-weight:500;color:#526476}.metric{display:flex;gap:12px;align-items:center}
.axis{position:relative;flex:1;height:1px;background:#dce4e8}.axis span{position:absolute;top:-1px;height:3px;background:#abb9bf}
.axis i{position:absolute;top:50%;transform:translate(-50%,-50%)}.sim{width:12px;height:12px;border:2px solid #bf5c18;border-radius:2px;background:white}
.live{width:8px;height:8px;background:#007769;border-radius:50%}.nums{display:flex;justify-content:space-between;width:135px;text-align:right}
.nums>*{width:50%}em{font-style:normal;color:#a64710}.nums b,.more b{color:#006b60}.more{display:grid;grid-template-columns:repeat(6,1fr);gap:10px;padding:8px 20px 16px;color:#516478;font-size:13px}
footer{padding:14px 0;font-size:13px}a{color:#166456}
@media(max-width:960px){.grid{grid-template-columns:185px 1fr 1fr;gap:15px;padding:10px}.axis,.scale{display:none}.legend{margin:0}.more{grid-template-columns:repeat(3,1fr)}}
@media(max-width:660px){main{padding:14px 10px}.grid{grid-template-columns:1.35fr 1fr 1fr;gap:9px;padding:8px}strong,.head{font-size:11px}small{display:block;width:auto}.nums{width:auto;text-align:left;display:block;font-size:12px}.nums>*{display:block;width:auto}.more{grid-template-columns:repeat(2,1fr)}h1{font-size:23px}}
"""
script = """
const cards = Array.from(document.querySelectorAll('details'));
function update(){
  const get=id=>document.getElementById(id).value;
  const key=get('order'), dir=key==='err'?-1:1;
  const list=document.getElementById('rows');let shown=0;
  cards.sort((a,b)=>dir*(Number(a.dataset[key])-Number(b.dataset[key])));
  for(const card of cards){
    card.hidden=['route','engine'].some(k=>get(k)&&card.dataset[k]!==get(k));
    if(!card.hidden)shown++;
    list.append(card);
  }
  document.getElementById('count').textContent=shown+' 组';
}
document.querySelectorAll('select').forEach(s=>s.addEventListener('change',update));
update();
"""
cards = "\n".join(row_html(r) for r in rows)
page = f"""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>W1 真机与模拟对照</title><style>{css}</style>
<main><header><div class="top">W1 · 12 × TP8 · A100 80GB · 每引擎 512 GiB 主机 KV</div>
<h1>真机与模拟的延迟对照</h1>
<p>样本 5 · 调度种子 7 · 原速 15 分钟 · 预热 120 秒 · 每组 3,137 条计分请求</p>
<p>已完成 {len(rows)}/56 组，均通过缓存核查。下列统计覆盖全部已完成组，不随筛选变化。</p>
<p>TTFT P90　{agreement(tt)}<br>TPOT P90　{agreement(tp)}</p></header>
<nav><label>Traffic layer <select id="route"><option value="">全部</option>{options("routing")}</select></label>
<label>Request layer <select id="engine"><option value="">全部</option>{options("engine")}</select></label>
<label>排序 <select id="order"><option value="ttft">实测 TTFT 升序</option>
<option value="tpot">实测 TPOT 升序</option><option value="err">TTFT 绝对相对误差降序</option>
<option value="epoch">实验顺序</option></select></label><span id="count" aria-live="polite"></span>
<div class="legend"><i class="live"></i>实测 <i class="sim"></i>模拟</div></nav>
<section><div class="grid head"><div>TTFT 名次 · 策略<br>展开查看排队与缓存</div>
<div>TTFT P90 · 秒（对数轴）{scale([10**i for i in range(secs+1)])}</div>
<div>TPOT P90 · 毫秒 / token{scale(range(0,millis+1,50))}</div></div>
<div id="rows">{cards}</div></section>
<footer><p>每格先实测、后模拟，名次按所有已完成组的实测 TTFT P90 计算。绝对相对误差为模拟值与实测值之差的绝对值除以实测值。各列分位数独立计算。联合达标要求 TTFT ≤ 2 秒，TPOT ≤ 100 毫秒，单 token 只考察 TTFT。</p>
<p>该样本按模拟结果筛选。每组仅计一次完整实测，中断记录另存。结论限于本次回放。</p>
<a href="summary.csv">完整数据</a>　<a href="cache_audit.csv">缓存核查</a>　<a href="isolation.md">Isolated 逐引擎分析</a></footer></main>
<script>{script}</script></html>"""
(root / "overview.html").write_text(page, encoding="utf-8")
