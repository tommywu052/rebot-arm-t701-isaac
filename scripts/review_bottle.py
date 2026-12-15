"""Local, offline viewer for recorded Isaac trials and the paired SDK check."""
import argparse
import html
import json
import math
from pathlib import Path


def write(root):
    data=json.loads((root/'validation.json').read_text(encoding='utf8'))
    cases=json.loads((root/'ik-comparison.json').read_text())['cases']
    cases=sorted(cases,key=lambda row:row['yaw_deg'])
    def cells(values,tag='td'):
        return ''.join(f'<{tag}>{html.escape(str(s))}</{tag}>' for s in values)
    header='<tr><th>TCP 方位</th>'+cells([f"{r['yaw_deg']:+d}°" for r in cases],'th')+'</tr>'
    def band(name,field):
        marks=['<td class="yes">通過</td>' if r[field] else '<td class="no">未解</td>' for r in cases]
        return f'<tr><th>{name}</th>'+''.join(marks)+'</tr>'
    bands=header+band('原有初值・取物端點','old_endpoints')+band('新初值・全段 25 點','new_line')
    groups=[]
    rows=[]
    for r in data['trials']:
        name=r['folder']
        setup=r['fixture_for_evaluation']
        mode='同盤' if r.get('mixed') else ('隨機' if setup['random_yaw'] else '邊界')
        label=f"{mode}　{setup['yaw_deg']:+.2f}°"
        failed=r['status']!='passed'
        text=f"{name}　{r['stage']}" if failed else label
        style=' class="failure"' if failed else ''
        groups.append(f'<button{style} data-file="{html.escape(name)}/T701-Bottle.mp4">{html.escape(text)}</button>')
        for subject,item in [('水瓶',r),('Oreo',r.get('oreo',{}))]:
            if not item:
                continue
            ev=item.get('evaluation',{})
            sel=item.get('selected',{})
            def mm(key):
                return f'{ev[key]:.2f}' if key in ev else '—'
            tag='已放妥' if ev.get('passed') else ('未通過' if ev else '未驗證')
            margin=sel.get('min_joint_margin_rad')
            rows.append('<tr>'+cells([name,subject,label,tag,sel.get('source','—').upper(),
                       f"{math.degrees(margin):.2f}°" if margin else '—',
                       mm('lift_mm'),mm('slot_xy_error_mm'),mm('min_wall_clearance_mm')])+'</tr>')
    template="""<!doctype html><html lang="zh-Hant"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>T701 | 水瓶抓取與同盤驗證</title>
<link rel="icon" href="data:,">
<style>
*{box-sizing:border-box}body{margin:0;background:#101518;color:#f5f7f8;font-family:"Microsoft JhengHei",sans-serif}
main{max-width:1380px;margin:auto;padding:2vw}small{color:#ade74a;letter-spacing:2px;font-weight:700}
h1{font-size:clamp(24px,3vw,36px);margin:9px 0 26px}h2{font-size:22px;margin:32px 0 10px}
section{display:grid;gap:18px;grid-template-columns:1fr 228px}video{display:block;width:100%;aspect-ratio:16/9;background:black}
button{background:#253138;color:#eef3f6;width:100%;display:block;text-align:left;border:1px solid #36434a;font:inherit;font-size:15px;
font-weight:600;padding:11px 12px;margin-bottom:7px;cursor:pointer}button:focus,button:hover{border-color:#abe449}
button.active{background:#a8e53c;color:#18230f}.failure{color:#f7be7e}article{overflow:auto}
table{font-size:14px;border-collapse:collapse;width:100%;white-space:nowrap;font-variant-numeric:tabular-nums}
th,td{border-bottom:1px solid #374249;padding:12px 9px;text-align:center}th{background:#202b32;color:#dfe5ea}
td:first-child,th:first-child{text-align:left}.yes{color:#b3ee50;background:#1e3024}.no{color:#ffc784;background:#372722}
p{line-height:1.75;color:#c5cdd3;margin:10px 0}a{color:#b1ec55;margin-right:20px}
@media(max-width:850px){section{display:block}aside{display:grid;grid-template-columns:1fr 1fr;gap:5px;margin-top:12px}}
</style>
<main><small>ISAAC SIM　 /　 T701　 /　 GRASPGEN-X + cuMotion</small>
<h1>橫躺水瓶抓取與 Oreo 同盤驗證</h1>
<section><video controls playsinline preload="metadata" src="T701-Bottle-All.mp4"></video>
<aside><button class="active" data-file="T701-Bottle-All.mp4">播放完整成功合輯</button>BUTTONS</aside></section>
<p>水瓶採用單張頭部 RGB-D 點雲，Oreo 使用 FoundationPose。點選試次可檢視個別錄影。未通過的試次會標示最後階段，詳見試次總表。</p>
<h2>取放結果</h2>
<article><table><tr><th>試次</th><th>物件</th><th>水瓶起始角度</th><th>物理驗證</th><th>抓姿分支</th>
<th>升降最小關節餘量</th><th>抬升 mm</th><th>距落點 mm</th><th>最小側隙 mm</th></tr>ROWS</table></article>
<p>距落點為釋放後物件中心與指定落點的水平距離。最小側隙為最後一秒物件包圍盒與內壁的最小餘隙。高肘姿態允許調整籃內落點。</p>
<h2>固定取物位置的 SDK 逆運動學檢查</h2>
<article><table>BANDS</table></article>
<p>取物位置為 (320, −196, 132.5) mm，垂直行程 106 mm。舊方法檢查預抓及接觸兩端，新方法檢查含兩端的 25 個連續高度。這些是離線求解結果。實際放置須另通過規劃、實體接觸及落底驗證。</p>
<p><a href="validation.csv">試次總表</a><a href="ik-comparison.csv">IK 對照</a>
<a href="timeseries.csv">動作時序</a><a href="T701-Bottle-Data.zip">原始數據包</a></p></main>
<script>const video=document.querySelector("video");document.querySelectorAll('button').forEach(el=>el.onclick=()=>{
document.querySelector(".active").classList.remove("active");el.classList.add("active");video.src=el.dataset.file;video.play()});</script></html>"""
    content=template.replace('BUTTONS',''.join(groups)).replace('ROWS',''.join(rows)).replace('BANDS',bands)
    (root/'review.html').write_text(content,encoding='utf8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    write(parser.parse_args().root)
