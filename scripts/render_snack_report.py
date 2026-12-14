"""Build a local review page from measured JSON, with videos and CSV links."""
from pathlib import Path
from html import escape
import json

ROOT = Path(__file__).resolve().parents[1]/'outputs/snack-sorting'
report = json.loads((ROOT/'validation.json').read_text())
batch = report.get('validation_batch', {})
rows = batch.get('rows', [])
def mm(value):
    return '—' if value is None else f'{value*1000:.2f}'
def text(value):
    return escape(str(value))
body = []
body.append('<h1>T701 視覺分類放盤驗證</h1>')
body.append('<p>FoundationStereo → FoundationPose → GraspGen-X / GraspMoE → SDK IK → cuMotion → PhysX</p>')
body.append('<p>頭部理想 D435i 雙目＋兩腕理想 D405 RGB-D；此為 Isaac Sim 驗證，尚未套用實機感測器標定。</p>')
body.append(f'<div class="metric">固定版本驗證：{batch.get("passed",0)} / {batch.get("declared_cases",0)} 回合通過</div>')
body.append(f'<p>全部開發與驗證嘗試：{report["passed"]} / {report["attempts"]} 通過。保留啟動、模型、規劃與中止記錄。</p>')
body.append('<p><a href="validation_cases.csv">固定版本驗證 CSV</a> · <a href="validation.csv">全部嘗試 CSV</a> · <a href="validation.json">原始 JSON</a> · <a href="environment.json">版本及權重 SHA256</a></p>')
body.append('<table><thead><tr><th>回合</th><th>物件</th><th>結果</th><th>深度 MAE mm</th><th>姿態中心誤差 mm</th><th>放置誤差 mm</th><th>抓取候選</th><th>腕部確認點數</th></tr></thead><tbody>')
for row in rows:
    body.append('<tr>'+''.join(f'<td>{text(value)}</td>' for value in [row['trial'],row['object'],row['status'],
        mm(row.get('depth_mae_m')),mm(row.get('pose_translation_error_m')),mm(row.get('placement_error_m')),
        row.get('selected_grasp_source'),row.get('wrist_pregrasp_points')])+'</tr>')
body.append('</tbody></table><h2>影片</h2>')
if (ROOT/'t701_snack_sorting_validation.mp4').exists():
    body.append('<h3>三組合併影片（含章節）</h3><video controls preload="metadata" src="t701_snack_sorting_validation.mp4"></video>')
names = list(dict.fromkeys(row['trial'] for row in rows)) or ['trial-08']
for name in names:
    video = ROOT/name/'t701_snack_sorting.mp4'
    if video.exists():
        body.append(f'<h3>{text(name)}</h3><video controls preload="metadata" src="{name}/t701_snack_sorting.mp4"></video>')
        body.append(f'<p><a href="{name}/sorting_report.json">逐回合原始報告</a></p>')
body.append('<h2>驗收範圍</h2><p>Oreo → 黃色盤；洋芋片盒 → 綠色盤。成功要求實際抬升、開爪後放置及整盒在盤緣內。影片時間是模擬時間，模型載入與推論耗時另列 JSON，不能解讀為即時運作。</p>')
body.append('<p>包裝分割使用受控藍／黃色線索；姿態使用無貼圖盒身模型並處理幾何對稱；選中的 OBB 候選由 GraspGen-X discriminator 評分。此小樣本不代表任意包裝、遮擋或實機成功率。</p>')
body.append('<details><summary>開發過程所有未通過回合</summary><ul>')
for trial in report['attempt_records']:
    if trial['status'] != 'passed':
        body.append('<li>'+text(trial['trial'])+'：'+text(trial['status'])+' — '+text(trial.get('error',''))+'</li>')
body.append('</ul></details>')
html = '<!doctype html><html lang="zh-Hant"><meta charset="utf-8"><title>T701 驗證</title><style>body{font:16px system-ui,sans-serif;max-width:1150px;margin:40px auto;padding:0 24px;background:#f7faf8;color:#182c24}h1,h2{color:#244f39}.metric{font-size:28px;background:#e2f2e6;padding:20px;border-radius:12px}a{color:#176545}table{border-collapse:collapse;width:100%;background:white}td,th{padding:12px;border-bottom:1px solid #dae2dc;text-align:left}th{background:#e8eee9}video{width:100%;max-height:85vh;background:#111;border-radius:10px}li{margin:12px 0;overflow-wrap:anywhere}details{margin:30px 0}</style><body>'+''.join(body)+'</body></html>'
(ROOT/'review.html').write_text(html, encoding='utf-8')
print(ROOT/'review.html')
