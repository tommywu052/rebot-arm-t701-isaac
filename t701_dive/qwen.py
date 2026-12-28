"""Small local QwenDive tool. No shell strings, arbitrary arguments or motion endpoints."""
import json
import re
import time
from websockets.sync.client import connect

def request(op, *, port=18771):
    with connect(f"ws://127.0.0.1:{port}/api",open_timeout=.6,close_timeout=.25) as sock:
        sock.send(json.dumps({"op":op}))
        ans = json.loads(sock.recv(timeout=.7))
        if not ans["ok"]:
            raise RuntimeError(ans["error"])
        return ans["result"]

def shortcut(text, result_type, call=request):
    cleaned = re.sub(r"[\s，。！？,.!?]", "", text.lower())
    cleaned = re.sub(r"^(千跃|千躍|qwendive|skydive|助手|小云|问跃|天问|請|请|幫我|帮我)+","",cleaned)
    if not cleaned.startswith(("t701","機械手臂","机械手臂")):
        return None
    begin = time.perf_counter()
    op = re.sub("^(t701|機械手臂|机械手臂)","",cleaned)
    try:
        if op in ("雙臂取放","双臂取放","pickplace"):
            job = call("pick_place")
            if job.get("status")!="QUEUED" or not job.get("simulation_only"):
                raise ValueError("missing Isaac job receipt")
            return result_type(True, "T701 "+job["id"], "已送出 Isaac 雙臂取放，等待驗證。", 1000*(time.perf_counter()-begin))
        elif op in ("任務進度","任务进度","job"):
            job = call("job")
            speech = "Isaac 雙臂取放 " + job["status"] + " " + job.get("progress",{}).get("stage","")
        elif op in ("状态","狀態","status","讀取狀態","读取状态"):
            state = call("state")
            if state["fault"] or (state["source"]!="preview" and state["age_ms"]>300):
                speech = "T701 回饋異常或過期。"
            else:
                label = "離線預覽" if state["source"]=="preview" else "唯讀觀測"
                speech = f"T701 {label}，收到 {len(state['arms'])} 支手臂的狀態，第 {state['seq']} 筆。"
        elif op in ("物件定位","物体定位","scene"):
            scene = call("scene")
            speech = f"本輪抓取前的定位結果有 {len(scene['objects'])} 個物件。"
        elif op in ("停止","取消","stop","cancel"):
            result = call("stop")
            speech = "模擬任務狀態 " + result.get("status", "取消已送出") + "。未發出實機制動。"
        elif op in ("能力","功能","tools"):
            caps = call("capabilities")
            speech = "可執行 Isaac 雙臂取放、查詢進度與取消任務。" if "pick_place" in caps.get("tasks",[]) else "T701 可查詢狀態、取消提案。"
        else:
            speech = "不支援這個 T701 指令。"
    except Exception:
        speech = "T701 未確認請求，請檢查本機控制台。"
    return result_type(True,"T701",speech,1000*(time.perf_counter()-begin))

def interrupt():
    try:
        request("stop")
    except Exception:
        return False
    return True
