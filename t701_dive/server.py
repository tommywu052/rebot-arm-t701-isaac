"""Shared loopback transport and LV assets. Operations are defined by IsaacStation."""
from __future__ import annotations
import asyncio
import json
import time
from pathlib import Path
from http import HTTPStatus
from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed
from .model import require

CHANNELS = tuple(f"{s}.{v}" for s in ("scene","left","right") for v in ("color","depth"))

def lv_assets(root):
    # Adapt only a working copy in memory. Do not serve Franka meshes or application secrets.
    out = {}
    for name in ("index.html","style.css","app.js","joint-plot.js","lang.js","tactile.js","runtime.js","pi4.js"):
        body = (Path(root)/"app"/"web"/name).read_text(encoding="utf8")
        changes = {
            "index.html":[("Franka FR3 × Sharpa Wave","Seeed T701-HT · 7+1"),
                          ("双臂双手控制台","T701 雙臂監看"),("停止并释放","取消預覽"),
                          ("停止双臂运动并释放双手使能","不發送實機制動")],
            "runtime.js":[("const stationRequested = new URLSearchParams(location.search).get('station') === '1'",
                           "const stationRequested = true")],
            "app.js":[("box.checked = !localPreview && sessionStorage.getItem(id) === '1'",
                       "box.checked = true; box.disabled = true; box.parentElement.hidden = true"),
                      ("hand: '手'","hand: '夾爪'"),("hand ? 22 : 7","hand ? 1 : 7"),
                      ("const limits = info[kind + 'Limits']",
                       """panel.querySelector('.reset').hidden = true
  if (hand) panel.querySelector('.units').textContent = '開口 mm'
  const limits = hand ? info.handLimits : info.sideLimits[side]"""),
                      ("fingers[windowFinger(i)] + (en ? ' · ' : '指 · ') + info.names[i]","'開口 mm'"),
                      ("name + ' · ' + min + '° ～ ' + max + '°'", "name + ' · ' + min + ' ～ ' + max + (kind === 'hand' ? ' mm' : '°')"),
                      ("$('#toggle').disabled = !connected || homing","$('#toggle').disabled = !connected || homing || info.mode === 'real'"),
                      ("$('#mode').textContent = modes[info.mode]","$('#mode').textContent = info.mode === 'real' ? '實機唯讀' : '離線預覽'"),
                      ("$('#range').textContent = localPreview","$('#range').textContent = !info.channels.length ? '未接相機' : localPreview"),
                      ("'激活无需复位 · 暂停输入不停止已有动作'","'僅預覽與觀測，取消不發出實機制動'"),
                      ("'激活控制'","'啟用預覽'"), ("'暂停输入'","'暫停輸入'")],
            "joint-plot.js":[("[0, 5, 9, 13, 17, 22]","[0, 1]"),("hand ? labels[j]","hand ? fmt(goal[first])"),
                             ("[-30, 0, 30, 60, 90, 105]","[0, 25, 50, 75, 100]"),
                             ("hand ? -35","hand ? -5"),(" + '°'"," + (hand ? 'mm' : '°')")]
        }
        for src,dst in changes.get(name,()):
            require(src in body, "LV-Skydive source differs: "+name)
            body = body.replace(src,dst)
        if name=="style.css":
            body += "\n#home,.reset,.tac-option {display:none!important}\n"
        out["/lv/"+name] = body
    return out

def encode(v):
    return json.dumps(v,allow_nan=False,ensure_ascii=False)

class Station:
    def __init__(self, runtime, *, lv_root=None, frames=None):
        self.rt = runtime
        self.assets = {}
        if lv_root:
            self.assets.update(lv_assets(lv_root))
        self.frames = Path(frames) if frames else None
        self.channels = CHANNELS if frames else ()

    def http(self, conn, req):
        host = req.headers.get("Host","")
        if host not in (f"127.0.0.1:{conn.local_address[1]}", f"localhost:{conn.local_address[1]}"):
            return conn.respond(HTTPStatus.FORBIDDEN,"loopback only")
        path = req.path.split("?")[0]
        if path in ("/control","/video","/api"):
            if req.headers.get("Origin") not in (None,"http://"+host):
                return conn.respond(HTTPStatus.FORBIDDEN,"same origin required")
            return None
        if path not in self.assets:
            return conn.respond(HTTPStatus.NOT_FOUND,"unknown resource")
        response = conn.respond(HTTPStatus.OK,self.assets[path])
        del response.headers["Content-Type"]
        content_type = "text/javascript" if path.endswith(".js") else "text/css" if path.endswith(".css") else "text/html"
        response.headers["Content-Type"] = content_type+"; charset=utf-8"
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Frame-Options"] = "DENY"
        return response

    async def api(self, msg):
        raise NotImplementedError

    def status(self, sock):
        live = []
        for ch in self.channels:
            try:
                info = (self.frames/(ch+".jpg")).stat()
                if 0<=time.time()-info.st_mtime<1 and 4<=info.st_size<4_000_000:
                    live.append(ch)
            except OSError:
                pass
        return self.rt.station(sock,self.channels,live)

    async def control(self, sock):
        await sock.send(encode(dict(info=self.rt.info(self.channels))))
        await sock.send(encode(dict(state=self.status(sock))))
        try:
            while True:
                try:
                    payload = await asyncio.wait_for(sock.recv(),timeout=.15)
                    self.rt.input(sock,json.loads(payload))
                except asyncio.TimeoutError:
                    pass
                except (ValueError, KeyError, TypeError, OverflowError, RecursionError) as exc:
                    await sock.send(encode(dict(error=str(exc))))
                await sock.send(encode(dict(state=self.status(sock))))
        finally:
            self.rt.disconnect(sock)

    async def video(self,sock):
        async for msg in sock:
            require(msg=="next","expected next")
            await asyncio.sleep(.1 if self.frames else 1.)
            for idx,name in enumerate(self.channels):
                p = self.frames/(name+".jpg")
                try:
                    info = p.stat()
                    if not (0<=time.time()-info.st_mtime<1 and info.st_size<4_000_000):
                        continue
                    data = p.read_bytes()
                    if data.startswith(b"\xff\xd8") and data.endswith(b"\xff\xd9"):
                        await sock.send(bytes([idx])+data)
                except OSError:
                    continue
            await sock.send("end")

    async def handler(self,sock):
        try:
            path = sock.request.path.split("?")[0]
            if path=="/control":
                await self.control(sock)
            elif path=="/video":
                await self.video(sock)
            else:
                async for payload in sock:
                    try:
                        response = encode(dict(ok=True,result=await self.api(json.loads(payload))))
                    except Exception as exc:
                        response = encode(dict(ok=False,error=str(exc)))
                    await sock.send(response)
        except (ConnectionClosed,ValueError):
            pass

    def listen(self,port=18771):
        return serve(self.handler,"127.0.0.1",port,process_request=self.http,
                     max_size=65536,compression=None,close_timeout=1)
