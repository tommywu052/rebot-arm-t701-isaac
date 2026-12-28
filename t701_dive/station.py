"""Both front ends dispatch to the same simulation task. Hardware and manual commands are absent."""
from __future__ import annotations

from pathlib import Path
from .isaac_task import read_json
from .model import Arm, State, require
from .runtime import Runtime
from .server import Station


class IsaacRuntime(Runtime):
    def __init__(self, jobs):
        super().__init__(State(0, "isaac", {}, 0, 0))
        self.jobs = jobs

    def start(self, source):
        receipt = self.jobs.submit(source)
        self.epoch += 1
        self.state = State(0, "isaac", {}, 0, 0)
        return receipt

    def stop(self, why="cancelled"):
        self.epoch += 1
        return self.jobs.stop()

    def input(self, owner, msg):
        require(isinstance(msg, dict), "bad request")
        if msg.get("op") == "disable":
            return self.stop()
        require(set(msg)=={"op", "generation"} and msg["op"]=="pick_place"
                and type(msg["generation"]) is int and msg["generation"]==self.epoch,
                "unsupported action or expired generation")
        return self.start("lv-skydive")

    def refresh(self):
        folder = self.jobs.folder
        if folder is None or not (folder/"feedback.json").is_file():
            return
        raw = read_json(folder/"feedback.json")["state"]
        if raw["seq"] <= self.state.seq:
            return
        arms = {s: Arm(a["q_rad"], a["dq_rad_s"], gap=a["gripper"]["opening_m"])
                for s, a in raw["arms"].items()}
        self.publish(State(raw["seq"], "isaac", arms, raw["monotonic_ns"], raw["utc_ns"]))

    def snapshot(self):
        return dict(super().snapshot(), job=self.jobs.status())

    def info(self, channels=()):
        return dict(super().info(channels), mode="sim", simulation_only=True)

    def station(self, owner, channels=(), live=()):
        self.refresh()
        frame = super().station(owner, channels, live)
        frame["job"] = frame["robot"]["job"]
        return frame


class IsaacStation(Station):
    def __init__(self, jobs, lv_root):
        super().__init__(IsaacRuntime(jobs), lv_root=lv_root, frames=jobs.root)
        self.channels = ("scene.color", "left.color", "right.color")
        self.assets["/lv/lv_task.js"] = Path(__file__).with_name("lv_task.js").read_text(encoding="utf8")
        self.assets["/"] = '<meta http-equiv="refresh" content="0;url=/lv/index.html?station=1">'
        js = self.assets["/lv/app.js"]
        js = "import {mountTask} from './lv_task.js'\n" + js
        for old, new in [
            ("function paint() {", "const taskUI = mountTask(() => socket, () => state)\nfunction paint() {\n  taskUI(state, connected)"),
            ("info.mode === 'real' ? '實機唯讀' : '離線預覽'", "'Isaac Sim · 雙盒'"),
            ("'僅預覽與觀測，取消不發出實機制動'", "'僅限 Isaac Sim · 接單後可取消，關閉頁面不會取消任務'"),
        ]:
            require(old in js, "unknown LV revision")
            js = js.replace(old,new)
        self.assets["/lv/app.js"] = js
        self.assets["/lv/index.html"] = self.assets["/lv/index.html"].replace("取消預覽", "取消模擬")
        self.assets["/lv/style.css"] += "\n#toggle{display:none!important}.actions strong{font-size:12px}"
        self.assets["/lv/style.css"] += "#feeds{grid-template-columns:1fr!important;grid-template-rows:repeat(3,1fr)!important}"

    def status(self, sock):
        self.frames = self.rt.jobs.folder or self.rt.jobs.root
        return super().status(sock)

    async def api(self, msg):
        require(isinstance(msg,dict) and set(msg)=={"op"}, "expected only op")
        op = msg["op"]
        if op == "pick_place":
            return self.rt.start("qwendive")
        if op == "job":
            return self.rt.jobs.status()
        if op == "scene":
            folder = self.rt.jobs.folder
            require(folder and (folder/"dive_scene.json").is_file(), "no planning observation")
            return dict(read_json(folder/"dive_scene.json"), planning_snapshot=True)
        if op == "state":
            self.rt.refresh()
            return self.rt.snapshot()
        if op == "stop":
            return self.rt.stop()
        if op == "capabilities":
            return dict(simulation_only=True, hardware_writes=False, preview=False,
                        tasks=["pick_place"], channels=self.channels)
        raise ValueError("only pick_place, job, scene, state, capabilities and stop are supported")
