"""One proposal writer, read-only observers, explicit stale-result cancellation."""
from __future__ import annotations
from dataclasses import replace
from threading import RLock
from time import monotonic_ns, time_ns
import json
import math
import uuid
from copy import deepcopy
from .model import SIDES, LO, HI, FRAME, State, Path, bounded, require, number, sim_state

class Runtime:
    def __init__(self, state=None, *, log=None, providers=None):
        self.state = sim_state() if state is None else state
        self.preview = self.state.source=="preview"
        self.log = log
        self.providers = dict(providers or {})
        self.guard = RLock()
        self.epoch = 1
        self.writer = None
        self.running = None
        self.last = None
        self._busy = False
        self.fault = None
        self._scene = None
        self.session = uuid.uuid4().hex

    def record(self, event, **data):
        if self.log:
            self.log.write(json.dumps(dict(event=event,session=self.session,utc_ns=time_ns(),
                epoch=self.epoch,seq=self.state.seq,**data),allow_nan=False)+"\n")
            self.log.flush()

    def publish(self, state):
        with self.guard:
            require(state.source==self.state.source and state.seq>self.state.seq,"state source or order")
            self.state = state
            self._scene = None
            self.last = None
            self.record("state",state=state.wire())

    def publish_scene(self, scene):
        """Only a synchronized result produced by the local perception pipeline."""
        with self.guard:
            require(scene.get("schema")=="t701.scene.v1" and scene.get("frame")=="base_link"
                    and scene.get("state_seq")==self.state.seq and scene.get("objects")
                    and not self.fault, "invalid or superseded scene")
            self.state.fresh(.3)
            require(0 <= monotonic_ns()-scene["captured_ns"] <= 300_000_000 and
                    abs(self.state.stamp_ns-scene["captured_ns"])<=100_000_000, "expired scene")
            self.record("scene",scene=scene)
            self._scene = deepcopy(scene)

    def scene(self):
        with self.guard:
            require(self._scene is not None and not self.fault and
                    0 <= monotonic_ns()-self._scene["captured_ns"] <= 300_000_000,
                    "no current scene")
            return deepcopy(self._scene)

    def stop(self, why="cancelled"):
        with self.guard:
            self.epoch += 1
            self.writer = None
            self.running = None
            self.last = None
            self.record("CANCELLED",reason=why)
            return dict(cancelled=True,brake_requested=False,epoch=self.epoch)

    def snapshot(self):
        with self.guard:
            return dict(**self.state.wire(),epoch=self.epoch,session=self.session,
                        input_enabled=self.writer is not None, job=self.running,
                        fault=self.fault,age_ms=round((monotonic_ns()-self.state.stamp_ns)/1e6,2),
                        hardware_writes=False)

    def propose(self, name, *, budget_s=2., **kwargs):
        """Call from a worker. A stop or newer observation invalidates an outstanding result."""
        with self.guard:
            require(self.writer is None and not self._busy, "writer busy")
            require(name in self.providers and not self.fault, "provider unavailable")
            obs, epoch, token = self.state, self.epoch, uuid.uuid4().hex
            if not self.preview:
                obs.fresh(.3)
            self.record("RUNNING",name=name,job=token)
            self.running = token
            self._busy = True
            self.last = None
        try:
            path = self.providers[name](obs,**kwargs)
            with self.guard:
                require(self.running==token and self.epoch==epoch and self.state is obs,
                        "proposal superseded or cancelled")
                require(isinstance(path,Path) and path.seq==obs.seq,"bad proposal")
                if not self.preview:
                    obs.fresh(budget_s)
                self.record("PROPOSED",name=name,job=token,path=path.wire())
                self.last = path
                return path
        except BaseException as exc:
            with self.guard:
                self.record("DISCARDED" if epoch!=self.epoch else "FAILED",
                            name=name,job=token,error=str(exc))
            raise
        finally:
            with self.guard:
                self._busy = False
                if self.running==token:
                    self.running = None

    def input(self, owner, msg):
        """LV-Skydive input. Only changes the offline kinematic preview."""
        with self.guard:
            op = msg["op"]
            if op=="disable":
                return self.stop("disable")
            require(self.preview and not self.fault,"monitor only")
            require(type(msg.get("generation")) is int and msg["generation"]==self.epoch, "stale generation")
            require(not self._busy and self.writer in (None,owner), "writer busy")
            if op=="activate":
                require(type(msg["on"]) is bool, "expected boolean")
                self.writer = owner if msg["on"] else None
                self.epoch += 1
                self.last = None
                self.record("activate",active=self.writer is not None)
                return
            require(self.writer==owner and owner is not None and op=="pose","enable preview first")
            s = msg["side"]
            require(s in SIDES and msg["kind"] in ("arm","hand"),"unsupported device")
            a = self.state.arms[s]
            vals = msg["values"]
            require(isinstance(vals,list) and any(v is not None for v in vals), "empty pose")
            if msg["kind"]=="arm":
                require(len(vals)==7,"seven angles in degrees required")
                q = tuple(q if v is None else math.radians(number(v)) for v,q in zip(vals,a.q))
                changed = replace(a,q=bounded(s,q))
            else:
                require(len(vals)==1,"one gap in mm required")
                changed = replace(a,gap=number(vals[0])/1000)
            self.epoch += 1
            self.last = None
            self.publish(State.now(self.state.seq+1,"preview",{**self.state.arms,s:changed}))

    def disconnect(self, owner):
        with self.guard:
            if self.writer==owner:
                self.stop("client disconnected")

    def info(self, channels=()):
        limits = {s:[[math.degrees(x),math.degrees(y)] for x,y in zip(LO[s],HI[s])] for s in SIDES}
        return dict(mode="sim" if self.preview else "real", channels=list(channels), armLimits=limits["left"],
                    sideLimits=limits,handLimits=[[0,100]],names=["gap mm"], scale="—",depth=[0,2],
                    sides={s:"T701-HT "+s for s in SIDES}, robot="T701-HT",handUnit="mm")

    def station(self, owner, channels=(), live=()):
        with self.guard:
            devices = {}
            stale = not self.preview and monotonic_ns()-self.state.stamp_ns>300_000_000
            for s in SIDES:
                a = self.state.arms.get(s)
                def device(values):
                    ok = bool(values) and not self.fault and not stale
                    return dict(actual=values if ok else [],target=values if ok else [],
                                ready=ok and self.preview,online=ok,issue=bool(self.fault or stale),
                                address="T701-HT",status="就绪" if ok else "無有效回饋")
                devices[s] = dict(arm=device([] if a is None else list(map(math.degrees,a.q))),
                                  hand=device([] if not a or a.gap is None else [a.gap*1000]))
            return dict(generation=self.epoch,active=self.writer==owner and owner is not None,
                        phase="idle",devices=devices,cameras={c:{"live":c in live} for c in channels},
                        robot=self.snapshot())
