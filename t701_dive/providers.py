"""Perception and trajectory providers. No provider has access to motors."""
from __future__ import annotations
from pathlib import Path as File
from time import monotonic_ns
from urllib.request import Request, urlopen
import base64
import json
import numpy as np
from .model import (SIDES, LEGACY, FRAME, OLD_NAMES, LO, HI, Arm, State, Path, flip_row, legacy,
                    number, require, vector, transform, bounded, isaac_row)

def roundoff(x, lower, upper):
    # One float32 endpoint can lie a few ULPs outside a decimal YAML bound.
    x = number(x)
    require(lower-2e-7 <= x <= upper+2e-7, "float32 value outside profile")
    return max(lower, min(x,upper))

def policy_row(row):
    v = flip_row(row)
    return tuple(roundoff(x,a,b) for x,a,b in zip(v, LO["left"]+LO["right"]+(.027,.027),
                                                 HI["left"]+HI["right"]+(.075,.075)))

def isaac_state(seq, q, gaps, velocities=None):
    """q, velocities and gaps are side-keyed, using the original Isaac project conventions."""
    return State.now(seq, "isaac", {s: Arm(legacy(s,q[s]), legacy(s,velocities[s])
                     if velocities is not None else (0.,)*7, gap=gaps[s]) for s in SIDES})

def foundation_pose(report, world_from_optical, base_from_world, *, capture_id, calibration_id):
    require(report.get("status")=="pose_candidates" and report.get("backend")=="NVlabs/FoundationPose",
            "FoundationPose result missing or failed")
    require(capture_id and calibration_id and report.get("objects"), "capture, calibration and detections required")
    base_camera = transform(base_from_world) @ transform(world_from_optical)
    result = {}
    for name,item in report["objects"].items():
        pose = base_camera @ transform(item["optical_from_object"])
        size = vector(item["size_m"],3)
        require(min(size)>0, "nonpositive object size")
        result[name] = dict(base_from_object=pose.tolist(), size_m=size, category=item.get("category",name))
    return dict(schema="t701.scene.v1", frame="base_link", capture_id=capture_id,
                calibration_id=calibration_id, objects=result, executed=False)

def load_scene(trial, base_from_world, *, calibration_id):
    """Recorded replay only. Do not treat a filesystem modification time as a live capture."""
    p = File(trial)
    report = json.loads((p/"pose/report.json").read_text())
    with np.load(p/"capture/observation.npz",allow_pickle=False) as obs:
        return foundation_pose(report,obs["world_from_optical"],base_from_world,
                               capture_id=p.resolve().name,calibration_id=calibration_id)

def live_scene(state, *, captured_ns, max_age_s=.3, **data):
    now = monotonic_ns()
    require(0 <= (now-captured_ns)/1e9 <= number(max_age_s) and
            abs(state.stamp_ns-captured_ns)<=100_000_000, "stale or unsynchronized camera")
    scene = foundation_pose(**data)
    return dict(scene,state_seq=state.seq,captured_ns=captured_ns)

def plan_cumotion(state, planner, *, goals, objects, phase="pick_approach", via=()):
    """Pass full legacy collision scene, including held_by/obstacle data, to DirectCuMotion."""
    require(goals and set(goals)<=set(SIDES) and isinstance(objects,list), "goals and scene required")
    current = state.values(LEGACY)
    start = dict(left=current[:7], right=current[7:14])
    fixed = tuple(s for s in SIDES if s not in goals)
    end = {s:legacy(s,bounded(s,goals[s])) if s in goals else start[s] for s in SIDES}
    # Preserve Cartesian IK samples in the two-carton task, including vertical approaches.
    require(len(via) <= 49998 and all(set(point) == set(goals) for point in via),
            "intermediate waypoints must cover every moving arm")
    paths = {}
    for s in SIDES:
        interior = [legacy(s, bounded(s, point[s])) if s in goals else start[s] for point in via]
        paths[s] = np.asarray([start[s], *interior, end[s]])
    gaps = dict(zip(SIDES,current[14:]))
    answer = planner.plan_paths(phase,paths,gaps,objects,fixed_sides=fixed)
    arr = [np.asarray(answer[s]) for s in SIDES]
    require(all(a.ndim==2 and a.shape[1]==7 and 2<=len(a)<=50000 and a.dtype.kind in "fiu"
                and np.isfinite(a).all() for a in arr) and arr[0].shape==arr[1].shape, "bad planner path")
    for s,a in zip(SIDES,arr):
        require(np.max(abs(a[0]-start[s]))<1e-6 and np.max(abs(a[-1]-end[s]))<1e-5,
                "planner endpoints changed")
        if s in fixed:
            require(np.max(abs(a-start[s]))<=.000101, "fixed side moved")
    return Path("cumotion",state.seq,tuple(flip_row(tuple(l)+tuple(r)+current[14:]) for l,r in zip(*arr)))

def from_object(state, *, scene, object_name, side, object_from_tcp, client, planner, objects, world_from_base):
    """Requires separately selected grasp/pregrasp and matching SDKArmClient; never uses an object origin as a grasp."""
    require(scene["frame"]=="base_link" and scene["state_seq"]==state.seq and
            0<=(monotonic_ns()-scene["captured_ns"])/1e9<=.3, "scene no longer current")
    require(side in SIDES and client.side==side and tuple(client.names)==OLD_NAMES[side], "wrong IK profile")
    tcp = transform(world_from_base) @ transform(scene["objects"][object_name]["base_from_object"]) @ transform(object_from_tcp)
    q = client.ik(tcp[:3,3],tcp[:3,:3],seed=legacy(side,state.arms[side].q))
    return plan_cumotion(state,planner,goals={side:legacy(side,q)},objects=objects)

def to_isaac(path, state, check):
    """Validate whole candidate using caller's scene and collision guard before returning set_command payloads."""
    require(state.source=="isaac" and path.seq==state.seq, "stale or non-Isaac state")
    rows = [isaac_row(row) for row in path.rows]
    require(check([isaac_row(state.values())]+rows) is True, "Isaac path guard rejected")
    return rows

class Groot:
    """Loopback adapter for scripts/serve_gr00t_policy.py at 49f904c."""
    def __init__(self, port=18707, *, timeout=5.):
        from t701_pick import gr00t_spec as spec
        require(tuple(spec.JOINT_NAMES)==OLD_NAMES["left"]+OLD_NAMES["right"]+
                ("left_gripper_opening_m","right_gripper_opening_m"), "wrong training joint order")
        self.spec, self.port, self.timeout = spec, int(port), timeout
        meta = self.call("/health")
        self.cameras = tuple(meta.get("cameras",spec.HEAD_CAMERAS))
        require(self.cameras in (spec.HEAD_CAMERAS,spec.THREE_CAMERAS), "wrong camera layout")
        self.ready = False

    def call(self, name, body=None):
        data = None if body is None else json.dumps(body,allow_nan=False).encode()
        req = Request(f"http://127.0.0.1:{self.port}"+name,data,{"Content-Type":"application/json"})
        with urlopen(req,timeout=self.timeout) as r:
            return json.loads(r.read(1_048_576))

    def reset(self, seed):
        self.ready = False
        require(self.call("/reset",dict(seed=int(seed)))["ready"] is True, "reset failed")
        self.ready = True

    def __call__(self, state, *, images, captured_ns):
        spec = self.spec
        require(self.ready and set(images)==set(self.cameras), "reset and exact camera layout required")
        require(abs(captured_ns-state.stamp_ns)<=100_000_000 and
                0<=monotonic_ns()-captured_ns<=300_000_000, "stale image")
        encoded = {}
        for key,img in images.items():
            require(img.dtype==np.uint8 and img.shape==(spec.HEIGHT,spec.WIDTH,3), "need RGB uint8 HWC")
            encoded[key] = base64.b64encode(img.tobytes()).decode("ascii")
        payload = dict(state=state.values(LEGACY),task=spec.TASK,images=encoded)
        self.ready = False
        chunk = self.call("/action",payload)["action"]
        require(len(chunk)==spec.ACTION_HORIZON, "unexpected GR00T action horizon")
        rows = tuple(policy_row(row) for row in chunk)
        result = Path("groot",state.seq,rows[:spec.EXECUTION_HORIZON],1/spec.FPS)
        self.ready = True
        return result

class RL:
    """One-step callable or ONNX policy. Caller must supply the training observation and output contract."""
    def __init__(self, predict, encode, *, frame, dim, side, scale, mode, dt_s,
                 mean=None, std=None, reference=None):
        require(frame in (FRAME,LEGACY) and side in SIDES and mode in ("delta","absolute","offset"),
                "unknown RL convention")
        self.frame, self.side, self.mode, self.dt_s = frame, side, mode, number(dt_s)
        self.predict, self.encode, self.dim = predict, encode, dim
        self.scale = np.asarray(vector(scale))
        self.reference = np.asarray(vector(reference)) if mode=="offset" else None
        self.mean = np.zeros(dim) if mean is None else np.asarray(vector(mean,dim))
        self.std = np.ones(dim) if std is None else np.asarray(vector(std,dim))
        require(dim>0 and min(self.std)>0 and self.dt_s>0, "invalid policy metadata")

    @staticmethod
    def onnx_predict(filename):
        import onnxruntime as ort
        session = ort.InferenceSession(str(filename),providers=["CPUExecutionProvider"])
        require(len(session.get_inputs())==len(session.get_outputs())==1, "custom recurrent wrapper required")
        key = session.get_inputs()[0].name
        return lambda x: session.run(None,{key:x[None,:]})[0][0]

    def __call__(self, state, **context):
        q = np.asarray(state.values(self.frame))
        dq = {s:legacy(s,a.dq) if self.frame==LEGACY else a.dq for s,a in state.arms.items()}
        obs = vector(self.encode(q.copy(),dq,**context),self.dim)
        x = ((np.asarray(obs)-self.mean)/self.std).astype(np.float32)
        require(np.isfinite(x).all(), "non-finite normalized observation")
        action = np.asarray(vector(self.predict(x)))*self.scale
        block = slice(0,7) if self.side=="left" else slice(7,14)
        if self.mode=="delta":
            action += q[block]
        if self.mode=="offset":
            action += self.reference
        q[block] = action
        return Path("rl",state.seq,(flip_row(q) if self.frame==LEGACY else tuple(q),),self.dt_s)
