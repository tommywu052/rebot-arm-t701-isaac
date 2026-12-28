"""The only internal joint space is the 16a9ae4 SDK URDF. SI units."""
from __future__ import annotations
from dataclasses import dataclass
from time import monotonic_ns, time_ns
from numbers import Real
from types import MappingProxyType
import math
import numpy as np

SIDES = ("left", "right")
SDK = "16a9ae4a22df31aa66d6d4ca4f61279c1790728f"
OLD = "0f6c6ed090e2ebfa4c8dbd51dbf4ab2493cc0c51"
FRAME = "t701-ht/" + SDK[:8]
LEGACY = "t701-isaac/" + OLD[:8]
NAMES = {s: tuple(f"{s[0]}_joint{i}" for i in range(1, 8)) for s in SIDES}
OLD_NAMES = {s: tuple(f"A_{n}_link" for n in NAMES[s]) for s in SIDES}
MOTOR = (1, -1, -1, 1, -1, -1, 1)
FLIP = {"left": (1,)*7, "right": (-1, 1, 1, -1, 1, 1, -1)}
LO = {"left": (-3.0543, -.2793, -1.5708, -2.2689, -1.3614, -.7854, 0.),
      "right": (-1.6581, -3.4208, -1.5708, -1.0472, -1.3614, -.7854, -3.14)}
HI = {s: tuple(-x for x in LO[other]) for s, other in zip(SIDES, reversed(SIDES))}
ZERO = (0.,)*7

class Reject(ValueError):
    """Input or feedback could not be validated."""

def require(condition, why):
    if not condition:
        raise Reject(why)

def number(x):
    require(isinstance(x, Real) and not isinstance(x, (bool, np.bool_)) and
            math.isfinite(x), "expected finite number")
    return float(x)

def vector(q, n=7):
    require(isinstance(q, (list, tuple, np.ndarray)) and np.ndim(q) == 1
            and len(q) == n, f"expected flat vector[{n}]")
    return tuple(number(x) for x in q)

def signed(q, signs):
    return tuple(a*b for a, b in zip(vector(q), vector(signs)))

def legacy(side, q):
    """Involution. For q, dq, tau between the two URDFs. Never a motor transform."""
    return signed(q, FLIP[side])

def bounded(side, q):
    require(side in SIDES, "unknown side")
    q = vector(q)
    for i, (x, a, b) in enumerate(zip(q, LO[side], HI[side]), 1):
        require(a <= x <= b, f"{side} J{i} exceeds URDF limits")
    return q

def transform(T):
    a = np.asarray(T)
    require(a.shape == (4,4) and a.dtype.kind in "iuf" and np.isfinite(a).all(),
            "expected finite numeric 4x4 transform")
    r = a[:3,:3]
    require(np.allclose(a[3], [0,0,0,1], atol=1e-6, rtol=0)
            and np.allclose(r.T @ r, np.eye(3), atol=1e-4, rtol=0)
            and abs(np.linalg.det(r)-1) < 1e-4, "invalid rigid transform")
    return a.astype(float)

def chain(side, q):
    """URDF base_from_link1..7, before any gripper or TCP offset."""
    d = 1 if side == "left" else -1
    origins = [(0,d*.126,.513), (0,d*.059,0), (.00075,0,-.0649), (0,0,-.1612),
               (0,0,-(.091909 if d == 1 else .091914)), (0,0,-.1276), (0,0,0)]
    T = np.eye(4)
    out = []
    for p, axis, angle in zip(origins, [1,0,2,1,2,0,1], legacy(side,q)):
        A = np.eye(4)
        A[:3,3] = p
        j,k = (axis+1)%3, (axis+2)%3
        A[j,j] = A[k,k] = math.cos(angle)
        A[j,k], A[k,j] = -math.sin(angle), math.sin(angle)
        T = T @ A
        out.append(T)
    return out

@dataclass(frozen=True)
class Arm:
    q: tuple
    dq: tuple = ZERO
    tau: tuple | None = None
    gap: float | None = None
    motor_rad: float | None = None
    feedback: tuple = ()
    grip_feedback: dict | None = None
    def __post_init__(self):
        for field in ("q", "dq", "tau"):
            if getattr(self,field) is not None:
                object.__setattr__(self, field, vector(getattr(self,field)))
        if self.gap is not None:
            require(0 <= number(self.gap) <= .1, "opening_m out of range")
        if self.motor_rad is not None:
            number(self.motor_rad)

    def wire(self, side):
        fk = chain(side, self.q)
        return dict(names=NAMES[side], q_rad=self.q, dq_rad_s=self.dq, tau_Nm=self.tau,
                    base_from_link7=fk[-1].tolist(), link_xyz_m=[a[:3,3].tolist() for a in fk],
                    feedback=self.feedback, wrench_N_Nm=None,
                    gripper=dict(motor_rad=self.motor_rad, opening_m=self.gap, feedback=self.grip_feedback))

@dataclass(frozen=True)
class State:
    seq: int
    source: str
    arms: dict[str,Arm]
    stamp_ns: int
    utc_ns: int
    @classmethod
    def now(cls, seq, source, arms):
        require(arms and set(arms) <= set(SIDES), "no valid arm")
        for s, a in arms.items():
            bounded(s, a.q)
        return cls(seq, source, MappingProxyType(dict(arms)), monotonic_ns(), time_ns())

    def fresh(self, budget_s):
        require(0 <= (monotonic_ns()-self.stamp_ns)/1e9 <= number(budget_s), "expired observation")
        return self

    def wire(self):
        return dict(schema="t701.state.v1", frame=FRAME, base="base_link", source=self.source,
                    seq=self.seq, monotonic_ns=self.stamp_ns, utc_ns=self.utc_ns,
                    arms={s:a.wire(s) for s,a in self.arms.items()})

    def values(self, frame=FRAME):
        require(frame in (FRAME,LEGACY), "unknown frame")
        require(set(self.arms) == set(SIDES), "dual-arm observation required")
        q = [x for s in SIDES for x in (self.arms[s].q if frame==FRAME else legacy(s,self.arms[s].q))]
        gap = [self.arms[s].gap for s in SIDES]
        require(None not in gap, "measured or calibrated opening_m required")
        return tuple(q+gap)

@dataclass(frozen=True)
class Path:
    """Proposed points only. Time parametrization may be absent (cuMotion)."""
    source: str
    seq: int
    rows: tuple
    dt_s: float | None = None
    def __post_init__(self):
        require(0 < len(self.rows) <= 50000, "invalid trajectory length")
        rows = tuple(vector(row,16) for row in self.rows)
        for r in rows:
            bounded("left",r[:7])
            bounded("right",r[7:14])
            require(all(0 <= x <= .1 for x in r[14:]), "gap in metres required")
        if self.dt_s is not None:
            require(number(self.dt_s)>0, "bad sample interval")
        object.__setattr__(self, "rows", rows)

    def wire(self):
        return dict(schema="t701.path.v1", source=self.source, frame=FRAME,
                    state_seq=self.seq, dt_s=self.dt_s, rows=self.rows, executed=False)

def flip_row(row):
    v = vector(row,16)
    return legacy("left",v[:7])+legacy("right",v[7:14])+v[14:]

def isaac_row(row):
    r = flip_row(row)
    return {"left":list(r[:7]), "right":list(r[7:14]), "openings":dict(zip(SIDES,r[14:]))}

def sim_state(seq=0):
    return State.now(seq, "preview", {s:Arm((.3*d, .1*d,0,-1.2*d,0,0,1.5*d),gap=.055)
                                      for s,d in zip(SIDES,(1,-1))})
