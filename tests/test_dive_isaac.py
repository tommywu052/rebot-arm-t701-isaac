"""CPU contract tests. No test in this file is evidence of a successful physical trial."""
import asyncio
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from t701_dive.isaac_task import IsaacCuMotion, IsaacTask, PHASES, TARGETS, write_json, read_json
from t701_dive.jobs import Jobs, Settings
from t701_dive.model import OLD_NAMES, Reject, SIDES
from t701_dive.station import IsaacRuntime
from t701_dive.validation import evaluate
from t701_pick.snack_plan import build_sort_plan
from t701_pick.task import TOOL_DOWN


class BridgeTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.jobs = Jobs(self.root,Settings())
        self.rt = IsaacRuntime(self.jobs)

    async def test_two_entry_points_and_no_retry(self):
        with patch.object(Settings,"missing",return_value=["no GPU"]):
            q = self.rt.start("qwendive")
            with self.assertRaises(Reject):
                self.rt.input(None, dict(op="pick_place",generation=self.rt.epoch))
            await self.jobs.task
            self.assertEqual(self.jobs.job["status"], "BLOCKED")
            self.assertIs(self.jobs.job["simulation_started"], False)
            lv = self.rt.input(None, dict(op="pick_place",generation=self.rt.epoch))
            self.assertNotEqual(lv["id"], q["id"])
            await self.jobs.task
            self.assertEqual(self.jobs.job["source"],"lv-skydive")
            self.assertEqual(self.jobs.job["status"],"BLOCKED")
            self.assertTrue((self.root/q["id"]/"job.json").exists())

    async def test_cancel_before_launch(self):
        self.rt.start("qwendive")
        self.rt.stop()
        await self.jobs.task
        self.assertEqual(self.jobs.job["status"],"CANCELLED")
        self.assertIs(self.jobs.job["simulation_started"],False)

    async def test_no_joint_input(self):
        for op in ("activate","pose","home","set_brake","set_reset_zero"):
            with self.assertRaises(Reject):
                self.rt.input(None,dict(op=op,generation=self.rt.epoch))
        self.assertEqual(self.jobs.job["status"],"IDLE")

    async def test_stale_generation(self):
        with self.assertRaises(Reject):
            self.rt.input(None,dict(op="pick_place",generation=0))
        self.assertIsNone(self.jobs.task)

    async def test_empty_success_exit_is_failure(self):
        async def exited(*args):
            return
        with patch.object(Settings,"missing",return_value=[]),patch.object(self.jobs,"child",exited):
            self.rt.start("qwendive")
            await self.jobs.task
        self.assertEqual(self.jobs.job["status"],"FAILED")

    async def test_commands_fixed(self):
        cmd = self.jobs.settings.commands(self.root,"lv-skydive")[-1][1]
        self.assertEqual(cmd[cmd.index("--dive-source")+1],"lv-skydive")
        self.assertIn("--headless",cmd)
        self.assertEqual(Path(cmd[2]).name,"run_snack_sorting.py")


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.d = IsaacTask(self.root, "qwendive", self.root.name)
        self.pose = dict(status="pose_candidates",backend="NVlabs/FoundationPose",objects={})
        self.positions = {}
        for name,side in TARGETS.items():
            p = np.eye(4)
            p[:3,3] = [.28,.21 if side=="left" else -.21,.12]
            self.positions[side] = p
            self.pose["objects"][name] = dict(optical_from_object=p.tolist(),size_m=[.09,.0374,.032])

    def test_assignment_reversed(self):
        self.pose["objects"]["chips"]["optical_from_object"][1][3] = .21
        with self.assertRaises(Reject):
            self.d.perceive(self.pose,np.eye(4))

    def test_cancel_mid_phase(self):
        (self.root/"cancel").touch()
        with self.assertRaises(InterruptedError):
            self.d.command({})

    def test_hardware_disallowed(self):
        arm = SimpleNamespace(metadata=dict(backend="t701_sdk_wsl", hardware_initialized=True))
        with self.assertRaises(Reject):
            self.d.setup(dict(left=arm), None, None, None)

    def test_eight_phases_keep_original_isaac_coordinates(self):
        # Exercise the real two-carton path builder with isolated IK and planner test doubles.
        class Arm:
            def fk(self,q):
                t = np.eye(4)
                t[:3,3] = q[:3]
                return t
            def ik(self,p,r,seed):
                return np.r_[p, -.8, .05, -.02, 1.5]
            def request(self,op,**kw):
                if op!="mesh_collision" or len(kw["states"])<2:
                    raise AssertionError()
                return {"safe":True}
        arms={s:Arm() for s in SIDES}
        initial={s:arms[s].ik([.2,.15 if s=="left" else -.15,.3],None,None) for s in SIDES}
        targets={s:np.array([.30,.36 if s=="left" else -.36,.124]) for s in SIDES}
        robot=SimpleNamespace(dof_names=OLD_NAMES["left"]+OLD_NAMES["right"]+
            ("A_l_gripperA","A_l_gripperB","A_r_gripperA","A_r_gripperB"))
        for s in SIDES:
            arms[s].metadata=dict(backend="t701_sdk_wsl",hardware_initialized=False,mesh_validation=True)
            arms[s].names=OLD_NAMES[s]
        self.d.setup(arms,robot,dict(left=range(7),right=range(7,14)),dict(left=[14,15],right=[16,17]))
        objects=self.d.perceive(self.pose,np.eye(4))
        poses={s:np.array(objects[name]["base_from_object"]) for name,s in TARGETS.items()}
        tcp={s:p.copy() for s,p in poses.items()}
        for p in tcp.values():
            p[:3,:3]=TOOL_DOWN
        calls = []
        def native(phase,paths,gaps,obs,*,fixed_sides):
            self.assertEqual(fixed_sides, ())
            self.assertEqual(len(paths["left"]),2 if phase in ("approach","transfer","retreat") else 25)
            self.assertEqual(len(paths["left"]),len(paths["right"]))
            self.assertEqual([item["held_by"] for item in obs],
                             list(SIDES) if phase in ("lift","transfer","lower","release") else [None,None])
            calls.append(phase)
            return paths
        planner=IsaacCuMotion(SimpleNamespace(plan_paths=native))
        segments=build_sort_plan(arms,initial,tcp,poses,targets,planner,{},[])
        self.assertEqual(tuple(calls),PHASES)
        for step,segment in enumerate(segments,1):
            self.d.begin(segment.phase)
            for alpha in (0,.4,1):
                old=segment.state(alpha)
                command=self.d.command(old)
                self.assertEqual(command,old)
            self.d.observe(step,command,command["openings"],dict.fromkeys(SIDES,[0]*7),lambda:())
        self.assertEqual(tuple(self.d.info["phases"]),PHASES)
        self.assertEqual(self.d.info["commands"],24)
        packet=read_json(self.root/"feedback.json")
        self.assertAlmostEqual(packet["state"]["arms"]["right"]["q_rad"][6],-1.5)

    def fixture(self):
        (self.root/"pose").mkdir()
        write_json(self.root/"pose/report.json",self.pose)
        objects=self.d.perceive(self.pose,np.eye(4))
        calls = [dict(id=p+":0",success=True,joint_corridor_checked=True) for p in PHASES]
        plans = [dict(phase=p,pipeline="cumotion",success=True,mesh_samples=10,
                      plans=[dict(error_code=1,native=c)]) for p,c in zip(PHASES,calls)]
        write_json(self.root/"direct_plans.json",plans)
        self.d.plans([SimpleNamespace(phase=p) for p in PHASES],SimpleNamespace(plans=plans,
                     metadata=dict(backend="cumotion_direct_in_process",native_version="1.1.0")))
        self.d.info["offline_sdk_verified"]=True
        self.d.info["commands"]=100
        for i,phase in enumerate(PHASES):
            self.d.begin(phase)
            self.d.observe(i,dict.fromkeys(SIDES,[0.]*7),dict.fromkeys(SIDES,.05),
                           dict.fromkeys(SIDES,[0.]*7),lambda:())
        self.d.lift(dict.fromkeys(SIDES,.2))
        self.d.stage("evaluated")
        report=dict(status="passed",seed=42,yaw_degrees=[1,2],dive=self.d.info,objects={},
                    planning=dict(native_calls=8,successful_native_calls=8),runtime_mesh_checks=8,
                    wrist_pregrasp_observations={s:dict(points_on_expected_object=30) for s in SIDES})
        for name,s in TARGETS.items():
            pos=[.3,.36 if s=="left" else -.36,.124]
            report["objects"][name]=dict(arm=s,target_plate=s,world_from_object=objects[name]["base_from_object"],
                                         final_position_m=pos,target_position_m=pos,placement_error_m=0.,
                                         lifted=True,placed=True,inside_plate=True)
        (self.root/"cumotion_native_calls.jsonl").write_text(
            "".join(json.dumps(c)+"\n" for c in calls))
        (self.root/"capture").mkdir()
        np.savez(self.root/"capture/observation.npz",world_from_optical=np.eye(4))
        np.savez(self.root/"joint_targets.npz",trace=np.zeros((100,19)))
        (self.root/"t701_snack_sorting.mp4").write_bytes(b"testftypfixture")
        write_json(self.root/"sorting_report.json", report)
        return report

    def test_validator_checks_both_arms(self):
        r=self.fixture()
        self.assertEqual(evaluate(self.root,"qwendive",42,(1,2))["placed"],2)
        r["objects"]["chips"]["inside_plate"]=False
        write_json(self.root/"sorting_report.json",r)
        with self.assertRaises(Reject):
            evaluate(self.root,"qwendive",42,(1,2))

    def test_no_cross_run_reuse(self):
        self.fixture()
        with self.assertRaises(Reject):
            evaluate(self.root,"lv-skydive",42,(1,2))

    def test_missing_mesh_evidence(self):
        r=self.fixture()
        r["runtime_mesh_checks"]=0
        write_json(self.root/"sorting_report.json",r)
        with self.assertRaises(Reject):
            evaluate(self.root,"qwendive",42,(1,2))

    def test_missing_fp(self):
        self.fixture()
        (self.root/"pose/report.json").unlink()
        with self.assertRaises(FileNotFoundError):
            evaluate(self.root,"qwendive",42,(1,2))

    def test_changed_calibration(self):
        self.fixture()
        transform = np.eye(4)
        transform[0,3] = .1
        np.savez(self.root/"capture/observation.npz",world_from_optical=transform)
        with self.assertRaises(AssertionError):
            evaluate(self.root,"qwendive",42,(1,2))

    def test_wrong_solver_phase(self):
        self.fixture()
        log = self.root/"cumotion_native_calls.jsonl"
        log.write_text(log.read_text().replace("approach:0","lift:0"))
        with self.assertRaises(Reject):
            evaluate(self.root,"qwendive",42,(1,2))

    def test_missing_commands(self):
        self.fixture()
        np.savez(self.root/"joint_targets.npz",trace=np.zeros((99,19)))
        with self.assertRaises(Reject):
            evaluate(self.root,"qwendive",42,(1,2))

    def test_moving_planner_endpoint(self):
        def drift(phase,paths,gaps,obs,*,fixed_sides):
            paths["right"][-1,1] += .01
            return paths
        planner = IsaacCuMotion(SimpleNamespace(plan_paths=drift))
        with self.assertRaisesRegex(Reject, "endpoints"):
            planner.plan_paths("approach", {s:np.zeros((2,7)) for s in SIDES},
                               dict.fromkeys(SIDES, .075), [])
