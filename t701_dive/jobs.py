"""Simulation-only task supervisor. One process tree and one evidence directory per request."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path
import os
import shutil
import subprocess
import sys
import time
import uuid

from .isaac_task import write_json, read_json
from .model import require
from .validation import evaluate

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_KIT = Path("C:/Nvidia/isaac-sim-standalone-6.0.1-windows-x86_64")
FINAL = {"PASSED", "FAILED", "BLOCKED", "CANCELLED"}


@dataclass(frozen=True)
class Settings:
    kit: Path = DEFAULT_KIT
    seed: int = 20261213
    yaw: tuple = (20., 15.)
    sdk_port: int = 18712
    headless: bool = True
    timeout: int = 3600

    def missing(self):
        problems = []
        if sys.platform != "win32":
            problems.append("Windows + WSL2 Ubuntu-22.04 required by run_snack_sorting")
        for cmd in ("wsl.exe", "ffmpeg", "nvidia-smi"):
            if not shutil.which(cmd):
                problems.append(cmd)
        for path in (self.kit/"python.bat",
                     ROOT/"external/reBot-Arm-T701-SDK-main/T701-HT_URDF/urdf/T701-HT-gripper.urdf",
                     ROOT/"external/FoundationPose/learning/weights/2023-10-28-18-33-37/model_best.pth",
                     ROOT/"external/FoundationPose/learning/weights/2024-01-11-20-02-45/model_best.pth",
                     ROOT/"config/t701_graspgenx.json",
                     ROOT/"external/FoundationStereo",
                     ROOT/"outputs/envs/cumotion/Lib/site-packages/cumotion",
                     ROOT/"outputs/assets/cumotion/t701_open.xrdf",
                     ROOT/"outputs/assets/cumotion/t701_held.xrdf",
                     ROOT/"ros2_ws/src/t701_moveit_config/config/t701.urdf"):
            if not path.exists():
                problems.append(str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path))
        return problems

    def commands(self, folder, origin):
        launcher = [sys.executable, str(ROOT/"scripts/start_sdk_service.py"), "--port", str(self.sdk_port)]
        sim = [str(self.kit/"python.bat"), "-s", str(ROOT/"scripts/run_snack_sorting.py"),
               "--sdk-port", str(self.sdk_port), "--dive-source", origin, "--output", str(folder),
               "--seed", str(self.seed), "--yaw", *map(str,self.yaw)]
        if self.headless:
            sim.append("--headless")
        return [("gpu", ["nvidia-smi","-L"]), ("sdk",launcher), ("isaac",sim)]


class Jobs:
    def __init__(self, root, settings):
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.settings = settings
        self.job = {"status":"IDLE"}
        self.folder = None
        self.task = None
        self.cancelled = False

    def update(self, status, **fields):
        self.job = dict(self.job, status=status, **fields)
        write_json(self.folder/"job.json", self.job)
        print("T701_DIVE", self.job["id"], self.job["source"], status, flush=True)

    def submit(self, source):
        require(source in ("qwendive", "lv-skydive"), "bad origin")
        require(self.task is None or self.task.done(), "another Isaac task is running")
        job_id = uuid.uuid4().hex
        self.folder = self.root/job_id
        self.folder.mkdir()
        self.cancelled = False
        self.job = dict(id=job_id, source=source, seed=self.settings.seed, yaw=list(self.settings.yaw),
                        simulation_only=True, hardware_writes=False, simulation_started=False)
        self.update("QUEUED")
        self.task = asyncio.create_task(self.run())
        return dict(self.job)

    def stop(self):
        if self.task and not self.task.done() and self.job["status"] not in FINAL:
            self.cancelled = True
            (self.folder/"cancel").touch()
            self.update("CANCELLING")
        return dict(self.job)

    def status(self):
        data = dict(self.job)
        if self.folder and (self.folder/"progress.json").exists():
            data["progress"] = read_json(self.folder/"progress.json")
        return data

    async def child(self, stage, cmd, deadline):
        self.update("RUNNING", stage=stage)
        with (self.folder/(stage+".log")).open("wb") as log:
            process = await asyncio.create_subprocess_exec(
                *cmd, cwd=ROOT, env=dict(os.environ, PYTHONNOUSERSITE="1", PYTHONPATH=""),
                stdout=log, stderr=subprocess.STDOUT)
            if stage == "isaac":
                self.update("RUNNING", runner_started=True)
            try:
                cancel_at = None
                while process.returncode is None:
                    if (stage == "isaac" and not self.job["simulation_started"] and
                            (self.folder/"progress.json").is_file() and
                            read_json(self.folder/"progress.json").get("offline_sdk_verified") is True):
                        self.update("RUNNING", simulation_started=True)
                    if self.cancelled:
                        cancel_at = cancel_at or time.monotonic()+10.
                        if time.monotonic() >= cancel_at:
                            return
                    if time.monotonic() >= deadline:
                        raise TimeoutError("Isaac job deadline exceeded")
                    await asyncio.sleep(.2)
                if process.returncode and not self.cancelled:
                    raise RuntimeError(f"{stage} exited {process.returncode}, inspect {stage}.log")
            finally:
                if process.returncode is None:
                    if sys.platform == "win32":
                        killer = await asyncio.create_subprocess_exec(
                            "taskkill", "/T", "/F", "/PID", str(process.pid),
                            stdout=log, stderr=subprocess.STDOUT)
                        await killer.wait()
                    if process.returncode is None:
                        try:
                            process.kill()
                        except ProcessLookupError:
                            pass
                    await process.wait()

    async def run(self):
        try:
            missing = self.settings.missing()
            if self.cancelled:
                self.update("CANCELLED")
            elif missing:
                self.update("BLOCKED", missing=missing)
            else:
                deadline = time.monotonic()+self.settings.timeout
                for stage, cmd in self.settings.commands(self.folder, self.job["source"]):
                    if self.cancelled:
                        break
                    await self.child(stage, cmd, deadline)
                if self.cancelled:
                    self.update("CANCELLED")
                    return
                metrics = await asyncio.to_thread(evaluate, self.folder, self.job["source"],
                                                  self.settings.seed, self.settings.yaw)
                if self.cancelled:
                    self.update("CANCELLED")
                else:
                    self.update("PASSED", simulation_started=True, metrics=metrics)
        except Exception as exc:
            self.update("CANCELLED" if self.cancelled else "FAILED", error=str(exc))
