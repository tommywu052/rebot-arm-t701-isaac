"""Encode simulation camera frames to a review MP4 using the local FFmpeg."""
from pathlib import Path
import shutil
import subprocess

import numpy as np
from PIL import Image, ImageDraw


class ReviewVideo:
    def __init__(self, path, fps=30, trial_label=""):
        executable = shutil.which("ffmpeg")
        if executable is None:
            raise RuntimeError("FFmpeg must be on PATH to record video")
        self.path = Path(path)
        self.fps = fps
        self.frames = 0
        self.trial_label = trial_label
        self.localization = None
        self.dual = False
        self.dual_localization = None
        self.guard_status = None
        self.planner_label = None
        self.start_time = None
        self.log = self.path.with_suffix(".ffmpeg.log").open("w", encoding="utf-8")
        self.process = subprocess.Popen(
            [executable, "-y", "-hide_banner", "-loglevel", "error", "-f", "rawvideo",
             "-pixel_format", "rgb24", "-video_size", "1600x656", "-framerate", str(fps),
             "-i", "pipe:0", "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "20",
             "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(self.path)],
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=self.log,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )

    def capture(self, simulation_time, phase, overview_sensor, head_sensor):
        if self.start_time is None:
            self.start_time = simulation_time
        elapsed = simulation_time - self.start_time
        desired_frames = int(elapsed * self.fps + 1e-6) + 1
        if desired_frames <= self.frames:
            return
        overview, _ = overview_sensor.get_data("rgb")
        head, _ = head_sensor.get_data("rgb")
        if overview is None or head is None:
            return
        canvas = Image.new("RGB", (1600, 656), (20, 25, 34))
        canvas.paste(Image.fromarray(overview.numpy()[..., :3]).resize((800, 600)), (0, 56))
        canvas.paste(Image.fromarray(head.numpy()[..., :3]).resize((800, 600)), (800, 56))
        draw = ImageDraw.Draw(canvas)
        title = "T701 | Isaac Sim 6.0.1 | OVERVIEW"
        if self.trial_label:
            title += " | " + self.trial_label
        draw.text((16, 8), title, fill="white", font_size=20)
        draw.text((816, 8), "HEAD RGB-D CAMERA | RGB", fill="white", font_size=20)
        draw.text((16, 633), "FK / IK: T701 SDK in WSL2 (Pinocchio / OSQP)", fill="white", font_size=16)
        if self.dual:
            draw.text((816, 633), "BLUE / left -> YELLOW | RED / right -> GREEN", fill="white", font_size=16)
            if self.guard_status is not None:
                draw.rectangle((0, 629, 800, 656), fill=(20, 25, 34))
                label = f"{self.planner_label} | " if self.planner_label else ''
                draw.text((16, 633), f"{label}SDK / WSL2 | GUARD ON | {self.guard_status * 1000:.1f} mm | +0.10s", fill=(126, 220, 180), font_size=16)
        draw.text((16, 33), f"{elapsed:05.2f} s   Phase: {phase.upper()}", fill=(126, 220, 180), font_size=16)
        subtitle = "Physics contact grasp | Red cube -> green place zone"
        if self.localization is not None:
            subtitle = "Initial RGB-D xyz [m]: " + ", ".join(f"{value:.3f}" for value in self.localization)
        if self.dual_localization is not None:
            left, right = (self.dual_localization[s] for s in ("left", "right"))
            subtitle = f"RGB-D xy [m]  BLUE L: {left[0]:.3f}, {left[1]:.3f} | RED R: {right[0]:.3f}, {right[1]:.3f}"
        draw.text((816, 33), subtitle, fill=(210, 215, 225), font_size=16)
        data = np.asarray(canvas, dtype=np.uint8).tobytes()
        while self.frames < desired_frames:
            self.process.stdin.write(data)
            self.frames += 1

    def close(self):
        if self.process is None:
            return
        self.process.stdin.close()
        code = self.process.wait(timeout=60)
        self.log.close()
        self.process = None
        if code != 0:
            raise RuntimeError(f"FFmpeg failed; see {self.path.with_suffix('.ffmpeg.log')}")
        if self.frames == 0:
            raise RuntimeError("Video recording produced no frames")
