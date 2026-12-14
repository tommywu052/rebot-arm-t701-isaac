"""Run the pinned NVIDIA fine-tuner on a single GPU with smaller save buffers."""

import errno
import json
import os
from pathlib import Path
import runpy

from gr00t.experiment import experiment
from transformers import PreTrainedModel, TrainerCallback, modeling_utils


class VerifyEarlyCheckpoint(TrainerCallback):
    def __init__(self, stop_at=None):
        self.stop_at = stop_at

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step == 100:
            control.should_save = True
        if self.stop_at is not None and state.global_step == self.stop_at:
            control.should_save = True
            control.should_training_stop = True
        return control


def main():
    original_run = experiment.run
    original_save = PreTrainedModel.save_pretrained
    original_save_file = modeling_utils.safe_save_file
    stop_at = int(os.environ["T701_GR00T_STOP_STEP"]) if "T701_GR00T_STOP_STEP" in os.environ else None
    resume_path = os.environ.get("T701_GR00T_RESUME_PATH")
    checkpoint = Path(resume_path).resolve(strict=True) if resume_path else None
    if checkpoint is not None and not (checkpoint / "trainer_state.json").is_file():
        raise ValueError(f"Missing trainer state in {checkpoint}")

    def flush_shard(tensors, filename, metadata=None):
        target = Path(filename)
        temporary = target.with_suffix(".partial")
        try:
            original_save_file(tensors, str(temporary), metadata=metadata)
            with temporary.open("r+b") as stream:
                os.fsync(stream.fileno())
                try:
                    os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
                except OSError as error:
                    if error.errno not in (errno.EINVAL, errno.ENOSYS, errno.EOPNOTSUPP):
                        raise
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)

    class SingleGpuTrainer(experiment.Gr00tTrainer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.add_callback(VerifyEarlyCheckpoint(stop_at))

        def train(self, resume_from_checkpoint=None, **kwargs):
            if checkpoint is not None:
                resume_from_checkpoint = str(checkpoint)
            return super().train(resume_from_checkpoint=resume_from_checkpoint, **kwargs)

        def save_model(self, output_dir=None, _internal_call=False):
            if output_dir is None and not _internal_call and os.environ.get("T701_GR00T_CHECKPOINT_ONLY") == "1":
                step = self.state.global_step
                saved = Path(self.args.output_dir) / f"checkpoint-{step}"
                state = json.loads((saved / "trainer_state.json").read_text())
                if state["global_step"] != step or not (saved / "model.safetensors.index.json").is_file():
                    raise RuntimeError(f"Missing completed checkpoint for step {step}")
                print(f"Final model available at {saved}", flush=True)
                return
            return super().save_model(output_dir, _internal_call)

    def run(config):
        config.training.optim = "adafactor"
        if checkpoint is not None:
            config.training.resume_from_checkpoint = True
        return original_run(config)

    def save_pretrained(model, *args, **kwargs):
        kwargs.setdefault("max_shard_size", "256MB")
        return original_save(model, *args, **kwargs)

    experiment.Gr00tTrainer = SingleGpuTrainer
    experiment.run = run
    PreTrainedModel.save_pretrained = save_pretrained
    if os.environ.get("T701_GR00T_SYNC_SHARDS") == "1":
        modeling_utils.safe_save_file = flush_shard
    runpy.run_path(str(Path(experiment.__file__).with_name("launch_finetune.py")), run_name="__main__")


if __name__ == "__main__":
    main()
