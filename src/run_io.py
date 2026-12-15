from pathlib import Path

import torch as tr


class RunIO:
    def __init__(self, root):
        self.root = Path(root)

    @property
    def train_dir(self):
        return self.root / "train"

    @property
    def config_path(self):
        return self.train_dir / "config.yaml"

    @property
    def log_path(self):
        return self.train_dir / "run.log"

    @property
    def metrics_path(self):
        return self.train_dir / "metrics.csv"

    @property
    def checkpoint_dir(self):
        return self.train_dir / "checkpoints"

    @property
    def periodic_ckpt_dir(self):
        return self.checkpoint_dir / "periodic"

    @property
    def best_ckpt_path(self):
        return self.checkpoint_dir / "best.ckpt"

    @property
    def last_ckpt_path(self):
        return self.checkpoint_dir / "last.ckpt"

    @property
    def best_eval_dir(self):
        return self.root / "eval" / "best"

    @property
    def periodic_eval_root(self):
        return self.root / "eval" / "periodic"

    def periodic_checkpoints(self):
        return sorted(self.periodic_ckpt_dir.glob("*.ckpt"), key=self.checkpoint_epoch)

    def periodic_eval_dir(self, epoch):
        return self.periodic_eval_root / f"epoch_{epoch:03d}"

    def last_checkpoint(self):
        return self.last_ckpt_path if self.last_ckpt_path.exists() else None

    def completed_epoch_count(self, config=None):
        path = self.last_checkpoint()
        if path is None:
            return 0

        state = tr.load(path, map_location="cpu", weights_only=True)

        # Check compatibility when resuming
        if config is not None:
            saved = state["hyper_parameters"]

            ignore = {"evaluate", "load_pretrained", "pretrained_path"}

            old_model = {k: v for k, v in saved["model"].items() if k not in ignore}
            new_model = {k: v for k, v in config["model"].items() if k not in ignore}

            if old_model != new_model:
                raise ValueError("Model configuration has changed")

            if saved["data"] != config["data"]:
                raise ValueError("Data configuration has changed")

            if saved["experiment"]["seed"] != config["experiment"]["seed"]:
                raise ValueError("Experiment seed has changed")

        # Completed epochs
        loop = state.get("loops", {}).get("fit_loop", {})
        total = loop.get("epoch_progress", {}).get("total", {})

        if "processed" in total:
            return int(total["processed"])

        if "completed" in total:
            return int(total["completed"])

        return int(state["epoch"]) + 1


    def last_completed_epoch(self):
        count = self.completed_epoch_count()
        return count - 1 if count else None 

    @staticmethod
    def checkpoint_epoch(path):
        return int(tr.load(path, map_location="cpu")["epoch"])

    @classmethod
    def from_train_dir(cls, train_dir):
        return cls(Path(train_dir).parent)
