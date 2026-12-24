import json
import os
from pathlib import Path
from typing import Any, Dict, Optional


class ExperimentLogger:
    """Unified logger writing local JSONL/summary and optionally syncing to Weights & Biases."""

    def __init__(
        self,
        run_dir: str,
        run_id: str,
        config: Optional[Dict[str, Any]] = None,
        project: str = "sae-selective-kd",
        use_wandb: bool = True,
        is_main_process: bool = True,
        tags: Optional[list] = None,
    ) -> None:
        self.is_main = is_main_process
        self.run_dir = Path(run_dir)
        self.run_id = run_id
        self._wandb_run = None

        if not self.is_main:
            return

        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_path = self.run_dir / "metrics.jsonl"
        self.summary_path = self.run_dir / "summary.json"

        if config is not None:
            with open(self.run_dir / "config.json", "w", encoding="utf-8") as f:
                json.dump(config, f, indent=2, default=str)

        if use_wandb and os.environ.get("WANDB_MODE", "") != "disabled":
            try:
                import wandb

                if os.environ.get("WANDB_API_KEY"):
                    self._wandb_run = wandb.init(
                        project=project,
                        id=run_id,
                        name=run_id,
                        resume="allow",
                        config=config or {},
                        tags=tags or [],
                        dir=str(self.run_dir),
                    )
            except Exception as exc:
                print(f"[ExperimentLogger] W&B disabled/fallback ({exc}); logging locally only.")
                self._wandb_run = None

    def log(self, metrics: Dict[str, Any], step: Optional[int] = None) -> None:
        if not self.is_main:
            return
        record = dict(metrics)
        if step is not None:
            record["step"] = step
        with open(self.metrics_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, default=str) + "\n")
        if self._wandb_run is not None:
            self._wandb_run.log(metrics, step=step)

    def log_summary(self, summary: Dict[str, Any]) -> None:
        if not self.is_main:
            return
        with open(self.summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, default=str)
        if self._wandb_run is not None:
            for k, v in summary.items():
                self._wandb_run.summary[k] = v

    def finish(self) -> None:
        if self._wandb_run is not None:
            self._wandb_run.finish()
            self._wandb_run = None
