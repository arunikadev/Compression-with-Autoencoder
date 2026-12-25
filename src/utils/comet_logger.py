import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, Optional


def _flatten_dict(d: Dict[str, Any], prefix: str = "") -> Dict[str, Any]:
    flat: Dict[str, Any] = {}
    for k, v in d.items():
        key = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, dict):
            flat.update(_flatten_dict(v, prefix=key))
        elif isinstance(v, (int, float, str, bool)) or v is None:
            flat[key] = v
        else:
            flat[key] = str(v)
    return flat


class ExperimentLogger:
    """Unified logger writing local JSONL/summary and optionally syncing to Comet ML."""

    def __init__(
        self,
        run_dir: str,
        run_id: str,
        config: Optional[Dict[str, Any]] = None,
        project: str = "sae-selective-kd",
        use_comet: bool = True,
        is_main_process: bool = True,
        tags: Optional[list] = None,
        **kwargs: Any,
    ) -> None:
        if "use_wandb" in kwargs:
            use_comet = bool(kwargs["use_wandb"])

        self.is_main = is_main_process
        self.run_dir = Path(run_dir)
        self.run_id = run_id
        self._comet_exp = None

        if not self.is_main:
            return

        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_path = self.run_dir / "metrics.jsonl"
        self.summary_path = self.run_dir / "summary.json"

        if config is not None:
            with open(self.run_dir / "config.json", "w", encoding="utf-8") as f:
                json.dump(config, f, indent=2, default=str)

        api_key = os.environ.get("COMET_API_KEY", "").strip()
        if use_comet and os.environ.get("COMET_MODE", "") != "disabled" and api_key:
            try:
                import comet_ml

                exp_key = hashlib.md5(run_id.encode("utf-8")).hexdigest()
                workspace = os.environ.get("COMET_WORKSPACE", "").strip() or None
                project_name = os.environ.get("COMET_PROJECT_NAME", "").strip() or project

                if hasattr(comet_ml, "start") and hasattr(comet_ml, "ExperimentConfig"):
                    exp_cfg = comet_ml.ExperimentConfig(
                        name=run_id,
                        tags=list(tags) if tags else [],
                        auto_metric_logging=False,
                        auto_param_logging=False,
                        log_graph=False,
                        log_code=False,
                        auto_output_logging="simple",
                    )
                    self._comet_exp = comet_ml.start(
                        api_key=api_key,
                        project_name=project_name,
                        workspace=workspace,
                        experiment_key=exp_key,
                        mode="get_or_create",
                        experiment_config=exp_cfg,
                    )
                else:
                    self._comet_exp = comet_ml.Experiment(
                        api_key=api_key,
                        project_name=project_name,
                        workspace=workspace,
                        auto_metric_logging=False,
                        auto_param_logging=False,
                        log_graph=False,
                        log_code=False,
                        auto_output_logging="simple",
                    )
                    self._comet_exp.set_name(run_id)
                    if tags:
                        self._comet_exp.add_tags(list(tags))

                if config is not None:
                    self._comet_exp.log_parameters(_flatten_dict(config))
            except Exception as exc:
                print(f"[ExperimentLogger] Comet ML disabled/fallback ({exc}); logging locally only.")
                self._comet_exp = None

    def log(self, metrics: Dict[str, Any], step: Optional[int] = None) -> None:
        if not self.is_main:
            return
        record = dict(metrics)
        if step is not None:
            record["step"] = step
        with open(self.metrics_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, default=str) + "\n")

        if self._comet_exp is not None:
            numeric: Dict[str, float] = {}
            others: Dict[str, Any] = {}
            for k, v in metrics.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    numeric[k] = float(v)
                else:
                    others[k] = str(v)
            if numeric:
                self._comet_exp.log_metrics(numeric, step=step)
            if others:
                self._comet_exp.log_others(others)

    def log_summary(self, summary: Dict[str, Any]) -> None:
        if not self.is_main:
            return
        with open(self.summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, default=str)

        if self._comet_exp is not None:
            flat = _flatten_dict(summary)
            numeric = {
                f"summary/{k}": float(v)
                for k, v in flat.items()
                if isinstance(v, (int, float)) and not isinstance(v, bool)
            }
            if numeric:
                self._comet_exp.log_metrics(numeric)
            self._comet_exp.log_others(flat)

    def finish(self) -> None:
        if self._comet_exp is not None:
            self._comet_exp.end()
            self._comet_exp = None
