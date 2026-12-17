"""Tools available to the EvoTSAD experiment agent."""

import csv
import json
import shlex
from tempfile import TemporaryDirectory
import fcntl
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from decimal import Decimal
from math import ceil
from pathlib import Path
from shutil import rmtree
from typing import Any, TextIO
import pandas as pd

from ..runtime.bootstrap import COMPONENT_DIRS
from ..runtime.errors import HarnessExecutionError
from ._profile import summarize_series, save_profile_plots
from . import ToolExecutor, function_tool
from .bash import run_bash


BASELINE_DETECTORS = ("SubLOF", "SubOCSVM", "SubPCA", "IForest", "HBOS")
EXCLUDED_DETECTORS = {"COPOD", "ECOD", "MCD", "KNN", "CBLOF", "OCSVM"}
DEEP_DETECTORS = {
    "AnomalyTransformer", "BeatGAN", "COUTA", "DAGMM", "Donut", "FCVAE", "FITS",
    "KANAD", "LSTMAD", "ModernTCN", "OmniAnomaly", "TimesNet", "TranAD", "USAD",
}
DEFAULT_EXPLORATION_RATIO = 0.4


TASK_INIT_TOOL = {
    "type": "function",
    "name": "task_init",
    "description": "Initialize a task, replacing its previous outputs. Evaluate five fixed detectors with default parameters and return their metrics separately from the trial budget.",
    "strict": False,
    "parameters": {
        "type": "object",
        "properties": {
            "objective": {"type": "string", "description": "The task goal."},
            "data": {
                "type": "object",
                "properties": {
                    "train": {"type": "string", "description": "Training CSV with a value column. Optional columns: timestamp, label."},
                    "val": {
                        "type": ["string", "null"],
                        "description": "Optional early-stopping CSV with the same column rules as train.",
                    },
                    "eval": {
                        "type": "string",
                        "description": "Evaluation CSV with value and label columns, and an optional timestamp.",
                    },
                },
                "required": ["train", "eval"],
                "additionalProperties": False,
            },
            "max_trials": {"type": "integer", "description": "The agreed trial budget."},
            "primary_metric": {
                "type": ["string", "null"],
                "description": "Metric for comparing trials. Use null for VUS-PR.",
            },
            "seed": {
                "type": ["integer", "null"],
                "description": "Shared random seed. Use null for 2026.",
            },
        },
        "required": ["objective", "data", "max_trials"],
        "additionalProperties": False,
    },
}

QUERY_KNOWLEDGE_BASE_TOOL = function_tool(
    "query_knowledge_base",
    "Retrieve the detailed documentation and hyperparameters for a detector or preprocessor.",
    name="Exact component name from the knowledge base catalog.",
)
PROFILE_SERIES_TOOL = function_tool(
    "profile_series",
    "Return the active task's series and anomaly features. Save the JSON profile and two plots under .evotsad/profiling/.",
)

RUN_TRIAL_TOOL = {
    "type": "function",
    "name": "run_trial",
    "description": "Train and evaluate a candidate pipeline. During exploration, choose a detector outside the baselines and successful trial history. During exploitation, any detector is eligible.",
    "strict": False,
    "parameters": {
        "type": "object",
        "properties": {
            "pipeline": {
                "type": "array",
                "description": "Zero or more preprocessing steps followed by one detector. Use an array even for a detector alone.",
                "minItems": 1,
                "items": {
                    "type": "object",
                    "properties": {
                        "class": {"type": "string", "description": "Exact component class name."},
                        "params": {"type": "object", "description": "Optional constructor parameters."},
                    },
                    "required": ["class"],
                    "additionalProperties": False,
                },
            },
            "reason": {"type": "string", "description": "Why this candidate is worth evaluating."},
        },
        "required": ["pipeline"],
        "additionalProperties": False,
    },
}

GET_HISTORY_TOOL = function_tool(
    "get_history", "Return the active task's successful trial records in trial_history, in recorded order.",
)
GET_EXPERIMENT_TOOL = function_tool(
    "get_experiment", "Return one full record from the active task in experiment, by its exact ID.",
    experiment_id="Exact experiment ID, for example exp-001.",
)
GET_BEST_EXPERIMENT_TOOL = function_tool(
    "get_best_experiment",
    "Return the active task's highest-scoring record in best_experiment. The field is null before the first successful trial.",
)
FINISH_TASK_TOOL = {
    "type": "function",
    "name": "finish_task",
    "description": "Deliver the best successful trial and save 1 to 5 structured memories from the task.",
    "strict": False,
    "parameters": {
        "type": "object",
        "properties": {
            "memories": {
                "type": "array",
                "description": "Structured lessons extracted from this task. Include 1 to 5 useful memories.",
                "minItems": 1,
                "maxItems": 5,
                "items": {
                    "type": "object",
                    "properties": {
                        "title": {
                            "type": "string",
                            "description": "Short title for the lesson.",
                        },
                        "condition": {
                            "type": "string",
                            "description": "Time-series, anomaly, or experiment condition where the lesson applies.",
                        },
                        "content": {
                            "type": "string",
                            "description": "Concrete strategy, finding, or pitfall, with its rationale.",
                        },
                        "detectors": {
                            "type": "array",
                            "description": "The concrete detector classes this lesson concerns, or an empty array for a general lesson.",
                            "items": {"type": "string"},
                        },
                        "evidence": {
                            "type": "array",
                            "description": "Trial or baseline IDs supporting the lesson, such as exp-003.",
                            "minItems": 1,
                            "items": {"type": "string"},
                        },
                    },
                    "required": ["title", "condition", "content", "detectors", "evidence"],
                    "additionalProperties": False,
                },
            },
        },
        "required": ["memories"],
        "additionalProperties": False,
    },
}


@dataclass
class Trial:
    """The experiment ID, paths, and spec for a reserved trial."""

    trial_number: int
    experiment_dir: Path
    experiment_id: str
    spec_path: Path
    spec: dict
    recorded: bool = field(default=False, init=False)


class TaskState:
    """Open an existing task and reconstruct its state from history.jsonl."""

    def __init__(self, task_dir: Path) -> None:
        self.task_dir = task_dir.expanduser().resolve()
        self.task_path = self.task_dir / "task.json"
        self.baselines_path = self.task_dir / "baselines.json"
        self.profiling_dir = self.task_dir / "profiling"
        self.profile_path = self.profiling_dir / "series_profiling.json"
        self.history_path = self.task_dir / "history.jsonl"
        self.result_path = self.task_dir / "result.json"
        self.memories_path = self.task_dir / "memories.json"
        self.experiments_dir = self.task_dir / "experiments"

        self.task = json.loads(self.task_path.read_text(encoding="utf-8"))
        self.data = self.task["data"]
        self.primary_metric: str = self.task["primary_metric"]

        self.exploration_trials = self.task["exploration_trials"]

    @classmethod
    def create(cls, task_dir: Path, task: dict[str, Any]) -> "TaskState":
        """Create a task directory and save the agreed settings once."""
        content = json.dumps(task, ensure_ascii=False, indent=2, allow_nan=False)
        task_dir = task_dir.expanduser()
        task_dir.mkdir(parents=True)
        (task_dir / "experiments").mkdir()
        (task_dir / "history.jsonl").touch()
        (task_dir / "task.json").write_text(content + "\n", encoding="utf-8")
        return cls(task_dir)

    def experiment_spec(self, pipeline: list[dict]) -> dict:
        """Build the LibraryTS spec shared by baselines and budgeted trials."""
        return {
            "task": "anomaly_detection",
            "data": {
                "train": self.data["train"],
                "val": self.data.get("val"),
                "test": self.data["eval"],
            },
            "estimator": pipeline,
            "metrics": self.task["metrics"],
            "seed": self.task["seed"],
        }

    @property
    def history(self) -> list[dict[str, Any]]:
        with self.history_path.open(encoding="utf-8") as stream:
            fcntl.flock(stream, fcntl.LOCK_SH)
            return self._read_history(stream)

    @property
    def recorded_trials(self) -> int:
        """Count trials with a successful evaluation."""
        return len(self.history)

    @property
    def stage(self) -> str:
        """Search stage after the latest successful evaluation."""
        if self.recorded_trials < self.task.get("exploration_trials", 0):
            return "exploration"
        return "exploitation"

    @property
    def best_experiment(self) -> dict[str, Any] | None:
        return max(
            self.history, key=lambda trial: trial["metrics"][self.primary_metric], default=None
        )

    @contextmanager
    def create_trial(self, spec) -> Iterator[Trial]:
        """Reserve an experiment directory and clean it up if the trial is unrecorded."""
        with self.history_path.open("a+", encoding="utf-8") as stream:
            fcntl.flock(stream, fcntl.LOCK_EX)
            if self.result_path.exists():
                raise ValueError("Task is already finished. See result.json for the delivery.")
            history = self._read_history(stream)
            trial_number = len(history) + 1
            max_trials = self.task["max_trials"]
            if trial_number > max_trials:
                raise ValueError(f"Trial budget reached ({max_trials}/{max_trials}).")

            if len(history) < self.exploration_trials:
                baselines = json.loads(self.baselines_path.read_text(encoding="utf-8"))
                used = set(baselines)
                used.update(record["spec"]["estimator"][-1]["class"] for record in history)
                detector = spec["estimator"][-1]["class"]
                if detector in used:
                    raise ValueError(
                        f"Current stage: exploration.\n"
                        f"Exploration gate rejected detector '{detector}' "
                        f"because this detector has already been explored.\n"
                        f"Exploration progress: {len(history)}/{self.exploration_trials} "
                        f"successful trials completed.\n"
                        f"Covered detectors: {', '.join(sorted(used))}.\n"
                        "This candidate was not run and did not consume trial budget.\n"
                        "Choose a detector that is not covered and submit the trial again."
                    )

            number = trial_number
            experiment_dir = self.experiments_dir / f"exp-{number:03d}"
            while experiment_dir.exists():
                number += 1
                experiment_dir = self.experiments_dir / f"exp-{number:03d}"
            experiment_dir.mkdir()

            trial = Trial(
                trial_number=trial_number,
                spec_path=experiment_dir / "spec.json",
                experiment_dir=experiment_dir,
                experiment_id=experiment_dir.name,
                spec=spec,
            )

            try:
                trial.spec_path.write_text(
                    json.dumps(spec, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8",
                )
                yield trial
            finally:
                if not trial.recorded:
                    rmtree(experiment_dir)

    def record_trial(
        self, trial: Trial, *, reason: str, metrics: dict[str, float]
    ) -> dict[str, Any]:
        """Append a successful trial with the spec used for evaluation."""

        record = {
            "trial_number": trial.trial_number,
            "experiment_id": trial.experiment_id,
            "experiment_dir": str(trial.experiment_dir),
            "spec_path": str(trial.spec_path),
            "spec": trial.spec,
            "reason": reason,
            "metrics": metrics,
        }

        with self.history_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")

        trial.recorded = True
        return record

    def finish(self, memories: list[dict[str, Any]]) -> dict[str, Any]:
        """Deliver the best recorded trial and save its structured memories."""
        if self.result_path.exists():
            return json.loads(self.result_path.read_text(encoding="utf-8"))
        if not isinstance(memories, list) or not 1 <= len(memories) <= 5:
            raise ValueError("memories must contain between 1 and 5 items.")

        memory_fields = {"title", "condition", "content", "detectors", "evidence"}
        for index, memory in enumerate(memories, start=1):
            if not isinstance(memory, dict) or set(memory) != memory_fields:
                raise ValueError(
                    f"Memory {index} must contain exactly title, condition, content, detectors, and evidence."
                )
            for field_name in ("title", "condition", "content"):
                value = memory[field_name]
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(f"Memory {index} requires a non-empty {field_name}.")

            detectors = memory["detectors"]
            if (
                not isinstance(detectors, list)
                or any(not isinstance(item, str) or not item.strip() for item in detectors)
            ):
                raise ValueError(f"Memory {index} detectors must be a list of non-empty strings.")
            evidence = memory["evidence"]
            if (
                not isinstance(evidence, list)
                or not evidence
                or any(not isinstance(item, str) or not item.strip() for item in evidence)
            ):
                raise ValueError(f"Memory {index} evidence must contain non-empty strings.")

        best = self.best_experiment
        if best is None:
            raise ValueError("At least one successful trial is required to finish the task.")
        spec_path = Path(best["spec_path"])
        model_path = Path(best["experiment_dir"]) / "model.zip"
        for path in (spec_path, model_path):
            if not path.is_file():
                raise FileNotFoundError(f"Missing delivery artifact: {path}")

        result = {
            "experiment_id": best["experiment_id"],
            "pipeline": best["spec"]["estimator"],
            "metrics": best["metrics"],
            "model_path": str(model_path),
        }
        result_content = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
        memories_content = json.dumps(memories, ensure_ascii=False, indent=2, allow_nan=False)
        with TemporaryDirectory(dir=self.task_dir) as directory:
            pending_memories = Path(directory) / "memories.json"
            pending_result = Path(directory) / "result.json"
            pending_memories.write_text(memories_content + "\n", encoding="utf-8")
            pending_result.write_text(result_content + "\n", encoding="utf-8")
            pending_memories.replace(self.memories_path)
            pending_result.replace(self.result_path)
        return result

    def get_experiment(self, experiment_id: str) -> dict[str, Any]:
        """Return the latest recorded state of one experiment."""
        for event in reversed(self.history):
            if event["experiment_id"] == experiment_id:
                return event
        raise ValueError(f"Unknown experiment: {experiment_id}")

    @staticmethod
    def _read_history(stream: TextIO) -> list[dict[str, Any]]:
        stream.seek(0)
        return [json.loads(line) for line in stream if line.strip()]


class ExperimentToolExecutor(ToolExecutor):
    """Bind the shared tools and experiment tools to a single task."""

    def __init__(
        self, workspace: Path, *, timeout: int = 600, exploration_ratio: float = DEFAULT_EXPLORATION_RATIO
    ) -> None:
        super().__init__(workspace, timeout=timeout)
        if not 0 <= exploration_ratio <= 1:
            raise ValueError("exploration_ratio must be between 0 and 1.")
        self.exploration_ratio = exploration_ratio
        self.timeout = timeout
        self.task_dir = self.workspace / ".evotsad"
        self.task_state: TaskState | None = None  # 一个实验执行器必须绑定一个 task_state
        self.schemas = [
            *self.schemas, TASK_INIT_TOOL, QUERY_KNOWLEDGE_BASE_TOOL, PROFILE_SERIES_TOOL, RUN_TRIAL_TOOL,
            GET_HISTORY_TOOL, GET_EXPERIMENT_TOOL, GET_BEST_EXPERIMENT_TOOL, FINISH_TASK_TOOL,
        ]
        self._handlers["task_init"] = self.task_init
        self._handlers["query_knowledge_base"] = self.query_knowledge_base
        self._handlers["profile_series"] = self.profile_series
        self._handlers["run_trial"] = self.run_trial
        self._handlers["get_history"] = self.get_history
        self._handlers["get_experiment"] = self.get_experiment
        self._handlers["get_best_experiment"] = self.get_best_experiment
        self._handlers["finish_task"] = self.finish_task

    def task_init(
        self,
        *,
        objective: str,
        data: dict[str, str | None],
        max_trials: int,
        primary_metric: str | None = None,
        seed: int | None = None,
    ) -> dict:
        """Validate the task settings, then create its persistent state."""
        if not objective.strip():
            raise ValueError("objective must describe the task goal.")
        if type(max_trials) is not int or max_trials < 1:
            raise ValueError("max_trials must be a positive integer.")
        if seed is not None and type(seed) is not int:
            raise ValueError("seed must be an integer.")

        # 数据格式检查
        paths = {}
        for split in ("train", "val", "eval"):
            # 1. 解析 CSV 路径。train 和 eval 必填，val 可省略。
            raw_path = data.get(split)
            if split == "val" and raw_path is None:
                paths[split] = None
                continue
            if not raw_path:
                raise ValueError(f"data.{split} must be a CSV path.")
            path = (self.workspace / Path(raw_path).expanduser()).resolve()
            if path.suffix.lower() != ".csv":
                raise ValueError(f"data.{split} must be a .csv file: {path}")
            paths[split] = str(path)

            # 2. 核对表头。每段都需要 value，只有 eval 强制要求 label。
            with path.open(encoding="utf-8-sig", newline="") as stream:
                columns = next(csv.reader(stream), [])
            expected = ["value"]
            if split == "eval" or "label" in columns:
                expected.append("label")
            if "timestamp" in columns:
                expected.append("timestamp")
            if sorted(columns) != sorted(expected):
                raise ValueError(f"data.{split} expects columns {expected}, got {columns}: {path}")

        # 3. 确认训练和评估使用不同文件。
        if paths["train"] == paths["eval"]:
            raise ValueError("data.train and data.eval must be different files.")

        metric = "VUS-PR" if primary_metric is None else primary_metric.strip()
        if not metric:
            raise ValueError("task.primary_metric must name the selection metric.")

        exploration_trials = ceil(max_trials * Decimal(str(self.exploration_ratio)))

        # 排除 baseline detectors 后，探索预算不能大于剩余 detectors 数量
        if exploration_trials:
            detectors = {path.stem for path in COMPONENT_DIRS["detectors"].glob("*.md")}
            available = detectors.difference(BASELINE_DETECTORS, EXCLUDED_DETECTORS)
            exploration_trials = min(exploration_trials, len(available))

        task = {
            "objective": objective.strip(),
            "data": paths,
            "max_trials": max_trials,
            "exploration_trials": exploration_trials,
            "primary_metric": metric,
            "metrics": {metric: {}},
            "seed": 2026 if seed is None else seed,
        }

        # 初始化任务目录和任务状态
        self.task_state = None
        if self.task_dir.exists():
            rmtree(self.task_dir)
        state = TaskState.create(self.task_dir, task)

        # 评测 baselines
        baselines = self._baselines(state)
        n_success = sum(result["error"] is None for result in baselines.values())
        state.baselines_path.write_text(
            json.dumps(baselines, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        self.task_state = state

        covered_detectors = sorted(baselines)

        if state.stage == "exploration":
            stage_message = (
                "Current stage: exploration.\n"
                f"Exploration progress: 0/{state.exploration_trials}\n"
                f"Covered detectors: {', '.join(covered_detectors)}.\n"
                "Baseline evaluations are outside the trial budget.\n"
                "Choose a detector that is not covered for the next trial."
            )
        else:
            stage_message = (
                "Current stage: exploitation.\n"
                "Any detector is eligible for the next trial."
            )

        return {
            "status": (
                f"Task initialized. Automatically evaluated {len(baselines)} baseline detectors "
                f"using their default parameters ({n_success} succeeded)."
            ),
            "task_dir": str(state.task_dir),
            "task_path": str(state.task_path),
            "baselines_path": str(state.baselines_path),
            "history_path": str(state.history_path),
            "experiments_dir": str(state.experiments_dir),
            "task": state.task,
            "stage_message": stage_message,
            "baselines": baselines,
        }

    def profile_series(self) -> dict[str, Any]:
        """Profile the active task and save machine-readable and visual artifacts."""
        state = self.task_state
        if state is None:
            raise ValueError("No active task. Call task_init before profiling the series.")

        train = pd.read_csv(state.data["train"], usecols=["value"], skip_blank_lines=False)
        evaluation = pd.read_csv(state.data["eval"], usecols=["value", "label"], skip_blank_lines=False)
        train_values = train["value"].to_numpy(dtype=float)
        eval_values = evaluation["value"].to_numpy(dtype=float)
        eval_labels = evaluation["label"].to_numpy()
        val_values = None
        if state.data.get("val"):
            val = pd.read_csv(state.data["val"], usecols=["value"], skip_blank_lines=False)
            val_values = val["value"].to_numpy(dtype=float)

        profile = summarize_series(train_values, eval_labels)
        state.profiling_dir.mkdir(exist_ok=True)
        paths = save_profile_plots(
            train_values,
            eval_values,
            eval_labels,
            state.profiling_dir,
            val_values=val_values,
        )
        state.profile_path.write_text(
            json.dumps(profile, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        return {
            "status": "completed",
            "profile": profile,
            "profile_path": str(state.profile_path),
            "overview_plot": str(paths["overview"]),
            "anomaly_plot": str(paths["anomaly_segments"]),
        }

    def _baselines(self, state: TaskState) -> dict:
        """Keep reference scores only; a detector failure is reported by name."""
        results = {}
        for name in BASELINE_DETECTORS:
            spec = state.experiment_spec([{"class": name}])
            with TemporaryDirectory(dir=state.task_dir) as directory:
                work_dir = Path(directory)
                spec_path = work_dir / "spec.json"
                spec_path.write_text(json.dumps(spec, ensure_ascii=False), encoding="utf-8")
                try:
                    result = self._libraryts(
                        "run", "--spec", str(spec_path), "--output-dir", str(work_dir / "output")
                    )
                except RuntimeError as exc:
                    results[name] = {"params": "default", "metrics": None, "error": str(exc)}
                else:
                    results[name] = {"params": "default","metrics": result["metrics"], "error": None}
        return results

    def query_knowledge_base(self, *, name: str) -> dict:
        """Return the Markdown body for a component in the catalog."""
        for directory in COMPONENT_DIRS.values():
            for path in directory.glob("*.md"):
                if path.stem == name:
                    _, _, body = path.read_text(encoding="utf-8").split("---\n", 2)
                    return {"name": name, "content": body.strip()}
        raise ValueError(f"Unknown component '{name}'. Use an exact name from the knowledge base catalog.")

    def run_trial(self, *, pipeline: list[dict], reason: str = "") -> dict:
        """Evaluate a candidate pipeline using the initialized task settings."""
        state = self.task_state
        if state is None:
            raise ValueError("No active task. Call task_init before running a trial.")

        if not isinstance(pipeline, list) or not pipeline:
            raise ValueError("pipeline must be a non-empty list of steps.")

        for step in pipeline:
            name = step.get("class") if isinstance(step, dict) else None
            if not isinstance(name, str) or not name.strip():
                raise ValueError("Each pipeline step must specify a class name.")
            params = step.get("params", {})
            if step.keys() - {"class", "params"} or not isinstance(params, dict):
                raise ValueError("Pipeline steps accept a class and an optional params object.")

        detector = pipeline[-1]["class"]
        if detector in EXCLUDED_DETECTORS:
            raise ValueError(f"Detector '{detector}' is unavailable.")

        # 暂时统一让深度学习检测器使用 MPS。
        if detector in DEEP_DETECTORS:
            pipeline[-1].setdefault("params", {})["device"] = "mps"

        # 生成实验 spec
        spec = state.experiment_spec(pipeline)

        # with 尝试执行实验，如果失败就清除
        with state.create_trial(spec) as trial:
            result = self._libraryts("run", "--spec", str(trial.spec_path), "--output-dir", str(trial.experiment_dir))
            metrics = result["metrics"]
            record = state.record_trial(trial, reason=reason, metrics=metrics)  # 预算 - 1

        best = state.best_experiment or record

        completed = state.recorded_trials
        stage = state.stage

        if stage == "exploration":
            exploration_remaining = state.exploration_trials - completed
            stage_message = (
                "Current stage: exploration.\n"
                f"Exploration progress: {completed}/{state.exploration_trials} "
                "successful trials completed.\n"
                f"Detector '{detector}' is now covered.\n"
                f"{exploration_remaining} exploration trials remaining.\n"
                "Choose a detector that is not covered by the baselines or successful trial history in next trial."
            )
        else:
            stage_message = (
                "Current stage: exploitation.\n"
                f"Trial progress: {completed}/{state.task['max_trials']} "
                "successful trials completed.\n"
                "Any detector is eligible. Use the history to refine promising candidates."
            )

        return {
            "status": "completed",
            "trial_number": trial.trial_number,
            "experiment_id": trial.experiment_id,
            "experiment_dir": str(trial.experiment_dir),
            "spec_path": str(trial.spec_path),
            "metrics": metrics,
            "progress": f"{completed:02d}/{state.task['max_trials']}",
            "stage": stage,
            "stage_message": stage_message,
            "best_experiment": {
                "trial_number": best["trial_number"],
                "experiment_id": best["experiment_id"],
                "experiment_dir": best["experiment_dir"],
                "spec_path": best["spec_path"],
                "metrics": best["metrics"],
            },
        }

    def get_history(self) -> dict[str, Any]:
        if self.task_state is None:
            raise ValueError("No active task.")
        history = self.task_state.history
        return {
            "status": "Retrieved the trial history." if history else "No successful trials yet.",
            "trial_history": history,
        }

    def get_experiment(self, experiment_id: str) -> dict[str, Any]:
        if self.task_state is None:
            raise ValueError("No active task.")
        return {
            "status": f"Retrieved experiment {experiment_id}.",
            "experiment": self.task_state.get_experiment(experiment_id),
        }

    def get_best_experiment(self) -> dict[str, Any]:
        if self.task_state is None:
            raise ValueError("No active task.")
        best = self.task_state.best_experiment
        return {
            "status": "Retrieved the best experiment." if best is not None else "No successful trials yet.",
            "best_experiment": best,
        }

    def finish_task(self, *, memories: list[dict[str, Any]]) -> dict[str, Any]:
        state = self.task_state
        if state is None:
            raise ValueError("No active task.")
        result = state.finish(memories)
        return {
            "status": "finished",
            "result_path": str(state.result_path),
            "memories_path": str(state.memories_path),
            "result": result,
        }

    def _libraryts(self, *args: str) -> dict | list:
        result = run_bash(
            shlex.join(["libraryts", *args]), cwd=self.workspace, timeout=self.timeout
        )
        exit_code = result["exit_code"]
        stdout = result["stdout"]

        if exit_code == 0:
            try:
                return json.loads(stdout)
            except json.JSONDecodeError as exc:
                raise HarnessExecutionError(
                    "LibraryTS exited successfully but returned invalid JSON."
                ) from exc

        if exit_code == 1:
            try:
                payload = json.loads(stdout)
            except json.JSONDecodeError:
                payload = None
            if isinstance(payload, dict):
                error = payload.get("error")
                if isinstance(error, str) and error.strip():
                    raise RuntimeError(error)

        detail = result["stderr"].strip() or stdout.strip()
        message = f"LibraryTS failed with exit code {exit_code}."
        if detail:
            message = f"{message} {detail}"
        raise HarnessExecutionError(message)
