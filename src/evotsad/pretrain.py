"""Collect independent experiment traces from a directory of task workspaces."""

import json
from argparse import ArgumentParser
from pathlib import Path

from dotenv import load_dotenv

from .agent.core import DefaultAgent
from .models import ResponseModel
from .models.router import resolve_model_config
from .runtime import SessionStore
from .runtime.bootstrap import build_instructions
from .tools.experiments import ExperimentToolExecutor

AGENT_DIR = Path(__file__).resolve().parents[2] / ".agent"

TASK_MESSAGE = """Develop an anomaly detection pipeline for the series in current workspace. The task setting is:

{settings}

Follow the experiment protocol and tool instructions to complete the task autonomously.
Aim for the best pipeline performance within the trial budget. Use early trials to
compare detector families suited to the series, including promising candidates
outside the default baselines. Let those results guide fine-tuning and avoid
rerunning equivalent configurations. Call finish_task to deliver the best pipeline.
"""


def run_task(
    workspace: Path,
    *,
    max_trials: int,
    primary_metric: str,
    model: str | None = None,
) -> tuple[str, str]:
    """Run one task or read its existing delivery. Return its status and score summary."""
    workspace = workspace.resolve(strict=True)
    task_dir = workspace / ".evotsad"
    result_path = task_dir / "result.json"
    status: str = None

    # 已有完整任务
    if result_path.is_file():
        status = "skipped"
    else:
        # 已有部分任务
        if task_dir.exists():
            raise ValueError("Found an existing .evotsad/ without result.json. Task preserved.")

        data = {"train": "data/train.csv", "eval": "data/eval.csv"}
        for filename in data.values():
            if not (workspace / filename).is_file():
                raise FileNotFoundError(f"Missing {filename}")
        if (workspace / "data/val.csv").is_file():
            data["val"] = "data/val.csv"

        settings = {
            "objective": "Develop an anomaly detector for target time series",
            "data": data,
            "max_trials": max_trials,
            "primary_metric": primary_metric,
        }
        message = TASK_MESSAGE.format(settings=json.dumps(settings, ensure_ascii=False, indent=2))

        config = resolve_model_config(model, config_path=AGENT_DIR / "config.toml")
        agent = DefaultAgent(
            backbone=ResponseModel(config),
            instructions=build_instructions(workspace),
            session=SessionStore(
                workspace / ".agent", workspace,  # 保存在 workspace/.agent/session 中
                model_selector=config.model_selector, title=workspace.name,
            ),
            tools=ExperimentToolExecutor(workspace),
        )
        try:
            agent.agent_loop(message)
        except Exception:
            # finish_task may already have delivered before the final model reply failed.
            if not result_path.is_file():
                raise
        
        if not result_path.is_file():
            raise ValueError("The agent ended the session without delivering .evotsad/result.json.")
        status = "completed"

    # 交付检查
    result = json.loads(result_path.read_text(encoding="utf-8"))
    metric = result["primary_metric"]
    score = result["metrics"][metric]
    if not result["reflection"].strip():
        raise ValueError("The delivery in result.json has an empty reflection.")
    for key in ("spec_path", "model_path"):
        if not Path(result[key]).is_file():
            raise FileNotFoundError(f"Missing delivery artifact: {result[key]}")
    return status, f"{result['experiment_id']}  {metric}={score}"


def main() -> int:
    """Process the immediate task directories in name order and report their outcomes."""
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("task_root", type=Path, help="Parent directory of the task workspaces")
    parser.add_argument("--max-trials", type=int, required=True, help="Trial budget per task")
    parser.add_argument("--primary-metric", default="VUS-PR")
    parser.add_argument("--model", help="Provider/model selector from the project model configuration")
    args = parser.parse_args()

    task_root = args.task_root.expanduser().resolve()
    if not task_root.is_dir():
        parser.error(f"Expected a directory of tasks: {task_root}")
    if args.max_trials < 1 or not args.primary_metric.strip():
        parser.error("Provide a positive trial budget and a primary metric.")

    workspaces = sorted(
        path for path in task_root.iterdir() if not path.name.startswith(".") and path.is_dir()
    )
    if not workspaces:
        parser.error(f"No task directories found in {task_root}")

    load_dotenv(AGENT_DIR / ".env")
    outcomes = {"completed": [], "skipped": [], "incomplete": []}
    for index, workspace in enumerate(workspaces, start=1):
        print(f"[{index}/{len(workspaces)}] {workspace.name}", flush=True)
        try:
            status, detail = run_task(
                workspace, max_trials=args.max_trials,
                primary_metric=args.primary_metric, model=args.model,
            )
        except Exception as exc:
            # 出错视为 incomplete
            status, detail = "incomplete", str(exc) 
        outcomes[status].append(workspace.name)
        print(f"  {status}: {detail}", flush=True)

    for status, names in outcomes.items():
        print(f"{status} ({len(names)}): {', '.join(names)}")
    return 1 if outcomes["incomplete"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
