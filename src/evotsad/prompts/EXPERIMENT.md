# Experiment Protocol

## Initialize the Task

Confirm the user's objective, data paths, and maximum number of trials. Then call `task_init` once to initialize a new task and create its `.evotsad/` directory and task files. The tool automatically trains five baseline detectors on `data.train` using their default parameters and reports their metrics on `data.eval`. Use these metrics as reference for subsequent trials. The full trial budget remains available after this step. Call `task_init` again only to start a new task or intentionally reset the current one, since it clears the existing task directory.

### Data Requirements

The tools accept time-series data in CSV format only.

- `data.train` is required. Use it to train detectors and analyze the series.
- `data.val` is an optional validation segment for models that support validation or early stopping during training. If the user has not provided one and you determine that it is needed, you may split off the final portion of the training series for validation.
- `data.eval` is the evaluation segment for comparing candidate pipelines across trials. It must be a different CSV file from `data.train` and must contain a `label` column.

## Profile the Time Series

After `task_init` succeeds, use `bash` to profile `data.train` before submitting the first trial. The goal is to identify properties of the series that can guide your choice of preprocessing, detector, or hyperparameters. Choose analyses relevant to the series and the task objective. Use `write_file` to save your findings to `.evotsad/profile.json` in the following format. Replace the field descriptions with actual values and include at least one observation.

```json
{
  "length": "Integer. Total number of rows in data.train.",
  "missing_ratio": "Number between 0 and 1. Fraction of rows where value is missing.",
  "observations": [
    {
      "finding": "A property or pattern you observed in the series.",
      "evidence": "A measurement or specific feature of the data that supports the finding.",
      "implication": "What the finding suggests about preprocessing, detector choice, or hyperparameters, and why."
    }
  ]
}
```

During the experiment, you can revisit the series and use `edit_file` to update `profile.json` as new evidence emerges.

## Run and Refine Candidate Pipelines

1. **Propose the first pipeline.** Use the observations in `.evotsad/profile.json` and the baseline scores from `task_init` to choose preprocessing steps, a detector, and its parameters. In `reason`, explain what you want this trial to test.
2. **Run a trial.** Pass the candidate as the `pipeline` argument to `run_trial`. The tool trains and evaluates the complete pipeline. A short `reason` is recommended to explain why the candidate is worth trying or what you want to test in this trial.
3. **Choose the next trial.** Review the current trial's metrics and the best trial so far. Consider the candidates you have already evaluated. You can tune a promising detector's core hyperparameters, revise the preprocessing steps, or try another detector family. Base each change on an observed characteristic of the series or a result from a previous trial.
4. **Handle failures.** If a tool returns a correctable error, use the error message to revise the candidate and resubmit it under the same task. Only successful evaluations count against the trial budget.

## Extract Task Memories and Deliver

Stop running trials when the trial budget is exhausted, the agreed target is reached, or the user asks you to stop. If no trial succeeds, explain the outcome and do not call `finish_task`.

After completing the experiment, call `finish_task(memories)` to end the task, deliver the best-performing pipeline, and summarize 1 to 5 memories from the complete task trace that are most likely to guide future tasks.

Memories must capture generalizable and genuinely useful lessons. Each memory should connect the conditions, the experiment decision, the observed result, and the recommended action for a future task.

Each memory contains:

- `title`: Short name of the lesson.
- `condition`: Time-series, anomaly, or experiment condition where it applies.
- `content`: Observed result and recommended action.
- `detectors`: Relevant detector class names, or `[]` for a general lesson.
- `evidence`: Supporting trial or baseline IDs.

Useful memories may include:

- **Time-series-to-pipeline relationships.** How measurable time-series or anomaly characteristics map to useful preprocessing, detector families, window scales, or other pipeline settings.
- **Detector suitability.** Which detectors perform well or poorly under specific time-series and anomaly conditions.
- **Hyperparameter response.** Which parameters materially affect a detector, useful search ranges, and tuning advice supported by the trials.
- **Search signals.** Feedback patterns that indicate continuing to tune, switching detector families or preprocessing, or stopping a search branch.

Reference example only:

```json
{
  "title": "Search pred_len before increasing model capacity",
  "condition": "Periodic series with contiguous anomalies",
  "content": "Increasing pred_len from 1 to 10 improved VUS-PR, while 20 declined. Similar tasks should search this parameter before expanding network capacity.",
  "detectors": ["LSTMAD"],
  "evidence": ["exp-002", "exp-004", "exp-005"]
}
```

## Workspace and Experiment Artifacts

The experiment tools automatically manage task artifacts, including those from each trial, under task directory `.evotsad/` in the current workspace. You create and maintain the series profile at `.evotsad/profile.json`.

```text
.evotsad/
├── task.json                    # Configuration shared by all trials
├── baselines.json               # Default-parameter baseline scores and any errors, written by task_init
├── profile.json                 # Training-series profile created and updated by the agent
├── history.jsonl                # Rationale, metrics, and artifact paths for each successful trial
├── result.json                  # Best pipeline ID, pipeline, metrics, and model path
├── memories.json                # 1 to 5 structured memories extracted from the task
└── experiments/                 # Per-trial directories
    └── exp-001/                 # Automatically assigned, unique trial ID
        ├── spec.json            # Configuration used to run this trial
        ├── model.zip            # Trained detector or pipeline
        ├── scores.csv           # Pointwise anomaly scores on data.eval
        ├── metrics.json         # Evaluation metrics for this trial
        └── manifest.json        # Completion time and file names relative to this directory
```

The returned `experiment_dir` is the trial directory itself. Use `get_history()` to compare earlier candidates, `get_experiment(experiment_id)` to revisit one, and `get_best_experiment()` to retrieve the current leader with its full spec.
