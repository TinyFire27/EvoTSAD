# Experiment Protocol

When the user provides a time-series dataset and experiment budget, develop an anomaly detector or detection pipeline under this protocol. The experiment has five phases: task initialization, time series profiling, exploration, exploitation, and finishing with task-memory extraction.

## 1. Initialize the task

Confirm the objective, data paths, primary metric, and maximum number of trials. Then call `task_init` once. It creates task directory `.evotsad/` and files, automatically trains five baseline detectors on `data.train` using their default parameters and reports their metrics on `data.eval`, and returns the baseline metrics, the formal trial budget, and the current stage.

Baseline evaluations are reference results. They do not consume the formal trial budget. Call `task_init` again only to start a new task or intentionally reset the current one, since it clears the existing task directory.

### Data Requirements

The tools accept time-series data in CSV format only.

- `data.train` is required. Use it to train detectors and analyze the series.
- `data.val` is an optional validation segment for models that support validation or early stopping during training. 
- `data.eval` is the evaluation segment for comparing candidate pipelines across trials. It must be a different CSV file from `data.train` and must contain a `label` column.

## 2. Profile the Time Series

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

## 3. Exploration stage

The full trial budget is divided into two stages, exploration and exploitation. `task_init` returns `exploration_trials`, which specifies the number of trials allocated to the exploration stage. The program determines this value from its preset exploration ratio and the total trial budget. After `exploration_trials` successful trials are completed, the remaining trials belong to the exploitation stage.

The goal in the exploration stage is to cover distinct detector classes before spending trials on detailed tuning. For every exploration trial:

1. Choose a detector that is not in the baseline results and has not appeared in a successful trial already.
2. You may add reasonable preprocessors to form the candidate pipeline, but the detector itself must be new to the covered set.
3. State the reason for the candidate in `reason`.
4. Submit the candidate with `run_trial`.

Pay attention to the following rules:

1. If the selected detector is already in the covered set, `run_trial` rejects the trial request. The experiment is not executed and no trial budget is consumed. The tool returns the current exploration progress and the covered detectors. Choose a detector outside the reported covered set and submit the trial again.
2. The exploration gate constrains only detector class coverage. It does not restrict the choice of preprocessors or detector parameters.
3. After the last exploration trial is completed successfully, the system automatically switches to exploitation. The `run_trial` response will also report the stage information.

## 4. Exploitation stage

The system automatically switches to exploitation stage when the final exploration trial succeeds. Use the remaining budget to build on the exploration results and find a detector or pipeline that has higher detection performance.

1. Use the time series profile, baseline scores, and previous trial results to choose a detector worth testing. Any detector class is eligible in this stage.
2. You can tune the detector’s hyperparameters or change its preprocessing steps. For every trial, state what you want to test and why in reason.
3. Submit the candidate pipeline with run_trial. Compare its score with those of relevant earlier configurations and the best trial so far. Use that comparison to decide whether to continue tuning, adjust preprocessing, or switch detectors.

## 5. Finish and extract task memories

Stop running trials when the trial budget is exhausted, the agreed target is reached, or the user asks you to stop. Then call `finish_task(memories)` to end the task, deliver the best-performing pipeline, and summarize 1 to 5 memories from the complete task trace that are most likely to guide future tasks. If no trial succeeds, explain the outcome and do not call `finish_task`.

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

## Workspace and experiment artifacts

The experiment tools automatically manage task artifacts, including those from each trial, under task directory `.evotsad/` in the current workspace.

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
