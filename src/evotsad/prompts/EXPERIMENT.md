# Experiment Protocol

When the user provides a time-series dataset and a trial budget, follow this protocol to develop an anomaly detector or detection pipeline. The five phases of the task are initialization, time series profiling, exploration, exploitation, and final delivery with task memory extraction.

## 1. Initialize the task

Confirm the objective, data paths, primary metric, and maximum number of trials. Then call `task_init` once. It creates task directory `.evotsad/` and files, automatically trains five baseline detectors on `data.train` using their default parameters and reports their metrics on `data.eval`, and returns the baseline metrics, the formal trial budget, and the current stage.

Baseline evaluations are reference results. They do not consume the formal trial budget. Call `task_init` again only to start a new task or intentionally reset the current one, since it clears the existing task directory.

### Data Requirements

The tools accept time-series data in CSV format only.

- `data.train` is required. Use it to train detectors and analyze the series.
- `data.val` is an optional validation segment for models that support validation or early stopping during training. 
- `data.eval` is the evaluation segment for comparing candidate pipelines across trials. It must be a different CSV file from `data.train` and must contain a `label` column.

## 2. Profile the Time Series

After `task_init` succeeds and before submitting the first trial, analyze the target time series to understand its normal behavior, how anomalies appear, and any other notable characteristics. Use these findings to guide your subsequent choices of preprocessors, detectors, and hyperparameters.

Follow these steps to profile the time series.

1. Call `profile_series()` to deterministically compute basic statistics for `data.train` and numerical summaries of labeled anomaly events in `data.eval`.
2. Use `read_image` to inspect both the full series (`overview_plot`) and close-ups of representative anomaly events (`anomaly_plot`). Combine the plots with the numerical features to identify normal patterns and how labeled events deviate from them.
3. You are encouraged to use `bash` to test your interpretations or explore aspects of the series that remain unclear. Let the available evidence and the task objective guide any further analysis.
4. Summarize your findings in a semantic profile. Use `edit_file` to add a top-level `semantic_profile` object to `.evotsad/profiling/series_profiling.json`, preserving the existing numerical features.

Include the following three fields in `semantic_profile`.

- `normal_pattern` (string) describes how the series behaves under normal conditions, including trends, periodicity, variability, and other characteristic patterns.
- `anomaly_pattern` (string) describes how labeled anomaly events differ from normal behavior. If you observe multiple anomaly patterns, describe each one separately within this string.
- `additional_findings` (array of strings) records other useful findings, one per entry. Use `[]` if there are none.

Ground the semantic profile in observations and analysis. Avoid unsupported inferences. Keep the profile focused on the time series itself and leave experimental decisions, such as detector selection and hyperparameter settings, for later stages.

## 3. Exploration stage

The trial budget is divided between exploration and exploitation. Use `task.exploration_trials` in the `task_init` response to determine how many successful trials are allocated to exploration. The remaining trials are allocated to exploitation.

The goal in the exploration stage is to cover distinct detector classes before spending trials on detailed tuning. For every exploration trial:

1. Exclude detectors listed in the baseline results or used in previous successful trials. Use the knowledge base catalog to compare how the remaining detectors model the series and score anomalies. Choose one based on the task objective, time series profile, baseline scores, and results so far.
2. Use `query_knowledge_base` to review the selected detector's mechanism, recommended preprocessing, and hyperparameters. Consult the documentation for any preprocessors you select and configure the candidate pipeline.
3. In `reason`, explain why you chose this candidate and what you want to test.
4. Submit the candidate with `run_trial`.

Pay attention to the following rules:

1. If the selected detector is already in the covered set, `run_trial` rejects the trial request. The experiment is not executed and no trial budget is consumed. The tool returns the current exploration progress and the covered detectors. Choose a detector outside the reported covered set and submit the trial again.
2. The exploration gate constrains only detector class coverage. It does not restrict the choice of preprocessors or detector parameters.
3. After the last exploration trial is completed successfully, the system automatically switches to exploitation. The `run_trial` response will also report the stage information.

## 4. Exploitation stage

The system automatically switches to exploitation stage when the final exploration trial succeeds. Use the remaining budget to build on the exploration results and find a detector or pipeline that has higher detection performance.

1. Use the time series profile, baseline scores, and previous trial results to decide whether to tune hyperparameters, adjust preprocessing, or switch detectors. Any detector class is eligible in this stage.
2. Consult the component documentation from `query_knowledge_base` to identify which settings control the behavior you want to change. In `reason`, explain what you want to test and why.
3. Submit the candidate pipeline with `run_trial`. Compare its score with those of relevant earlier configurations and the best trial so far. Use that comparison to decide what to try next.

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
├── profiling/
│   ├── series_profiling.json    # Numerical features and the agent's semantic profile
│   ├── series_overview.png      # Full series with split boundaries and labeled events
│   └── anomaly_segments.png     # Up to three windows with all labeled anomalies in red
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
