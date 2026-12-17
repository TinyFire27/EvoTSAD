# Tool Use

## Time-Series Anomaly Detection Toolkit

The time-series anomaly detection toolkit provides dedicated tools for managing experiments of a task, accessing the knowledge base, training and evaluating candidate pipelines, and reviewing experimental results. Run experiments through the interfaces below. Follow their argument specifications. You can use the tools without knowing how they are implemented.

- `task_init(objective, data, max_trials, primary_metric?, seed?)` initializes a new task with the specified objective, dataset, trial budget, primary metric, and random seed. These settings are shared across all trials in the task. The tool also evaluates five baseline detectors with their default parameters, independently of the trial budget. It returns the task configuration, baseline results, and current stage. Calling this tool again clears the existing task directory and initializes a new task.
- `profile_series()` deterministically computes a set of numerical features from the active task's time-series dataset, saves them to a JSON file, and returns their values. It also generates an overview plot of the full time series and a plot showing close-ups of representative anomaly events, then returns the paths to both plots.
- `query_knowledge_base(name)` retrieves the detailed documentation for a detector or preprocessor. Set `name` to the exact component name listed in the knowledge base catalog. When building or tuning a candidate pipeline, consult the `Hyperparameters` section to learn which hyperparameters the component accepts, their default values, and what each one controls.
- `run_trial(pipeline, reason?)` is the entry point for each trial. Once you have chosen the components, ordered the preprocessing steps, and set the detector parameters, submit one candidate for training and evaluation through `pipeline`. Use the optional `reason` to state what you want to test. The tool trains the pipeline using the task settings, then scores and evaluates it on `data.eval`. A successful evaluation counts as one trial. The result includes the trial metrics, budget progress, and the best trial so far. `spec_path` points to the configuration file, and `experiment_dir` is the directory containing that file and the trained model, scores, metrics, and manifest.
- `get_history()` returns all successful trials in `trial_history`, in recorded order. The field is `[]` before the first successful trial.
- `get_experiment(experiment_id)` returns the matching history entry in `experiment`. Use its exact ID, such as `exp-002`, to inspect its spec, rationale, metrics, and artifact paths.
- `get_best_experiment()` returns the full history entry with the highest primary metric in `best_experiment`. Ties select the earliest recorded trial. The field is `null` before the first successful trial.
- `finish_task(memories)` delivers the best successful trial and closes the task to further trials. Record 1 to 5 structured memories from the completed task. Each memory has `title`, `condition`, `content`, `detectors`, and `evidence`. `detectors` is a list of detector class names and can be empty for a general lesson. `evidence` lists the relevant trial or baseline IDs. The tool writes the delivery to `result.json`, the memories to `memories.json`, and returns both paths. Retrying returns the original delivery.

## How to Specify a `pipeline`

`pipeline` describes the candidate detection pipeline you submit to `run_trial` for training and evaluation in an experiment. It specifies the preprocessors, the detector, and the hyperparameter settings for each component.

Specify `pipeline` as an array of components in execution order, with zero or more preprocessors followed by exactly one detector. Use a one-element array even when the detector is the only component.

Each element in the array represents one component and has two fields.

- `class` is the component's exact `name` in the knowledge base catalog.
- `params` is an optional object that maps hyperparameter names to their values. Unspecified hyperparameters use the component's defaults. You can omit `params` when using all default settings.

Use `query_knowledge_base` to retrieve each component's documentation. Consult the `Hyperparameters` section for parameter names and guidance on choosing values. The detector's `Preprocessing` section can help you select preprocessing steps. Recommended steps run only if you explicitly include them in `pipeline`.

### Example

This candidate pipeline applies second-order differencing to the input series with `Differencer`, standardizes the result with `StandardScaler`, and then uses `KANAD` with three cosine harmonics to detect anomalies.

```json
{
  "pipeline": [
    { "class": "Differencer", "params": { "order": 2 } },
    { "class": "StandardScaler" },
    { "class": "KANAD", "params": { "order": 3 } }
  ],
  "reason": "Test whether a second differencing pass improves detection while keeping KANAD's three cosine harmonics fixed."
}
```

Both `Differencer` and `KANAD` have a hyperparameter named `order`. It controls the number of differencing passes in `Differencer` and the number of cosine harmonics in `KANAD`. Each component sets its own value in `params`. `StandardScaler` uses its defaults.

## General Workspace Tools

- `bash(command)` runs a command in the workspace. Use it to inspect data or to write and run analysis scripts.
- `read_file(path)` reads a UTF-8 text file in the workspace. Check `truncated` to see whether the tool returned only part of the file.
- `read_image(path)` displays a PNG, JPEG, or WebP image from the workspace.
- `write_file(path, content)` creates a UTF-8 text file in the workspace.
- `edit_file(path, old_text, new_text)` replaces `old_text` with `new_text` in an existing UTF-8 workspace file.
