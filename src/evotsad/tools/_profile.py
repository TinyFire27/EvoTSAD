import numpy as np
from pathlib import Path


def summarize_series(x: np.ndarray, labels: np.ndarray) -> dict:
    """Summarize training observations and contiguous events in binary evaluation labels."""
    if not x.size or not labels.size:
        raise ValueError("data.train and data.eval must both contain observations.")
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("eval_labels must contain only 0 and 1.")

    n = len(x)
    t = np.arange(n)
    valid = np.isfinite(x)
    observed = x[valid]
    adjacent = valid[:-1] & valid[1:]
    left, right = x[:-1][adjacent], x[1:][adjacent]

    median = float(np.median(observed)) if observed.size else None
    iqr = (
        float(np.percentile(observed, 75) - np.percentile(observed, 25))
        if observed.size
        else None
    )
    trend = lag1 = volatility = period = strength = None
    difference_std_ratio = skewness = kurtosis = None
    if observed.size and np.ptp(observed) > 0:
        trend = float(np.corrcoef(t[valid], observed)[0, 1])
        if left.size and np.ptp(left) > 0 and np.ptp(right) > 0:
            lag1 = float(np.corrcoef(left, right)[0, 1])
        if left.size:
            difference_std_ratio = float(np.std(right - left) / np.std(observed))

        standardized = (observed - observed.mean()) / observed.std()
        skewness = float(np.mean(standardized**3))
        kurtosis = float(np.mean(standardized**4) - 3)

        # Preserve time spacing for block statistics and autocorrelation.
        filled = np.interp(t, t[valid], observed)
        if n >= 16:
            block_std = np.array([block.std() for block in np.array_split(filled, 8)])
            if block_std.mean() > 0:
                volatility = float(block_std.std() / block_std.mean())

        # Remove the linear trend, then compute the zero-padded autocorrelation.
        time = t - t.mean()
        residual = filled - filled.mean()
        residual -= time * (time @ residual) / (time @ time)
        max_period = n // 3  # Require at least three cycles in the training series.
        if max_period >= 2 and residual.std() > 0:
            spectrum = np.fft.rfft(residual, n=2 * n)
            acf = np.fft.irfft(np.abs(spectrum) ** 2)[: max_period + 2]
            acf /= acf[0]

            peaks = np.flatnonzero((acf[1:-1] > acf[:-2]) & (acf[1:-1] >= acf[2:])) + 1
            peaks = peaks[peaks >= 2]
            if peaks.size:
                period = int(peaks[np.argmax(acf[peaks])])
                strength = float(acf[period])

    edges = np.diff(labels.astype(int), prepend=0, append=0)
    lengths = np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)
    return {
        "series_features": {
            "length": n,
            "missing_ratio": float((~valid).mean()),
            "min": float(observed.min()) if observed.size else None,
            "max": float(observed.max()) if observed.size else None,
            "mean": float(observed.mean()) if observed.size else None,
            "std": float(observed.std()) if observed.size else None,
            "median": median,
            "iqr": iqr,
            "trend_correlation": trend,
            "lag1_autocorrelation": lag1,
            "difference_std_ratio": difference_std_ratio,
            "skewness": skewness,
            "kurtosis": kurtosis,
            "dominant_period": period,
            "period_strength": strength,
            "volatility_variation": volatility,
            "flat_ratio": float((left == right).mean()) if left.size else None,
        },
        "anomaly_features": {
            "anomaly_ratio": float(labels.mean()),
            "event_count": int(lengths.size),
            "event_length_min": int(lengths.min()) if lengths.size else None,
            "event_length_median": float(np.median(lengths)) if lengths.size else None,
            "event_length_max": int(lengths.max()) if lengths.size else None,
        },
    }


def save_profile_plots(
    train: np.ndarray,
    evaluation: np.ndarray,
    labels: np.ndarray,
    output_dir: Path,
    val_values: np.ndarray | None = None,
) -> dict[str, Path]:
    """Plot the full series and up to three labeled events in evaluation coordinates."""
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    blue, red, gray = "#23598b", "#d53e3e", "#64748b"
    parts = [("Train", train, "#087e73")]
    if val_values is not None and len(val_values):
        parts.append(("Val", val_values, "#b4740e"))
    parts.append(("Eval", evaluation, blue))
    full_values = np.concatenate([values for _, values, _ in parts])
    eval_offset = len(full_values) - len(evaluation)

    edges = np.diff(labels.astype(int), prepend=0, append=0)
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)
    lengths = ends - starts

    figure = Figure(figsize=(12, 4), layout="constrained")
    overview = figure.subplots()
    split_handles = []
    offset = 0
    for i, (name, values, color) in enumerate(parts):
        if offset:
            overview.axvline(offset - 0.5, color=gray, linestyle="--", lw=0.9)
        # Join the trace across split boundaries.
        left, right = max(0, offset - 1), offset + len(values)
        overview.plot(np.arange(left, right), full_values[left:right], color=color, lw=0.9)
        split_handles.append(Line2D([], [], color=color, lw=3, label=f"{name} ({len(values):,})"))

        # Keep narrow splits identifiable without letting their labels overlap.
        center = (offset + right) / (2 * len(full_values))
        label_x = np.clip(center, 0.03 + i * 0.055, 0.97 - (len(parts) - i - 1) * 0.055)
        overview.annotate(
            name, xy=(center, 1), xycoords="axes fraction",
            xytext=(label_x, 1.04), textcoords="axes fraction",
            ha="center", va="bottom", color=color, weight="bold",
            arrowprops=dict(arrowstyle="-", color=color) if label_x != center else None,
        )
        overview.plot(
            [offset - 0.5, right - 0.5], [1, 1], transform=overview.get_xaxis_transform(),
            color=color, lw=3, solid_capstyle="butt", clip_on=False,
        )
        offset = right
    event_count = "1 event" if len(starts) == 1 else f"{len(starts)} events"
    overview.set_title(f"Series overview  ·  {event_count}", loc="left", weight="bold", pad=36)
    overview.set_xlim(-0.5, len(full_values) - 0.5)
    overview.set_xlabel("Full-series index")

    # Bounds use evaluation indices. Only the overview needs a horizontal offset.
    views = [(overview, 0, len(evaluation), eval_offset)]
    if lengths.size:
        distance = np.abs(lengths - np.median(lengths))
        selected = np.sort(np.argsort(distance, kind="stable")[:3])
        anomaly_figure = Figure(figsize=(12, max(3, 2.6 * len(selected))), layout="constrained")
        axes = anomaly_figure.subplots(len(selected), 1, squeeze=False)[:, 0]
        for axis, index in zip(axes, selected):
            start, end = int(starts[index]), int(ends[index])
            # Shift the whole window at a boundary to preserve its total length.
            width = min(len(evaluation), max(256, 3 * (end - start)))
            left = min(max(0, (start + end - width) // 2), len(evaluation) - width)
            right = left + width
            axis.plot(np.arange(left, right), evaluation[left:right], color=blue, lw=1.1)
            views.append((axis, left, right, 0))
            axis.set_xlim(left - 0.5, right - 0.5)
            location = f"{start:,}" if end == start + 1 else f"{start:,}–{end - 1:,}"
            axis.set_title(f"Event {index + 1}  ·  Eval index {location}", loc="left", weight="bold", pad=10)
        axes[-1].set_xlabel("Evaluation index")
    else:
        anomaly_figure = Figure(figsize=(12, 3))
        axis = anomaly_figure.subplots()
        axis.text(0.5, 0.5, "No labeled anomaly event", ha="center", va="center")
        axis.set_axis_off()

    point = Line2D([], [], marker="o", linestyle="none", color=red, markersize=8, label="Single-point anomaly")
    band = dict(facecolor=red + "29", edgecolor=red + "99", lw=0.7)
    interval = Patch(**band, label="Anomaly interval")
    local_handles = [Line2D([], [], color=blue, lw=3, label="Eval")]
    for axis, left, right, offset in views:
        handles = split_handles if axis is overview else local_handles
        for event in np.flatnonzero((starts < right) & (ends > left)):
            a, b = max(left, starts[event]), min(right, ends[event])
            if lengths[event] == 1:
                if point not in handles:
                    handles.append(point)
                axis.scatter(offset + a, evaluation[a], color=red, edgecolors="white", s=48, zorder=3)
            else:
                if interval not in handles:
                    handles.append(interval)
                axis.axvspan(offset + a - 0.5, offset + b - 0.5, **band)
                axis.plot(offset + np.arange(a, b), evaluation[a:b], color=red, lw=1.2)
        axis.set_ylabel("Value")
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="#e2e8ed", linewidth=0.7)
        axis.spines[:].set_visible(False)
        axis.tick_params(length=0, colors="#425466", labelsize=9)
        axis.margins(y=0.1)

    legend = dict(loc="lower right", frameon=False, columnspacing=1.4, prop={"weight": "bold", "size": 10})
    overview.legend(handles=split_handles, bbox_to_anchor=(1, 1.105), ncol=len(split_handles), **legend)
    if lengths.size:
        axes[0].legend(handles=local_handles, bbox_to_anchor=(1, 1), ncol=len(local_handles), **legend)

    overview_path = output_dir / "series_overview.png"
    anomaly_path = output_dir / "anomaly_segments.png"
    figure.savefig(overview_path, dpi=150)
    anomaly_figure.savefig(anomaly_path, dpi=150)
    return {"overview": overview_path, "anomaly_segments": anomaly_path}
