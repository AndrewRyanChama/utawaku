import math
from dataclasses import dataclass

import numpy as np

EPSILON = 1e-12


@dataclass(frozen=True)
class TimeSpan:
    start_seconds: float
    end_seconds: float


@dataclass(frozen=True)
class CleanupConfig:
    # Rounded empirical duration range and mean from annotated music spans.
    duration_min: float = 90.0
    duration_max: float = 330.0
    duration_mean: float = 232.0
    blip_seconds: float = 2.0
    edge_anchor_seconds: float = 60.0
    edge_gap_seconds: float = 2.0
    music_threshold: float = 0.5
    duration_penalty: float = 120.0
    span_cost: float = 12.0
    count_penalty: float = 8.0
    count_radius: int = 2
    grid_seconds: float = 0.5

    def __post_init__(self) -> None:
        values = vars(self)
        if not all(math.isfinite(value) for value in values.values()):
            raise ValueError("Cleanup settings must be finite")
        if not 0 < self.duration_min <= self.duration_mean <= self.duration_max:
            raise ValueError(
                "Expected 0 < duration_min <= duration_mean <= duration_max"
            )
        if not 0 < self.music_threshold < 1 or self.grid_seconds <= 0:
            raise ValueError(
                "Expected 0 < music_threshold < 1 and grid_seconds > 0"
            )
        nonnegative = (
            "blip_seconds", "edge_anchor_seconds", "edge_gap_seconds",
            "duration_penalty", "span_cost", "count_penalty", "count_radius",
        )
        if any(values[name] < 0 for name in nonnegative) or not isinstance(
            self.count_radius, int
        ):
            raise ValueError(
                "Costs and cleanup thresholds must be nonnegative; "
                "count_radius must be an integer"
            )


@dataclass(frozen=True)
class CleanupResult:
    spans: tuple[TimeSpan, ...]
    estimated_count: float
    # Count selection and retained bounds describe the DP, before local snapping.
    count_scores: tuple[tuple[int, float], ...]
    retained_start: float
    retained_end: float


def true_runs(mask: np.ndarray) -> np.ndarray:
    """Return half-open intervals, including runs touching either array edge."""
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)


def duration_cost(lengths: np.ndarray, config: CleanupConfig) -> np.ndarray:
    """Flat within the expected range, quadratic outside it (no hard cutoff)."""
    shortfall = (
        np.maximum(0.0, config.duration_min - lengths) / config.duration_min
    )
    excess = np.maximum(0.0, lengths - config.duration_max) / config.duration_max
    return config.duration_penalty * (shortfall**2 + excess**2)


def snap_span_boundaries(
    spans: tuple[TimeSpan, ...],
    frame_edges: np.ndarray,
    music_integral: np.ndarray,
) -> tuple[TimeSpan, ...]:
    """Snap ordered, disjoint spans within +/-0.5s of each DP boundary.

    Leave a boundary unchanged if it is <=1s from any other original boundary,
    or <=0.5s from either audio edge. The remaining windows cannot overlap, so
    each boundary can be optimized independently without changing span order.
    Starts minimize cumulative (music - non-music); ends maximize it. Durations
    weight the evidence, including partially covered frames. Ties prefer the
    original position, then its closest alternative.
    """
    if not spans:
        return spans

    boundaries = np.array(
        [
            boundary
            for span in spans
            for boundary in (span.start_seconds, span.end_seconds)
        ],
        dtype=np.float64,
    )
    separations = np.diff(boundaries)
    nearest = np.minimum(np.r_[np.inf, separations], np.r_[separations, np.inf])
    duration = float(frame_edges[-1])
    eligible = (
        (nearest > 1.0 + EPSILON)
        & (boundaries > 0.5 + EPSILON)
        & (duration - boundaries > 0.5 + EPSILON)
    )
    snapped = boundaries.copy()
    for index in np.flatnonzero(eligible):
        original = boundaries[index]
        left, right = original - 0.5, original + 0.5
        first = np.searchsorted(frame_edges, left, side="left")
        last = np.searchsorted(frame_edges, right, side="right")
        # Agreement is piecewise linear, so its maximum lies at a frame edge
        # or a search-window endpoint. Retain the original candidate for ties.
        candidates = np.unique(
            np.r_[left, frame_edges[first:last], original, right]
        )
        covered_music = np.interp(candidates, frame_edges, music_integral)
        original_music = np.interp(original, frame_edges, music_integral)
        signed_evidence = 2.0 * (covered_music - original_music) - (
            candidates - original
        )
        scores = -signed_evidence if index % 2 == 0 else signed_evidence
        best = np.flatnonzero(
            np.isclose(scores, scores.max(), rtol=0.0, atol=1e-9)
        )
        closest = best[np.argmin(np.abs(candidates[best] - original))]
        snapped[index] = candidates[closest]

    return tuple(
        TimeSpan(float(start), float(end))
        for start, end in snapped.reshape(-1, 2)
    )


def optimize_spans(
    prediction_ids: np.ndarray,
    music_id: int,
    duration_seconds: float,
    frame_duration_seconds: float,
    config: CleanupConfig = CleanupConfig(),
) -> CleanupResult:
    """Jointly choose span count and placement without consulting annotations.

    Each candidate interval earns music seconds minus covered non-music seconds,
    a duration cost, and a per-span cost. For every plausible count, a dynamic
    program finds the globally optimal ordered, disjoint set of intervals on
    the candidate grid. A weak quadratic count prior selects among these optima,
    then isolated boundaries snap to better raw-frame agreement locally.
    """
    empty = CleanupResult((), 0.0, ((0, 0.0),), 0.0, 0.0)
    if not math.isfinite(duration_seconds) or duration_seconds < 0:
        raise ValueError("Duration must be finite and nonnegative")
    if not math.isfinite(frame_duration_seconds) or frame_duration_seconds <= 0:
        raise ValueError("Frame duration must be finite and positive")
    if prediction_ids.ndim != 1:
        raise ValueError("Expected one-dimensional frame predictions")
    if duration_seconds == 0:
        return empty
    # Integrate frame occupancy exactly, including a partial final frame/bin.
    raw = (prediction_ids == music_id).astype(float)
    frame_edges = np.minimum(
        np.arange(len(raw) + 1) * frame_duration_seconds, duration_seconds
    )
    if frame_edges[-1] < duration_seconds - 1e-6:
        raise ValueError("Prediction frames do not cover the recording duration")
    frame_integral = np.r_[0.0, np.cumsum(raw * np.diff(frame_edges))]
    edges = np.minimum(
        np.arange(math.ceil(duration_seconds / config.grid_seconds) + 1)
        * config.grid_seconds,
        duration_seconds,
    )
    widths = np.diff(edges)
    music_seconds = np.diff(np.interp(edges, frame_edges, frame_integral))
    occupancy = music_seconds / widths
    active = occupancy >= 0.5

    # 1. Greedily peel weak runs off both edges until a sustained anchor remains.
    # Do not assume a fixed intro/outro length, or use annotated boundaries.
    # Group briefly interrupted runs for ANCHOR DETECTION ONLY. A real first or
    # last song need not contain 60 completely uninterrupted music seconds.
    groups: list[tuple[int, int, float]] = []
    for start, end in true_runs(active):
        support = float(np.sum(widths[start:end]))
        if groups and (
            edges[start] - edges[groups[-1][1]] <= config.edge_gap_seconds
        ):
            first, _, previous_support = groups[-1]
            groups[-1] = (first, end, previous_support + support)
        else:
            groups.append((start, end, support))
    anchors = [
        (start, end)
        for start, end, support in groups
        if support >= config.edge_anchor_seconds
    ]
    if not anchors:
        return empty
    left, right = anchors[0][0], anchors[-1][1]
    occupancy[:left] = 0.0
    occupancy[right:] = 0.0

    # 2. Remove only short POSITIVE runs. Never close negative gaps: even nearby
    # songs can have a ~6-second gap, which must remain visible to the optimizer.
    for start, end in true_runs(occupancy >= 0.5):
        if edges[end] - edges[start] < config.blip_seconds:
            occupancy[start:end] = 0.0

    # 3. Estimate the count after removing edge noise and tiny blips.
    estimated_count = float(np.sum(occupancy * widths) / config.duration_mean)
    # All evidence transitions plus a sparse regular grid allow both natural
    # boundaries and splitting/extension under the soft duration penalty.
    transitions = np.flatnonzero(
        np.diff(np.r_[False, occupancy >= config.music_threshold, False])
    )
    indices = np.unique(
        np.r_[left, right, transitions, np.arange(left, right + 1, 5)]
    )
    indices = indices[(indices >= left) & (indices <= right)]
    times = edges[indices]
    evidence = (occupancy - config.music_threshold) / (
        1.0 - config.music_threshold
    )
    integral = np.r_[0.0, np.cumsum(evidence * widths)][indices]
    spans, count_scores = assign_spans(times, integral, estimated_count, config)
    # 4. Refine only isolated boundaries using the original, unsmoothed frames.
    spans = snap_span_boundaries(spans, frame_edges, frame_integral)
    return CleanupResult(
        spans, estimated_count, count_scores,
        float(edges[left]), float(edges[right]),
    )


def assign_spans(
    times: np.ndarray,
    integral: np.ndarray,
    estimated_count: float,
    config: CleanupConfig,
) -> tuple[tuple[TimeSpan, ...], tuple[tuple[int, float], ...]]:
    """Exact fixed-count interval scheduling, followed by count-prior selection.

    D[k, e] = max(D[k, e-1], max_s(D[k-1, s-1] + interval_score(s, e))).
    Prefix maxima vectorize the skip branch; backpointers recover the winner.
    Complexity is O(K * B**2) time and O(B**2 + K * B) memory for B candidate
    boundaries and K span counts. Evidence binning limits B for long recordings.
    """
    center = max(1, round(estimated_count))
    counts = range(
        max(1, center - config.count_radius), center + config.count_radius + 1
    )
    # Rows are interval ends, columns interval starts. No maximum duration is
    # imposed: long intervals remain legal, with an increasing soft penalty.
    lengths = times[:, None] - times[None, :]
    interval_scores = (
        integral[:, None] - integral[None, :]
        - duration_cost(lengths, config) - config.span_cost
    )
    interval_scores[lengths <= 0.0] = -np.inf

    # Require at least one evidence bin between distinct spans. The predecessor
    # lookup is strict, so touching intervals cannot represent separate songs.
    predecessor = np.arange(len(times)) - 1
    previous = np.zeros(len(times))
    back_starts = []
    back_ends = []
    count_scores = [(0, -config.count_penalty * estimated_count**2)]
    best_count, best_score = 0, count_scores[0][1]
    for count in range(1, counts.stop):
        before_start = previous[np.maximum(predecessor, 0)].copy()
        before_start[0] = 0.0 if count == 1 else -np.inf
        candidates = interval_scores + before_start[None, :]
        starts = np.argmax(candidates, axis=1)
        ending_scores = candidates[np.arange(len(times)), starts]
        prefix_scores = np.maximum.accumulate(ending_scores)
        # Track the end that attained each prefix maximum (stable on ties).
        improved = ending_scores > np.r_[-np.inf, prefix_scores[:-1]]
        ends = np.maximum.accumulate(
            np.where(improved, np.arange(len(times)), -1)
        )
        back_starts.append(starts)
        back_ends.append(ends)
        previous = prefix_scores
        if count in counts:
            score = float(
                prefix_scores[-1]
                - config.count_penalty * (count - estimated_count)**2
            )
            count_scores.append((count, score))
            if score > best_score:
                best_count, best_score = count, score

    spans = []
    end_index = len(times) - 1
    for count in range(best_count, 0, -1):
        chosen_end = back_ends[count - 1][end_index]
        chosen_start = back_starts[count - 1][chosen_end]
        spans.append(TimeSpan(float(times[chosen_start]), float(times[chosen_end])))
        end_index = predecessor[chosen_start]
    return tuple(reversed(spans)), tuple(count_scores)
