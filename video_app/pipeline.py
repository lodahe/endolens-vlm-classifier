"""Bounded-memory video sampling and conservative temporal annotation."""
from itertools import chain, groupby
from bisect import bisect_left
from math import ceil
from time import perf_counter

import av
import numpy as np
from PIL import Image

LOCATIONS = {"cecum", "ileum", "z-line", "pylorus", "retroflex-stomach", "retroflex-rectum"}
CONTEXT = {"bbps-0-1", "bbps-2-3", "impacted-stool", "dyed-resection-margins"}
STEP = 0.25
REPLACE_OFFSETS = (0, -0.10, 0.10, -0.20, 0.20, -0.25, 0.25)
TOP2_GAP = 0.5  # Provisional mean log-probability margin, not a probability.


def samples(path, targets):
    """Yield nearest decoded frames using presentation time, with one frame of lookahead."""
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        frames = (frame for frame in container.decode(stream) if frame.time is not None)
        previous = next(frames, None)
        if previous is None:
            raise ValueError("Video has no timestamped frames.")
        origin = previous.time
        current = next(frames, None)
        for target in targets:
            while current is not None and target >= (previous.time + current.time) / 2 - origin:
                previous, current = current, next(frames, None)
            yield target, round(previous.time - origin, 6), previous


def quality(frame):
    image = frame.to_image()
    gray = np.asarray(image.convert("L").resize((160, 120)), dtype=np.float32)
    # Ignore the outer vignette and common overlays for scoring only.
    gray = gray[12:-12, 24:-24]
    dark = float((gray < 14).mean())
    bright = float((gray > 245).mean())
    laplacian = (gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2]
                 + gray[1:-1, 2:] - 4 * gray[1:-1, 1:-1])
    sharpness = float(laplacian.var())
    return image, max(dark, bright) < 0.96, sharpness


def rank_frame(cache, ranker, time, image, readable):
    if time not in cache:
        top = ranker.rank(image) if readable else []
        cache[time] = {"time": time, "status": "SCORED" if top else "UNREADABLE",
                       "top2": top, "margin": top[0]["score"] - top[1]["score"] if top else None}
    return cache[time]


def finding(label):
    if label in LOCATIONS or label in CONTEXT:
        return None
    return "polyps" if label == "dyed-lifted-polyps" else label


def spans(path, ranker, rate, progress):
    started = perf_counter()
    with av.open(str(path)) as container:
        if not container.streams.video:
            raise ValueError("The file has no video stream.")
        stream = container.streams.video[0]
        duration = (float(stream.duration * stream.time_base) if stream.duration and stream.time_base
                    else float(container.duration or 0) / av.time_base)
    if duration <= 0:
        raise ValueError("Video duration unavailable. Export the clip as MP4 and retry.")
    count = ceil(duration * rate)
    requested = [
        (index / rate, sorted({round(index / rate + offset, 6)
                              for offset in REPLACE_OFFSETS
                              if 0 <= index / rate + offset < duration}))
        for index in range(count)
    ]
    coarse_targets = sorted(set(chain.from_iterable(targets for _, targets in requested)))
    frames = iter(samples(path, coarse_targets))
    buffered = {}
    cache = {}
    coarse = []
    for index, (center, targets) in enumerate(requested):
        buffered = {t: value for t, value in buffered.items() if t >= targets[0]}
        while not buffered or max(buffered) < targets[-1]:
            target, time, frame = next(frames)
            if target in buffered:
                continue
            if target >= targets[0]:
                buffered[target] = (time, frame)
        # Prefer the nearest adequately sharp frame. If none is sharp, keep
        # the closest readable one. Blur alone never marks a frame unreadable.
        candidates = []
        for target in sorted(targets, key=lambda t: (abs(t - center), t)):
            time, frame = buffered[target]
            image, readable, sharpness = quality(frame)
            if readable:
                candidates.append((time, image))
                if sharpness >= 35:
                    candidates.insert(0, (time, image))
                    break
        if candidates:
            time, image = candidates[0]
            row = rank_frame(cache, ranker, time, image, True)
        else:
            time, frame = buffered[center]
            row = rank_frame(cache, ranker, time, None, False)
        coarse.append({**row, "requested_time": center})
        progress("Scanning video", index + 1, count)

    windows = []
    primary_labels = [row["top2"][0]["label"] if row["top2"] else None for row in coarse]
    for index, (row, primary) in enumerate(zip(coarse, primary_labels)):
        top = row["top2"]
        secondary = top[1]["label"] if top and row["margin"] <= TOP2_GAP else None
        left = primary_labels[index - 1] if index else None
        right = primary_labels[index + 1] if index + 1 < len(coarse) else None
        conflict = primary in LOCATIONS and secondary in LOCATIONS
        changed = index > 0 and left != primary
        finding_edge = primary and finding(primary) and (primary != left or primary != right)
        weak_finding = secondary and finding(secondary) and finding(secondary) != finding(primary)
        if finding_edge or weak_finding or conflict or changed or not top:
            windows.append(row["time"])
    radius = max(1, 1 / rate)
    dense = sorted({i * STEP for time in windows
                    for i in range(max(0, ceil((time - radius) / STEP)),
                                   min(ceil(duration / STEP), int((time + radius) / STEP) + 1))})
    for index, (_, time, frame) in enumerate(samples(path, dense) if dense else ()):
        if time not in cache:
            image, readable, _ = quality(frame)
            rank_frame(cache, ranker, time, image, readable)
        progress("Refining candidate intervals", index + 1, len(dense))

    rows = sorted(cache.values(), key=lambda row: row["time"])
    intervals = build_timeline(rows, duration, rate)
    return {"duration": duration, "coarse_fps": rate, "refinement_fps": 1 / STEP,
            "top2_margin": TOP2_GAP, "inference_frames": sum(bool(r["top2"]) for r in rows),
            "elapsed_seconds": round(perf_counter() - started, 2),
            "segments": intervals, "coarse_samples": coarse, "samples": rows}


def build_timeline(rows, duration, rate):
    times = [row["time"] for row in rows]
    locations = [None] * len(rows)
    confirmed = []
    review = []
    location_conflicts = []
    for row in rows:
        top = row["top2"]
        first, second = [candidate["label"] for candidate in top] if top else (None, None)
        close = second is not None and row["margin"] <= TOP2_GAP
        location = first if first in LOCATIONS else second if close and second in LOCATIONS else None
        competing_locations = close and first in LOCATIONS and second in LOCATIONS
        location_conflicts.append(sorted((first, second)) if competing_locations else [])
        if competing_locations:
            location = None
        primary = finding(first) if first else None
        alternate = finding(second) if close else None
        confirmed.append(primary if not alternate or alternate == primary else None)
        review.append({label for label in (primary, alternate) if label})
        row["location_evidence"] = location

    def runs(indices, max_gap, bridge_unreadable=False):
        run = []
        for index in indices:
            if run:
                gap = times[index] - times[run[-1]]
                bridge = (index > run[-1] + 1 and bridge_unreadable and gap <= 0.5
                          and all(not r["top2"] for r in rows[run[-1] + 1:index]))
                if gap > max_gap or (index != run[-1] + 1 and not bridge):
                    yield run
                    run = []
            run.append(index)
        if run:
            yield run

    anchors = [(i, row["location_evidence"]) for i, row in enumerate(rows)
               if row["location_evidence"]]
    for label, block in groupby(anchors, key=lambda item: item[1]):
        block_indices = [i for i, _ in block]
        for left, right in zip(block_indices, block_indices[1:]):
            if times[right] - times[left] <= max(1, 1 / rate) + 0.05:
                if any(r["top2"] and r["top2"][0]["label"] in LOCATIONS
                       and r["top2"][0]["label"] != label for r in rows[left:right + 1]):
                    continue
                for i in range(left, right + 1):
                    locations[i] = label

    finding_spans = []
    for label in sorted(set().union(*review)):
        indices = [i for i, candidate in enumerate(confirmed) if candidate == label]
        for run in runs(indices, max(0.55, 1 / rate + 0.5), bridge_unreadable=True):
            if len(run) >= 2:
                finding_spans.append((times[run[0]], times[run[-1]], label))
                for i in run:
                    review[i].discard(label)
    # Candidate intervals use midpoint cells for navigation. Confirmed finding
    # timestamps use observed positive frames because true negatives are unavailable.
    edges = [0.0] + [(a + b) / 2 for a, b in zip(times, times[1:])] + [duration]
    boundaries = sorted(set(edges + [t for start, end, _ in finding_spans for t in (start, end)]))
    result = []
    finding_spans.sort()
    pending = iter(finding_spans)
    next_finding = next(pending, None)
    active = []
    for start, end in zip(boundaries, boundaries[1:]):
        if end <= start:
            continue
        midpoint = (start + end) / 2
        index = max(0, min(len(rows) - 1, bisect_left(edges, midpoint) - 1))
        row = rows[index]
        while next_finding is not None and next_finding[0] <= midpoint:
            active.append(next_finding)
            next_finding = next(pending, None)
        active = [span for span in active if span[1] > midpoint]
        findings = sorted({label for _, _, label in active})
        status = ("UNREADABLE" if not row["top2"] else "REVIEW"
                  if review[index] or location_conflicts[index] else "SCORED")
        segment = {"start_time": start, "end_time": end, "location": locations[index] or "UNKNOWN",
                   "findings": findings, "review_candidates": sorted(review[index]), "status": status,
                   "location_review_candidates": location_conflicts[index],
                   "finding_boundaries": "observed_only" if findings else None}
        if result and all(result[-1][key] == value for key, value in segment.items()
                          if key not in {"start_time", "end_time"}):
            result[-1]["end_time"] = end
        else:
            result.append(segment)
    return result
