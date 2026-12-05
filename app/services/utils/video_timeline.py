"""Pure timeline math for the video rendering engine.

These helpers contain no MoviePy/FFmpeg dependencies and no module-level
mutable state, so they can be unit-tested in isolation. ``app.services.video``
imports them and calls them through its own module globals, which keeps the
``patch.object(video, ...)`` test seam intact.
"""

import math
from typing import List, Tuple


def validate_positive_finite(value, name: str) -> float:
    """Return ``value`` as a float, requiring a finite, strictly positive number.

    Raises:
        ValueError: if the value is not numeric, NaN, infinite, or <= 0.
    """
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a positive number, got {value!r}") from exc
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{name} must be a finite positive number, got {value!r}")
    return number


def validate_non_negative_finite(value, name: str) -> float:
    """Return ``value`` as a float, requiring a finite, non-negative number."""
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a non-negative number, got {value!r}") from exc
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{name} must be a finite non-negative number, got {value!r}")
    return number


def plan_subclip_windows(
    clip_duration: float,
    segment_duration: float,
    sequential: bool = False,
) -> List[Tuple[float, float]]:
    """Plan the (start, end) source windows used to cut one clip into segments.

    Windows tile ``[0, clip_duration)`` with pieces of at most
    ``segment_duration``; the final window keeps any remainder. In
    ``sequential`` mode only the first window is produced, matching the
    historical behaviour of taking just the beginning of each source video.

    Only windows with ``end > start`` are returned, and every returned window
    has strictly positive length, so callers can never build a zero-length
    segment (which would previously hang the segmentation loop when
    ``segment_duration <= 0``).

    Raises:
        ValueError: if either duration is not finite and positive.
    """
    clip_duration = validate_positive_finite(clip_duration, "clip_duration")
    segment_duration = validate_positive_finite(segment_duration, "segment_duration")

    windows: List[Tuple[float, float]] = []
    start_time = 0.0
    while start_time < clip_duration:
        end_time = min(start_time + segment_duration, clip_duration)
        if end_time > start_time:
            windows.append((start_time, end_time))
        start_time = end_time
        if sequential:
            break
    return windows
