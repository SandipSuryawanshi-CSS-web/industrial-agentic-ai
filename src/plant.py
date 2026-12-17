"""Single source of truth for the demo plant's tags, limits and input validation.

The limits are illustrative sample values, not engineering data for a real plant.
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class Tag:
    name: str
    unit: str
    sensor_min: float  # outside this range the reading is a sensor fault, not a process value
    sensor_max: float
    max_age_s: float  # older than this is not live: about three missed updates
    low: float | None = None  # alarm when value < low
    high: float | None = None  # alarm when value > high
    trip_high: float | None = None  # interlock trip when value > trip_high


TAGS: dict[str, Tag] = {
    t.name: t
    for t in (
        Tag(
            "outlet_temp", "C", sensor_min=-20.0, sensor_max=250.0, max_age_s=15.0, low=72.0, high=88.0, trip_high=95.0
        ),
        Tag("flow_rate", "m3/h", sensor_min=0.0, sensor_max=60.0, max_age_s=3.0, low=18.0),
        Tag("pressure", "bar", sensor_min=0.0, sensor_max=10.0, max_age_s=3.0, high=4.2, trip_high=4.2),
    )
}
FEATURES: list[str] = list(TAGS)


def validate(telemetry: Mapping[str, float]) -> list[str]:
    """Return data-quality problems. An empty list means every tag is present and usable."""
    problems = [f"{name}: missing" for name in FEATURES if name not in telemetry]
    for name, value in telemetry.items():
        tag = TAGS.get(name)
        if tag is None:
            problems.append(f"{name}: unknown tag (expected {', '.join(FEATURES)})")
        elif not math.isfinite(value):
            problems.append(f"{name}: not a finite number")
        elif not tag.sensor_min <= value <= tag.sensor_max:
            problems.append(f"{name}: {value:g} {tag.unit} is outside the sensor range")
    return problems


def age_problems(telemetry: Mapping[str, float], ages: Mapping[str, float] | None) -> dict[str, str]:
    """Return tags whose value is not known to be live. `ages` is in seconds; None means age is not checked."""
    if ages is None:
        return {}
    problems: dict[str, str] = {}
    for name, tag in TAGS.items():
        if name not in telemetry:
            continue
        age = ages.get(name)
        if age is None:
            problems[name] = f"{name}: age unknown"
        elif not math.isfinite(age) or age < 0:
            problems[name] = f"{name}: invalid age, check the clocks"
        elif age > tag.max_age_s:
            problems[name] = f"{name}: {age:g} s old, limit is {tag.max_age_s:g} s"
    return problems


def limit_breaches(telemetry: Mapping[str, float]) -> list[dict[str, object]]:
    """Check every readable tag against its limits, even if other tags are missing."""
    breaches: list[dict[str, object]] = []
    for name, value in telemetry.items():
        tag = TAGS.get(name)
        if tag is None or not math.isfinite(value):
            continue
        if tag.trip_high is not None and value > tag.trip_high:
            level, limit = "TRIP", tag.trip_high
        elif tag.high is not None and value > tag.high:
            level, limit = "HIGH", tag.high
        elif tag.low is not None and value < tag.low:
            level, limit = "LOW", tag.low
        else:
            continue
        breaches.append({"tag": name, "level": level, "value": value, "limit": limit, "unit": tag.unit})
    return breaches
