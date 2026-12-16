"""Single source of truth for the demo plant's tags, limits and input validation.

The limits are illustrative sample values, not engineering data for a real plant.
"""
import math
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional


@dataclass(frozen=True)
class Tag:
    name: str
    unit: str
    sensor_min: float  # outside this range the reading is a sensor fault, not a process value
    sensor_max: float
    low: Optional[float] = None  # alarm when value < low
    high: Optional[float] = None  # alarm when value > high
    trip_high: Optional[float] = None  # interlock trip when value > trip_high


TAGS: Dict[str, Tag] = {
    t.name: t
    for t in (
        Tag("outlet_temp", "C", sensor_min=-20.0, sensor_max=250.0, low=72.0, high=88.0, trip_high=95.0),
        Tag("flow_rate", "m3/h", sensor_min=0.0, sensor_max=60.0, low=18.0),
        Tag("pressure", "bar", sensor_min=0.0, sensor_max=10.0, high=4.2, trip_high=4.2),
    )
}
FEATURES: List[str] = list(TAGS)


def validate(telemetry: Mapping[str, float]) -> List[str]:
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


def limit_breaches(telemetry: Mapping[str, float]) -> List[Dict[str, object]]:
    """Check every readable tag against its limits, even if other tags are missing."""
    breaches: List[Dict[str, object]] = []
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
