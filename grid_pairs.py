import numpy as np
from grid_clock import contiguous_slices
from models.occupancy import require


def paired_boundaries(times: np.ndarray, count_times: np.ndarray, step: int = 4) -> list[dict]:
    """Enumerate complete paired inputs on a fixed recording-relative grid."""
    require(len(times) >= 2 and len(count_times) >= 2, "Insufficient recording samples")
    segments = contiguous_slices(times)
    pairs = []
    for endpoint in np.arange(0, times[-1] + 1e-6, step):
        if endpoint < 30 or endpoint - 8 < count_times[0] or endpoint > count_times[-1] + 1e-6:
            continue
        containing = [
            (index, begin, stop)
            for index, (begin, stop) in enumerate(segments)
            if endpoint - 30 >= times[begin] - 1e-6 and endpoint <= times[stop - 1] + 1e-6
        ]
        if not containing:
            continue
        require(len(containing) == 1, "Overlapping continuous segments")
        segment_index, begin, _ = containing[0]
        offset_float = (endpoint - 30 - times[begin]) * 10
        offset = round(offset_float)
        require(
            abs(offset_float - offset) < 1e-5,
            "10 Hz cache grid does not match the declared endpoints",
        )
        first, stop = np.searchsorted(count_times, [endpoint - 8, endpoint])
        require(stop - first >= 5, "Incomplete count samples")
        pairs.append(
            {
                "endpoint_seconds": float(endpoint),
                "count_start_seconds": float(endpoint - 8),
                "long_start_seconds": float(endpoint - 30),
                "long_offset": offset,
                "segment_index": segment_index,
                "first": int(first),
                "stop": int(stop),
            }
        )
    return pairs
