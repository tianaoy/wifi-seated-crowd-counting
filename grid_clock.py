import h5py
import numpy as np

MAX_GAP_SECONDS = 0.20


def contiguous_slices(timestamps_seconds: np.ndarray) -> list[tuple[int, int]]:
    if timestamps_seconds.ndim != 1 or len(timestamps_seconds) < 2:
        raise ValueError("A recording needs at least two timestamps")
    differences = np.diff(timestamps_seconds)
    if not np.all(np.isfinite(differences)) or np.any(differences <= 0):
        raise ValueError("Selected timestamp must be finite and strictly increasing")
    boundaries = np.flatnonzero(differences > MAX_GAP_SECONDS) + 1
    starts = np.concatenate(([0], boundaries))
    ends = np.concatenate((boundaries, [len(timestamps_seconds)]))
    return [(int(start), int(end)) for start, end in zip(starts, ends)]


def _read_timestamp(handle: h5py.File, source: str) -> np.ndarray:
    if source not in handle:
        raise KeyError(f"Registered timestamp source is absent: {source}")
    scale = 1e-9 if source == "timestamp_ns" else 1e-6
    raw = handle[source][:]
    if np.issubdtype(raw.dtype, np.integer):
        relative = (raw.astype(np.int64) - np.int64(raw[0])).astype(np.float64)
    else:
        relative = raw.astype(np.float64) - float(raw[0])
    return relative * scale
