"""Reconstruct the two counting views from an authorized HDF5 recording."""

from pathlib import Path
import csv
import numpy as np

ROOT = Path(__file__).resolve().parent


def timestamps(handle, recording):
    field, divisor = ("timestamp_us", 1e6) if "timestamp_us" in handle else ("timestamp_ns", 1e9)
    times = handle[field][:] / divisor
    if times.ndim != 1 or len(times) < 2:
        raise ValueError(f"{recording}: expected a vector of packet times")
    bad = np.flatnonzero(~np.isfinite(times[1:]) | ~(np.diff(times) > 0))
    if len(bad):
        raise ValueError(f"{recording}: invalid {field} at packet {bad[0]+1}")
    return times - times[0]


def segments(times, purpose):
    """Offsets refer to original packets. The temporal difference drops one sample."""
    first = np.searchsorted(times, times[0] + 3) + 1
    end = np.searchsorted(times, times[-1] - 2)
    if end <= first:
        raise ValueError("Recording too short after trimming")
    boundary = first + np.searchsorted(times[first:end], times[end - 1] - 60)
    if purpose == "fit":
        boundary = max(first + 50, boundary)
        return {"train": (first, boundary), "monitor": (boundary, end)}
    if purpose not in ("test", "test_tail"):
        raise ValueError(purpose)
    return {"test": (boundary if purpose == "test_tail" else first, end)}


def windows(times, purpose):
    """Yield segment-local and original packet bounds, both half-open."""
    for split, (offset, end) in segments(times, purpose).items():
        segment = times[offset:end]
        starts = np.arange(segment[0], segment[-1] - 8 + 1e-9, 4)
        index = 0
        for start in starts:
            left = int(np.searchsorted(segment, start))
            right = int(np.searchsorted(segment, start + 8, side="right"))
            if right - left >= 5:
                yield split, index, left, right, offset + left, offset + right
                index += 1


def normalize(channel):
    channel = np.nan_to_num(channel.astype(np.float32), nan=0, posinf=0, neginf=0)
    lo, hi = np.percentile(channel, 1), np.percentile(channel, 99)
    if hi - lo < 1e-12:
        return np.zeros_like(channel)
    return (np.clip(channel, lo, hi) - lo) / (hi - lo)


def views(handle, recording, purpose):
    """Process a whole recording so phase unwrapping precedes all window cuts."""
    from PIL import Image

    times = timestamps(handle, recording)
    first = np.searchsorted(times, times[0] + 3)
    end = np.searchsorted(times, times[-1] - 2)
    phase = handle["phase"][first:end]
    delta = (phase[:, 1, 0] - phase[:, 0, 0]).astype(np.float32)
    wrapped = np.angle(np.exp(1j * delta)).astype(np.float32)
    pdr = np.abs(np.diff(np.unwrap(wrapped, axis=0), axis=0))
    magnitude = handle["magnitude"][first + 1 : end, :, 0].astype(np.float32)
    for split, index, left, _, start, stop in windows(times, purpose):
        section = slice(start - first - 1, stop - first - 1)
        raw_mean = normalize(magnitude[section].mean(axis=1))
        channels = [
            normalize(pdr[section]),
            normalize(magnitude[section, 0]),
            normalize(magnitude[section, 1]),
        ]
        rgb = np.clip(np.stack(channels, -1) * 255, 0, 255).astype(np.uint8)
        image = Image.fromarray(rgb).resize((224, 224), Image.Resampling.BILINEAR)
        packets = times[start:stop]
        if np.diff(packets).max() > 1:
            raise ValueError(f"{recording} {split} {index}: gap exceeds one second")
        target = times[start - left] + 4 * index + np.arange(400) / 50
        right = np.searchsorted(packets, target).clip(1, len(packets) - 1)
        prev = right - 1
        alpha = ((target - packets[prev]) / (packets[right] - packets[prev])).clip(0, 1)[:, None]
        physical = np.stack(
            [(x[prev] * (1 - alpha) + x[right] * alpha).astype(np.float32) for x in channels]
        ).astype(np.float16)
        mean_grid = (raw_mean[prev] * (1 - alpha) + raw_mean[right] * alpha).astype(np.float32)
        yield f"{recording}-{split}-{index:03}", np.asarray(image), physical, mean_grid.astype(
            np.float16
        )


def prepare(data_root, output):
    import h5py

    output.mkdir(parents=True, exist_ok=False)
    with (ROOT / "splits/recordings.csv").open() as stream:
        for row in csv.DictReader(stream):
            recording = row["recording"]
            with h5py.File(data_root / (recording + ".h5"), "r") as handle:
                for key, image, physical, raw_mean in views(handle, recording, row["purpose"]):
                    np.savez(
                        output / (key + ".npz"), image=image, physical=physical, raw_mean=raw_mean
                    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if not (ROOT / "splits/recordings.csv").is_file():
        parser.error("Preparation requires the separate splits/recordings.csv manifest.")
    prepare(args.data_root, args.output)
