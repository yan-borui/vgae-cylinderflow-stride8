"""UVP four-frame diagnostics, using the same decoded fields as the full evaluation."""

import numpy as np


def frame_statistics(prediction, target, std):
    # Native evaluate() stores frames 1..64, with stored frame 1 at array index zero.
    selected = [0, 21, 42, 63]
    p = prediction[selected].astype(np.float64) / std
    y = target[selected].astype(np.float64) / std
    return {
        "prediction_energy": np.square(p - p.mean(0)).sum((0, 1)).tolist(),
        "target_energy": np.square(y - y.mean(0)).sum((0, 1)).tolist(),
        "matched_sse": np.square(p - y).sum((0, 1)).tolist(),
        "swapped_sse": np.square(np.roll(p, 2, axis=0) - y).sum((0, 1)).tolist(),
        "samples_per_channel": int(p.shape[0] * p.shape[1]),
    }


def summarize_frames(rows):
    values = [row["temporal"] for row in rows]
    n = sum(v["samples_per_channel"] for v in values)

    def total(key):
        return np.sum([v[key] for v in values], axis=0)

    matched, swapped = total("matched_sse") / n, total("swapped_sse") / n
    return {
        "frames": [1, 22, 43, 64],
        "channels": ["u", "v", "p"],
        "temporal_amplitude_ratio": np.sqrt(
            total("prediction_energy") / total("target_energy")
        ).tolist(),
        "matched_mse": matched.tolist(),
        "swapped_mse": swapped.tolist(),
        "swap_mse_delta": (swapped - matched).tolist(),
    }
