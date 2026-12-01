"""Summarize a trace recorded by python -m prototype.run."""
import argparse
import numpy as np


def summarize(data, warmup_s=50.0):
    states = data['states']
    voltage = states[:, 2, 0, 0]
    resources = states[:, 3, 0, 0]
    mask = data['time'] / 1000.0 > warmup_s
    if not mask.any():
        raise ValueError('Trace contains no samples after warmup')
    rate = 100.0 * np.maximum(np.tanh((voltage - 25.0) / 20.0), 0.0)
    return dict(mean_rate_hz=float(rate[mask].mean()),
                mean_resources=float(resources[mask].mean()),
                fraction_firing=float(np.mean(rate[mask] > 0)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace')
    parser.add_argument('--warmup-s', type=float, default=50.0)
    args = parser.parse_args()
    with np.load(args.trace) as data:
        print(summarize(data, args.warmup_s))
