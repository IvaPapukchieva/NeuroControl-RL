"""Fixed-input sweep; held-out confirmation; short CSV and one trace figure.

No agent training or estimator fitting. Model, observer and noise are unchanged.
Signed amplitude is normalized population input u_stim/gL, not electrode voltage.
"""
import argparse
import csv
import itertools
from pathlib import Path
import numpy as np

from prototype.epileptor2_environment import Epileptor2Environment, advance
from prototype.metrics import seizure_mask


def simulate(setting, seed, seconds=600, recovery_s=120, dt=.1):
    amplitude, width, frequency = setting
    env = Epileptor2Environment(seed=seed, duration_s=120+seconds+recovery_s,
                                amplitude_mV=amplitude, pulse_width_ms=width, dt_ms=dt)
    # Untreated warmup: same initial state and sampled forcing for every setting.
    env.step(0, seconds=120)
    rates, potassium, observer = [], [], []
    for duration, hz in ((seconds, frequency), (recovery_s, 0.)):
        remaining = duration
        while remaining:
            n = min(30, remaining)*1000
            env.state, env.U, trace = advance(env.state, env.U, env.p, env.q,
                env.samples, env.slopes, env.steps, n, dt, hz, amplitude, width, env.phase)
            env.steps += n*round(1/dt)
            block = trace.reshape(-1, 1000, 5)
            rates.extend(block[:, :, 3].mean(axis=1))
            potassium.extend(block[:, :, 2].mean(axis=1))
            observer.extend(block[:, :, 1].sum(axis=1))
            remaining -= n//1000
    rate = np.asarray(rates)
    # Detect episodes over the continuous treatment + recovery trace, then slice.
    mask = seizure_mask(rate, 5., fs=1., min_duration_s=5.)
    return dict(burden_pct=float(mask[:seconds].mean()*100),
                recovery_burden_pct=float(mask[seconds:].mean()*100),
                population_mean_hz=float(rate[:seconds].mean()),
                observer_mean_hz=float(np.mean(observer[:seconds])),
                potassium_mean_mM=float(np.mean(potassium[:seconds])),
                duty_pct=frequency*width/10.,
                drive_squared_proxy=amplitude**2*frequency*width/1000.), dict(
                    rate=rate, K=np.asarray(potassium), observer=np.asarray(observer))


def run_settings(settings, seeds, seconds, stage):
    rows = []
    for index, setting in enumerate(settings):
        print(f'{stage}: {index+1}/{len(settings)} {setting}', flush=True)
        for seed in seeds:
            metrics, _ = simulate(setting, seed, seconds)
            rows.append(dict(stage=stage, amplitude_mV=setting[0], width_ms=setting[1],
                             frequency_hz=setting[2], seed=seed, **metrics))
    return rows


def average(rows, setting, key):
    values = [r[key] for r in rows if (r['amplitude_mV'], r['width_ms'], r['frequency_hz']) == setting]
    return float(np.mean(values))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('results/stimulation_sweep'))
    args = parser.parse_args()
    # Predeclared small factorial screen; select one winner per polarity using
    # screening seeds only. Keep the original +100 mV /10 ms /1 Hz comparator.
    baseline = (0., 10., 0.)
    original = (100., 10., 1.)
    settings = list(itertools.product((-100., -25., 25., 100.), (1., 10., 50.), (1., 3., 5.)))
    screen = run_settings([baseline]+settings, (0, 1), 300, 'screen')
    winners = []
    for polarity in (-1, 1):
        candidates = [s for s in settings if np.sign(s[0]) == polarity]
        winners.append(min(candidates, key=lambda s: (average(screen,s,'burden_pct'),
                         average(screen,s,'drive_squared_proxy'))))
    confirmed = list(dict.fromkeys([baseline, original]+winners))
    validation = run_settings(confirmed, (101, 102, 103), 600, 'held_out')
    args.output.mkdir(parents=True, exist_ok=True)
    rows = screen+validation
    with (args.output/'metrics.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print('\nHeld-out results: three seeds, 600 s treatment +120 s recovery')
    print('| Input mV | Width ms | Hz | Activity % | Recovery % | Mean firing Hz |')
    print('|---:|---:|---:|---:|---:|---:|')
    for s in confirmed:
        print(f'| {s[0]:g} | {s[1]:g} | {s[2]:g} | '
              f"{average(validation,s,'burden_pct'):.2f} | "
              f"{average(validation,s,'recovery_burden_pct'):.2f} | "
              f"{average(validation,s,'population_mean_hz'):.2f} |")
    # A representative held-out seed, chosen in advance, not the best trace.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True, constrained_layout=True)
    for s in confirmed:
        _, trace = simulate(s, 101)
        label = 'untreated' if s == baseline else f'{s[0]:g} mV, {s[1]:g} ms, {s[2]:g} Hz'
        axes[0].plot(trace['rate'], label=label, linewidth=.8)
        axes[1].plot(trace['K'], linewidth=.8)
    axes[0].set_ylabel('Mean population firing (Hz)')
    axes[0].legend(fontsize=8)
    axes[1].set(ylabel='True potassium (mM)', xlabel='Seconds after untreated warmup')
    for ax in axes:
        ax.axvline(600, color='black', linestyle='--')
    fig.savefig(args.output/'traces.png', dpi=140)
    plt.close(fig)
    print(f'Saved compact metrics and representative traces in {args.output}')


if __name__ == '__main__':
    main()
