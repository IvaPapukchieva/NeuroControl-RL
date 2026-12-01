"""Small Epileptor-2 agent experiment. No plots or HTML; optional CSV/checkpoint.

Preserves main's model/observer/noise. Stimulation and scoring are engineering
choices, not treatments validated by the Chizhov papers. Burden is a declared
proxy: >=5 consecutive seconds with mean population firing >5 Hz.
"""
import argparse
import copy
import csv
from pathlib import Path
import numpy as np

from prototype.agent import Agent
from prototype.epileptor2_environment import Epileptor2Environment
from prototype.metrics import seizure_mask, count_seizures


def fit_estimator(duration_s=600, amplitude=100., **environment_kwargs):
    """Main's standardized ridge regression on matching simulated observations.

    Separate seeds; includes stimulation so fits are not restricted to untreated
    observer statistics. Only this supervised fit sees true potassium.
    """
    features, targets = [], []
    for seed in (10001, 10002):
        env = Epileptor2Environment(seed=seed, duration_s=duration_s,
                                    amplitude_mV=amplitude, **environment_kwargs)
        env.step(0, seconds=60)
        for i in range((duration_s-60)//15):
            data = env.step((0., 1., 3., 5.)[i % 4])
            features.extend(data['features'])
            targets.extend(data['K'])
    x, y = np.asarray(features), np.asarray(targets)
    mu, sd = x[:, 1:].mean(0), x[:, 1:].std(0)+1e-12
    z = np.column_stack([np.ones(len(x)), (x[:, 1:]-mu)/sd])
    w = np.linalg.solve(z.T@z + 1e-3*np.eye(z.shape[1]), z.T@y)
    return np.r_[w[0]-np.sum(w[1:]*mu/sd), w[1:]/sd]


def collect(env, seconds, agent=None, frequency=0., learning=False):
    if seconds <= 0 or seconds % env.decision_s:
        raise ValueError('Duration must be a positive multiple of decision_s')
    if agent is not None:
        agent.learning = learning
    data = []
    for _ in range(round(seconds/env.decision_s)):
        state = env.observe() if agent is not None else None
        index = agent.act(state) if agent is not None else None
        hz = agent.action_value(index) if agent is not None else frequency
        result = env.step(hz)
        if agent is not None:
            agent.update(state, index, result['reward'])
        result.update(frequency=hz, state=state)
        data.append(result)
    return data


def summarize(data, label, seed, reference=None):
    rate = np.concatenate([r['population_rate'] for r in data])
    mask = seizure_mask(rate, 5., fs=1., min_duration_s=5.)
    burden = 100*float(mask.mean())
    true = np.concatenate([r['K'] for r in data])
    estimated = np.concatenate([r['K_hat'] for r in data])
    denominator = np.sum((true-true.mean())**2)
    return dict(controller=label, seed=seed, burden_pct=burden,
                suppression_pct=(100*(1-burden/reference) if reference else None),
                episodes=count_seizures(mask), population_mean_hz=float(rate.mean()),
                mean_frequency_hz=float(np.mean([r['frequency'] for r in data])),
                mean_reward=float(np.mean([r['reward'] for r in data])),
                estimator_mae_mM=float(np.mean(abs(true-estimated))),
                estimator_r2=float(1-np.sum((true-estimated)**2)/denominator)
                    if denominator > 0 else None)


def experiment(weights, seed, training_s=1800, evaluation_s=600, amplitude=100.):
    duration = 120+training_s+evaluation_s
    env = Epileptor2Environment(seed=seed, duration_s=duration, weights=weights,
                                amplitude_mV=amplitude)
    env.step(0, seconds=120)
    # Calibration is pre-training; policy never sees population-rate labels.
    agent = Agent(4, range(6), seed=seed, learning_rate=.3, temperature=.3,
                  baseline_reward=-np.log(max(env.power, 1e-12)), optimistic_offset=.5)
    collect(env, training_s, agent, learning=True)
    # Fresh episodes on held-out noise, each with the same untreated prehistory.
    # Reuse the current policy on an independent seed, not training-end physics.
    test = Epileptor2Environment(seed=seed+20000, duration_s=120+evaluation_s,
                                 weights=weights, amplitude_mV=amplitude)
    test.step(0, seconds=120)
    base = collect(copy.deepcopy(test), evaluation_s)
    rows = [summarize(base, 'untreated', seed)]
    reference = rows[0]['burden_pct']
    for hz in (1., 3., 5.):
        data = collect(copy.deepcopy(test), evaluation_s, frequency=hz)
        rows.append(summarize(data, f'fixed {hz:g} Hz', seed, reference))
    random_agent = Agent(4, range(6), seed=seed+30000, learning=False)
    rows.append(summarize(collect(copy.deepcopy(test), evaluation_s, random_agent),
                          'untrained softmax', seed, reference))
    q, visits, count = agent.reward_matrix.copy(), agent.visit_counts.copy(), agent.update_count
    rows.append(summarize(collect(copy.deepcopy(test), evaluation_s, agent),
                          'trained softmax', seed, reference))
    np.testing.assert_array_equal(q, agent.reward_matrix)
    np.testing.assert_array_equal(visits, agent.visit_counts)
    assert count == agent.update_count
    return rows, agent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds', type=int, default=3)
    parser.add_argument('--training-s', type=int, default=1800)
    parser.add_argument('--evaluation-s', type=int, default=600)
    parser.add_argument('--amplitude-mv', type=float, default=100.)
    parser.add_argument('--csv', type=Path)
    parser.add_argument('--checkpoint', type=Path,
                        help='Save last seed agent and companion estimator .npz')
    args = parser.parse_args()
    if args.seeds < 1 or min(args.training_s, args.evaluation_s) <= 0 or any(
            t % 15 for t in (args.training_s, args.evaluation_s)):
        parser.error('Positive seeds; training and evaluation durations must be multiples of 15 s')
    if not np.isfinite(args.amplitude_mv) or args.amplitude_mv < 0:
        parser.error('Amplitude must be finite and nonnegative')
    print('Fitting potassium estimator on separate seeds with matching noise/observer...', flush=True)
    weights = fit_estimator(amplitude=args.amplitude_mv)
    rows = []
    for seed in range(args.seeds):
        print(f'Training and evaluating seed {seed}...', flush=True)
        result, agent = experiment(weights, seed, args.training_s, args.evaluation_s,
                                   args.amplitude_mv)
        rows.extend(result)
    print('\nHigh-rate burden proxy: mean firing >5 Hz for >=5 s; not a paper-validated seizure detector.')
    print('| Controller | Burden % | Suppression % | Stimulation Hz | K MAE mM |')
    print('|---|---:|---:|---:|---:|')
    for name in dict.fromkeys(r['controller'] for r in rows):
        group = [r for r in rows if r['controller'] == name]
        def mean(key):
            values = [r[key] for r in group if r[key] is not None]
            return f'{np.mean(values):.2f}' if values else 'undefined'
        print(f"| {name} | {mean('burden_pct')} | {mean('suppression_pct')} | "
              f"{mean('mean_frequency_hz')} | {mean('estimator_mae_mM')} |")
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    if args.checkpoint:
        args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
        agent.save(args.checkpoint)
        np.savez(args.checkpoint.with_suffix('.estimator.npz'), weights=weights,
                 bins=[3.6, 4.2], amplitude_mV=args.amplitude_mv,
                 pulse_width_ms=10., decision_s=15., cost_per_hz=.1,
                 training_s=args.training_s, evaluation_s=args.evaluation_s)


if __name__ == '__main__':
    main()
