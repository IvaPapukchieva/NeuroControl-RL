"""Test a small charge-balanced current action set without modifying Epileptor-2.

Effective current is a modeling assumption, not a calibrated electrode current:
I_eff = gL_eff * u_stim/gL, using explicit gL_eff=20 nS. No electrode transfer
function or charge-density constraint is available in this point model.
"""
import argparse
import copy
import csv
from pathlib import Path
import numpy as np

from prototype.agent import Agent
from prototype.epileptor2_environment import Epileptor2Environment
from run_epileptor2 import collect, fit_estimator, summarize


class RiskTriggered:
    """Provisional heuristic: 1 Hz when estimated K >=4.2 mM, else off.

    Use potassium directly because main's 0.5-Hz spike override can dominate
    all four-state classifications. No hidden model potassium enters this rule.
    """
    learning = False

    def __init__(self, env):
        self.env = env

    def act(self, state):
        return int(self.env.estimator.K_hat >= 4.2)

    def action_value(self, index):
        return float(index)

    def update(self, *args):
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--current-na', type=float, default=20.,
                        help='Magnitude of effective model current, not electrode current')
    parser.add_argument('--polarity', type=int, choices=(-1, 1), default=1,
                        help='Leading model-voltage effect: +1 depolarizing, -1 hyperpolarizing')
    parser.add_argument('--seeds', type=int, default=3)
    parser.add_argument('--training-s', type=int, default=1800)
    parser.add_argument('--evaluation-s', type=int, default=600)
    parser.add_argument('--output', type=Path, default=Path('results/current_actions.csv'))
    args = parser.parse_args()
    if not np.isfinite(args.current_na) or args.current_na <= 0 or args.seeds < 1:
        parser.error('Current magnitude and number of seeds must be positive')
    if min(args.training_s, args.evaluation_s) <= 0 or any(
            t % 15 for t in (args.training_s, args.evaluation_s)):
        parser.error('Durations must be positive multiples of 15 s')
    # 0.1-ms leading phase, tenfold weaker 1-ms recharge: zero injected charge.
    # Five integration steps across the leading phase; checked against dt=.01.
    conductance_nS = 20.
    amplitude = args.polarity*args.current_na*1000/conductance_nS
    waveform = dict(pulse_width_ms=.1, recharge_ratio=10., dt_ms=.02)
    config = dict(amplitude_mV=amplitude, **waveform)
    charge_pC = args.current_na*.1
    print(f'Model current: {args.polarity*args.current_na:g} nA for 0.1 ms, '
          f'{-args.polarity*args.current_na/10:g} nA for 1 ms; '
          f'|charge|={charge_pC:g} pC/phase; net zero.', flush=True)
    print('Fitting estimator on separate seeds with this waveform...', flush=True)
    weights = fit_estimator(amplitude=amplitude, **waveform)
    rows = []
    for seed in range(args.seeds):
        print(f'Training seed {seed}...', flush=True)
        train = Epileptor2Environment(seed=seed, duration_s=120+args.training_s,
                                      weights=weights, **config)
        train.step(0, seconds=120)
        agent = Agent(4, [0., 1., 3.], seed=seed, learning_rate=.3, temperature=.3,
                      baseline_reward=-np.log(max(train.power, 1e-12)), optimistic_offset=.5)
        collect(train, args.training_s, agent, learning=True)
        print(f'  Training visits per state: {agent.visit_counts.sum(axis=1).tolist()}', flush=True)
        test = Epileptor2Environment(seed=30000+seed, duration_s=120+args.evaluation_s,
                                     weights=weights, **config)
        test.step(0, seconds=120)
        base = summarize(collect(copy.deepcopy(test), args.evaluation_s), 'untreated', seed)
        group = [base]
        for hz in (1., 3.):
            group.append(summarize(collect(copy.deepcopy(test), args.evaluation_s,
                                          frequency=hz), f'fixed {hz:g} Hz', seed,
                                   base['burden_pct']))
        heuristic_env = copy.deepcopy(test)
        group.append(summarize(collect(heuristic_env, args.evaluation_s, RiskTriggered(heuristic_env)),
                               'risk-triggered 1 Hz', seed, base['burden_pct']))
        group.append(summarize(collect(copy.deepcopy(test), args.evaluation_s,
            Agent(4, [0., 1., 3.], seed=40000+seed, learning=False)),
            'untrained softmax', seed, base['burden_pct']))
        before, updates = agent.reward_matrix.copy(), agent.update_count
        group.append(summarize(collect(copy.deepcopy(test), args.evaluation_s, agent),
                               'trained softmax', seed, base['burden_pct']))
        np.testing.assert_array_equal(before, agent.reward_matrix)
        assert updates == agent.update_count
        for row in group:
            row.update(effective_current_nA=args.polarity*args.current_na,
                       effective_gL_nS=conductance_nS, leading_width_ms=.1,
                       recharge_width_ms=1., charge_per_phase_pC=charge_pC,
                       dt_ms=.02, training_s=args.training_s, evaluation_s=args.evaluation_s)
            for index, visits in enumerate(agent.visit_counts.sum(axis=1)):
                row[f'training_state_{index}_visits'] = int(visits)
        rows.extend(group)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print('\n| Controller | Sustained-activity % | Mean firing Hz | Stim Hz | K MAE mM |')
    print('|---|---:|---:|---:|---:|')
    for name in dict.fromkeys(r['controller'] for r in rows):
        group = [r for r in rows if r['controller'] == name]
        values = [np.mean([r[key] for r in group]) for key in (
            'burden_pct', 'population_mean_hz', 'mean_frequency_hz', 'estimator_mae_mM')]
        print('| '+name+' | '+' | '.join(f'{v:.2f}' for v in values)+' |')
    print(f'Saved {args.output}; activity score is the existing unvalidated proxy.')


if __name__ == '__main__':
    main()
