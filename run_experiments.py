"""Simple Epileptor-1 (six-state Nagaraj) experiments; no HTML reports.

Run from the repository root: python run_experiments.py --help
Shared dynamics, agent, and metrics remain in prototype/.
"""
import argparse
import copy
import csv
from pathlib import Path

import numpy as np

from prototype.agent import Agent
from prototype.metrics import seizure_mask, count_seizures
from prototype.seizure_environment import SeizureConfig, SeizureEnvironment

def collect(env, windows, agent=None, learning=False, *, start_s=0,
            switch_s=None, tau0_after=400.):
    rows, truth, envelopes_min, envelopes_max = [], [], [], []
    transitions = []
    if agent is not None:
        agent.learning = learning
    for window in range(windows):
        time_s = start_s + window * env.config.decision_s
        if switch_s is not None and time_s >= switch_s and env.config.tau0 != tau0_after:
            transition = dict(time_s=time_s, tau0_before=env.config.tau0, tau0_after=tau0_after)
            if agent is not None:
                transition.update(q_before=agent.reward_matrix.tolist(),
                                  updates_before=agent.update_count,
                                  repeat_count_before=agent.repeat_count)
            env.set_tau0(tau0_after)
            if agent is not None:
                transition.update(q_after=agent.reward_matrix.tolist(),
                                  updates_after=agent.update_count,
                                  repeat_count_after=agent.repeat_count)
            transitions.append(transition)
        state = env.estimate_state()
        index = agent.act(state) if agent is not None else 0
        frequency = agent.action_value(index) if agent is not None else 0.0
        result = env.step(frequency)
        diagnostic = agent.update(state, index, result['reward']) if agent is not None else None
        rows.append(dict(window=round(time_s/env.config.decision_s), time_s=time_s,
                         tau0=env.config.tau0, state=state, action=index,
                         frequency=frequency, reward=result['reward'], power=result['power'],
                         pulses=result['pulses'],
                         learning_rate=diagnostic['learning_rate'] if diagnostic else 0))
        truth.append(result['truth'])
        # Store 1-second min/max envelopes from the full-rate signal, not sparse
        # raw samples which could hide fast seizure oscillations.
        envelopes_min.extend(result['lfp_min'].reshape(-1, 100).min(axis=1))
        envelopes_max.extend(result['lfp_max'].reshape(-1, 100).max(axis=1))
    return dict(rows=rows, truth=np.concatenate(truth), transitions=transitions,
                lfp_min=np.asarray(envelopes_min), lfp_max=np.asarray(envelopes_max))


def score(mask, rows, amplitude):
    seconds = len(mask) / 10
    pulses = sum(row['pulses'] for row in rows)
    return dict(seizure_burden_pct=100 * float(mask.mean()),
                seizure_free_pct=100 * float(1-mask.mean()),
                n_seizures=count_seizures(mask),
                seizures_per_hour=count_seizures(mask) / (seconds / 3600),
                mean_reward=float(np.mean([r['reward'] for r in rows])),
                mean_frequency_hz=float(np.mean([r['frequency'] for r in rows])),
                pulse_count=pulses,
                energy_au=amplitude**2 * 0.001 * pulses,
                duration_s=seconds)


def paired_score(reference, controlled):
    denominator = reference['seizure_burden_pct']
    return (100 * (1 - controlled['seizure_burden_pct'] / denominator)
            if denominator > 0 else None)


def fresh_evaluations(env, reference_env, agent, threshold, training_seed,
                      count=5, duration_s=6000):
    """Branch from training endpoints; use unseen noise and action RNG streams.

    Agent and untreated reference retain their respective physical histories.
    Within each branch they receive identical exogenous noise draws. Branches
    share a trained policy and must be clustered by training seed in inference.
    """
    results = []
    for index in range(count):
        noise_seed = np.random.SeedSequence([20261023, training_seed, index, 1])
        action_seed = np.random.SeedSequence([20261023, training_seed, index, 2])
        controlled, untreated, policy = map(copy.deepcopy, (env, reference_env, agent))
        controlled.rng = np.random.default_rng(noise_seed)
        untreated.rng = np.random.default_rng(noise_seed)
        policy.random_number = np.random.default_rng(action_seed)
        before = policy.reward_matrix.copy()
        base = collect(untreated, round(duration_s/15))
        test = collect(controlled, round(duration_s/15), policy, False)
        np.testing.assert_array_equal(policy.reward_matrix, before)
        if policy.update_count != agent.update_count:
            raise RuntimeError('Evaluation changed the training counter')
        base_score = score(seizure_mask(base['truth'], threshold, fs=10),
                           base['rows'], env.config.pulse_amplitude)
        agent_score = score(seizure_mask(test['truth'], threshold, fs=10),
                            test['rows'], env.config.pulse_amplitude)
        results.append(dict(evaluation_seed=index,
                            noise_seed=list(noise_seed.entropy),
                            action_seed=list(action_seed.entropy),
                            untreated=base_score, agent=agent_score,
                            suppression_pct=paired_score(base_score, agent_score)))
    return results


def experiment(tau0, seed, training_s=15000, evaluation_s=3000, *, switch_s=None,
               evaluation_seeds=0, fresh_evaluation_s=6000):
    if switch_s is not None and (not 3000 <= switch_s <= training_s-3000 or switch_s % 15):
        raise ValueError('Switch must align with a decision boundary and leave 3,000 s on each side')
    config = SeizureConfig(tau0=tau0)
    env = SeizureEnvironment(config, seed)
    # Shared untreated prehistory, excluded from all scored treatment periods.
    for _ in range(20):
        env.step(0)  # 300 seconds initial settling
    calibration_truth, calibration_low, calibration_rewards = [], [], []
    for _ in range(200):
        result = env.step(0)
        calibration_truth.extend(result['truth'])
        calibration_low.extend(result['low'])
        calibration_rewards.append(result['reward'])
    low, high = np.percentile(calibration_truth, [1, 99])
    threshold = float((low + high) / 2)
    if high - low < 0.5:
        raise RuntimeError('Untreated calibration does not contain separable activity levels')
    calibration_mask = seizure_mask(np.asarray(calibration_truth), threshold, fs=10)
    starts = np.flatnonzero(np.diff(calibration_mask.astype(int)) == 1) / 10
    if len(starts) < 3:
        raise RuntimeError('Need at least three untreated seizures before assessing suppression')
    isi = float(np.median(np.diff(starts)))
    env.threshold = float(np.mean(np.percentile(calibration_low, [1, 99])))
    reference_env = copy.deepcopy(env)
    agent = Agent(2, list(range(6)), learning_rate=0.3, temperature=0.1,
                  baseline_reward=float(np.mean(calibration_rewards)),
                  optimistic_offset=0.5, initialization_noise=np.sqrt(0.001),
                  final_learning_rate=0.05, decay_beta=float(np.exp(-15/isi)), seed=seed)
    training_windows, evaluation_windows = round(training_s/15), round(evaluation_s/15)
    untreated_training = collect(reference_env, training_windows, switch_s=switch_s)
    reference_endpoint = copy.deepcopy(reference_env) if evaluation_seeds else None
    untreated_evaluation = collect(reference_env, evaluation_windows,
                                  start_s=training_s, switch_s=switch_s)
    untreated = {key: (np.concatenate([untreated_training[key], untreated_evaluation[key]])
                      if isinstance(untreated_training[key], np.ndarray)
                      else untreated_training[key] + untreated_evaluation[key])
                 for key in untreated_training}
    training = collect(env, training_windows, agent, True, switch_s=switch_s)
    independent_tests = (fresh_evaluations(env, reference_endpoint, agent, threshold,
                                         seed, evaluation_seeds, fresh_evaluation_s)
                         if evaluation_seeds else [])
    evaluation = collect(env, evaluation_windows, agent, False, start_s=training_s,
                         switch_s=switch_s)
    controlled_truth = np.concatenate([training['truth'], evaluation['truth']])
    untreated_mask = seizure_mask(untreated['truth'], threshold, fs=10)
    controlled_mask = seizure_mask(controlled_truth, threshold, fs=10)
    periods = {}
    # Score matching intervals of the same length with the same prehistory and
    # exogenous noise draws. Frozen evaluation retains the active softmax policy.
    intervals = [('Early learning', 0, 3000), ('Late learning', training_s-3000, training_s),
                 ('Frozen evaluation', training_s, training_s+evaluation_s)]
    if switch_s is not None:
        intervals = [('Before change', switch_s-3000, switch_s),
                     ('Early adaptation', switch_s, switch_s+3000),
                     ('Late adaptation', training_s-3000, training_s),
                     ('Frozen evaluation', training_s, training_s+evaluation_s)]
    for name, start, end in intervals:
        a, b = round(start*10), round(end*10)
        first, last = round(start/15), round(end/15)
        all_rows = training['rows'] + evaluation['rows']
        base_score = score(untreated_mask[a:b], untreated['rows'][first:last], config.pulse_amplitude)
        agent_score = score(controlled_mask[a:b], all_rows[first:last], config.pulse_amplitude)
        periods[name] = dict(untreated=base_score, agent=agent_score,
                             suppression_pct=paired_score(base_score, agent_score))
    metadata = dict(tau0=tau0, seed=seed, switch_s=switch_s,
                    condition='slow_to_fast' if switch_s is not None else ('slow' if tau0==800 else 'fast'),
                    model_transitions=training['transitions']+evaluation['transitions'],
                    truth_threshold=threshold,
                    agent_lfp_threshold=env.threshold, calibration_isi_s=isi,
                    calibration_seizures=count_seizures(calibration_mask),
                    calibration_mean_reward=float(np.mean(calibration_rewards)),
                    periods=periods, final_q=agent.reward_matrix.tolist(),
                    final_policy=[agent.policy(s).tolist() for s in range(2)])
    if evaluation_seeds:
        metadata['independent_evaluations'] = independent_tests
    trace = dict(untreated_mask=untreated_mask, agent_mask=controlled_mask,
                 untreated_lfp_min=untreated['lfp_min'], untreated_lfp_max=untreated['lfp_max'],
                 agent_lfp_min=np.concatenate([training['lfp_min'], evaluation['lfp_min']]),
                 agent_lfp_max=np.concatenate([training['lfp_max'], evaluation['lfp_max']]),
                 frequency=np.array([r['frequency'] for r in training['rows']+evaluation['rows']]),
                 reward=np.array([r['reward'] for r in training['rows']+evaluation['rows']]),
                 tau0=np.array([r['tau0'] for r in training['rows']+evaluation['rows']]))
    return metadata, trace, training['rows'] + evaluation['rows'], agent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scenario', choices=['all', 'slow', 'fast', 'switch'], default='slow')
    parser.add_argument('--seeds', type=int, default=1)
    parser.add_argument('--training-s', type=int, default=6000)
    parser.add_argument('--evaluation-s', type=int, default=1500)
    parser.add_argument('--csv', type=Path, help='Optionally save the printed metrics as CSV')
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error('--seeds must be positive')
    if args.training_s < 3000 or args.training_s % 15:
        parser.error('--training-s must be at least 3000 and divisible by 15')
    if args.evaluation_s <= 0 or args.evaluation_s % 15:
        parser.error('--evaluation-s must be positive and divisible by 15')
    if args.scenario in ('switch', 'all') and (args.training_s < 6000 or args.training_s % 30):
        parser.error('Switch runs require at least 6000 training seconds, divisible by 30')
    cases = [('slow', 800., None), ('fast', 400., None),
             ('switch', 800., args.training_s // 2)]
    rows = []
    print('Epileptor-1 / Nagaraj: paired untreated reference; frozen softmax evaluation.')
    for name, tau0, switch_s in cases:
        if args.scenario not in ('all', name):
            continue
        for seed in range(args.seeds):
            print(f'Running {name}, seed {seed} ...', flush=True)
            result, _, _, _ = experiment(tau0, seed, args.training_s,
                                         args.evaluation_s, switch_s=switch_s)
            final = result['periods']['Frozen evaluation']
            row = dict(scenario=name, seed=seed,
                       untreated_burden_pct=final['untreated']['seizure_burden_pct'],
                       agent_burden_pct=final['agent']['seizure_burden_pct'],
                       suppression_pct=final['suppression_pct'],
                       mean_frequency_hz=final['agent']['mean_frequency_hz'],
                       mean_reward=final['agent']['mean_reward'])
            rows.append(row)
            suppression = 'undefined' if row['suppression_pct'] is None else f"{row['suppression_pct']:.1f}%"
            print(f"  Time seizing: untreated {row['untreated_burden_pct']:.1f}%, "
                  f"agent {row['agent_burden_pct']:.1f}%; suppression {suppression}; "
                  f"stimulation {row['mean_frequency_hz']:.2f} Hz")
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f'Saved {args.csv}')


if __name__ == '__main__':
    main()
