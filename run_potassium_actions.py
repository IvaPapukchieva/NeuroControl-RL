"""Validate potassium-based states, then compare episode-triggered current actions.

Model/observer/estimator equations remain unchanged. Internal population firing
labels are used only for offline calibration/scoring and confirming test episodes.
Only estimated potassium and observer spikes enter the controller.
"""
import copy
import csv
import itertools
from pathlib import Path
import numpy as np

from prototype.epileptor2_environment import Epileptor2Environment
from run_epileptor2 import collect, fit_estimator
from prototype.activity_reference import ActivityReference, detector_scores

CONFIG = dict(amplitude_mV=1000., pulse_width_ms=.1, recharge_ratio=10., dt_ms=.02,
              max_frequency_hz=50.)


class PotassiumStates:
    def __init__(self, k_threshold, rate_threshold):
        self.k_threshold, self.rate_threshold = k_threshold, rate_threshold
        self.count, self.state = 0, 0

    def push(self, potassium, rates):
        labels = []
        for k, rate in zip(potassium, rates):
            active = k >= self.k_threshold and rate > self.rate_threshold
            self.count = self.count+1 if active else 0
            self.state = 3 if self.count >= 5 else int(np.searchsorted((3.6,4.2), k))
            labels.append(self.state == 3)
        return np.asarray(labels)


def write_csv(path, rows):
    with path.open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def trace(env, seconds=600):
    data=collect(env,seconds)
    return {key:np.concatenate([r[key] for r in data]) for key in (
        'population_rate','observer_rate','K','K_hat')}


def calibrate(weights):
    env=Epileptor2Environment(seed=91000,duration_s=720,weights=weights,**CONFIG)
    env.step(0,seconds=120)
    data=trace(env)
    reference=ActivityReference().push(data['population_rate'])
    candidates=[]
    for k,rate in itertools.product((3.6,4.2,5.,6.),(.5,10.,20.,30.,40.,50.)):
        predicted=PotassiumStates(k,rate).push(data['K_hat'],data['observer_rate'])
        score=detector_scores(predicted,reference)['balanced_accuracy']
        candidates.append((score,k,rate))
    _,k,rate=max(candidates)
    return k,rate


def snapshots(weights, thresholds, seed, max_episodes=2):
    env=Epileptor2Environment(seed=seed,duration_s=900,weights=weights,**CONFIG)
    warm=env.step(0,seconds=120)
    detector=PotassiumStates(*thresholds)
    detector.push(warm['K_hat'],warm['observer_rate'])
    truth=ActivityReference()
    truth.push(warm['population_rate'])
    records={key:[] for key in ('population_rate','observer_rate','K','K_hat')}
    predicted,reference,episodes=[],[],[]
    false_triggers,previous,last_capture=0,detector.state==3,-1000
    for second in range(600):
        data=env.step(0,seconds=1)
        for key in records:
            records[key].extend(data[key])
        detected=bool(detector.push(data['K_hat'],data['observer_rate'])[-1])
        actual=bool(truth.push(data['population_rate'])[-1])
        predicted.append(detected)
        reference.append(actual)
        if detected and not previous:
            false_triggers += int(not actual)
            # Confirmed ongoing episodes for the matched intervention experiment.
            # Confirmation is offline study selection, not controller input.
            if actual and second-last_capture >= 30 and len(episodes)<max_episodes:
                episodes.append((copy.deepcopy(env),copy.deepcopy(detector),seed,second))
                last_capture=second
        previous=detected
    data={key:np.asarray(values) for key,values in records.items()}
    rows=[]
    for name,labels in (('main spike override',data['observer_rate']>.5),
                        ('calibrated potassium+observer',predicted)):
        scores=detector_scores(labels,reference)
        labels_array=np.asarray(labels,bool)
        false_count=int(np.sum(labels_array & ~np.r_[False,labels_array[:-1]] &
                               ~np.asarray(reference,bool)))
        row=dict(seed=seed,rule=name,**scores,
                 potassium_mae_mM=float(np.mean(abs(data['K']-data['K_hat']))),
                 potassium_bin_accuracy=float(np.mean(np.searchsorted((3.6,4.2),data['K']) ==
                                                      np.searchsorted((3.6,4.2),data['K_hat']))),
                 confirmed_snapshots=len(episodes),false_triggers=false_count,
                 calibrated_K_threshold=thresholds[0],calibrated_rate_threshold=thresholds[1])
        rows.append(row)
    return episodes,rows


def intervene(snapshot, action):
    env,detector,seed,onset=copy.deepcopy(snapshot)
    current,width,frequency,ratio=action
    env.amplitude=current*1000/20.  # Explicit assumed effective conductance, nS.
    env.width,env.recharge_ratio=width,ratio
    if frequency:
        env.phase[0]=1-frequency*env.dt/1000  # Immediate first pulse at trigger.
    rates,ks,estimated,detected=[],[],[],[]
    pulses=0
    quiet_run=0
    time_to_quiet=30
    ended=False
    for second in range(90):
        # Up to 30 s treatment, off as soon as the potassium-based state clears;
        # next 60 s are untreated follow-up to distinguish delay from recovery.
        hz=frequency if second<30 and detector.state==3 else 0.
        data=env.step(hz,seconds=1)
        pulses+=data['pulses']
        labels=detector.push(data['K_hat'],data['observer_rate'])
        detected.extend(labels)
        rates.extend(data['population_rate'])
        ks.extend(data['K'])
        estimated.extend(data['K_hat'])
        quiet_run=quiet_run+1 if data['population_rate'][0]<=5 else 0
        if second<30 and quiet_run>=5 and not ended:
            time_to_quiet=second+1
            ended=True
    rate=np.asarray(rates)
    reference=ActivityReference()
    reference.count,reference.state=5,1  # Confirmed ongoing at branch time.
    return dict(seed=seed,trigger_second=onset,current_nA=current,width_ms=width,
                frequency_hz=frequency,recharge_ratio=ratio,
                charge_per_phase_pC=abs(current)*width,
                max_duty_pct=frequency*width*(1+ratio)/10,
                ended_by_30s=int(ended),restricted_quiet_time_s=time_to_quiet,
                treatment_mean_firing_hz=float(rate[:30].mean()),
                treatment_high_rate_pct=float(np.mean(rate[:30]>5)*100),
                followup_mean_firing_hz=float(rate[30:].mean()),
                followup_high_rate_pct=float(np.mean(rate[30:]>5)*100),
                pulses=pulses,potassium_mae_mM=float(np.mean(abs(np.asarray(ks)-estimated))),
                detection_balanced_accuracy=detector_scores(detected,
                    reference.push(rate))['balanced_accuracy'])


def key(row):
    return tuple(row[name] for name in ('current_nA','width_ms','frequency_hz','recharge_ratio'))


def main():
    output=Path('results/potassium_actions')
    output.mkdir(parents=True,exist_ok=True)
    print('Fitting matching potassium estimator; calibrating state rule...',flush=True)
    weights=fit_estimator(amplitude=1000.,pulse_width_ms=.1,recharge_ratio=10.,dt_ms=.02,
                           max_frequency_hz=50.)
    thresholds=calibrate(weights)
    np.savez(output/'calibration.npz',weights=weights,potassium_bins=[3.6,4.2],
             ictal_K_threshold=thresholds[0],ictal_observer_rate_threshold=thresholds[1],
             consecutive_seconds=5,effective_gL_nS=20.)
    print(f'Calibrated ictal condition: K_hat >= {thresholds[0]} mM and observer rate > '
          f'{thresholds[1]} Hz for 5 seconds',flush=True)
    screening,screen_classification=snapshots(weights,thresholds,510)
    if not screening:
        raise RuntimeError('No confirmed screening episodes; action ranking is not justified')
    # Both phases lie in 0.1--1 ms: symmetric, or a weaker 1-ms recharge.
    # Widths resemble device pulse timescales; model current is NOT calibrated
    # to electrode current, charge density or a hardware safety envelope.
    actions=[(current,width,hz,ratio)
             for current,width,hz in itertools.product((-20.,-5.,5.,20.),(.1,.2),(1.,5.,50.))
             for ratio in (1.,1./width)]
    baseline=(0.,.1,0.,10.)
    screening_rows=[]
    for index,action in enumerate([baseline]+actions):
        print(f'Screen action {index+1}/{len(actions)+1}',flush=True)
        screening_rows.extend(intervene(snapshot,action) for snapshot in screening)
    # Rank by total population firing, not the previously misleading sustained
    # burden alone. Confirm selected actions on new seeds without re-tuning.
    def score(action):
        group=[r for r in screening_rows if key(r)==action]
        return (np.mean([r['treatment_mean_firing_hz'] for r in group]),
                abs(action[0])*action[1]*action[2])
    selected=list(dict.fromkeys([baseline,(20.,.1,1.,10.)]+sorted(actions,key=score)[:3]))
    validation,classification=[],[]
    for seed in (511,512,513):
        episodes,labels=snapshots(weights,thresholds,seed)
        classification.extend(labels)
        print(f'Validation seed {seed}: {len(episodes)} confirmed detected episodes',flush=True)
        for action in selected:
            validation.extend(intervene(snapshot,action) for snapshot in episodes)
    if not validation:
        raise RuntimeError('No held-out confirmed episodes; no efficacy estimate')
    write_csv(output/'classification.csv',screen_classification+classification)
    write_csv(output/'screen.csv',screening_rows)
    write_csv(output/'held_out.csv',validation)
    print('\nState identification on held-out untreated traces:')
    for rule in dict.fromkeys(r['rule'] for r in classification):
        group=[r for r in classification if r['rule']==rule]
        print(rule, {k:round(100*np.mean([r[k] for r in group]),1)
                    for k in ('sensitivity','specificity','balanced_accuracy','potassium_bin_accuracy')})
    print('\n| Current nA | Width ms | Hz | Recharge ratio | Quiet by 30s % | Firing Hz | Quiet time s* |')
    print('|---:|---:|---:|---:|---:|---:|---:|')
    for action in selected:
        group=[r for r in validation if key(r)==action]
        values=[np.mean([r[k] for r in group]) for k in (
            'ended_by_30s','treatment_mean_firing_hz','restricted_quiet_time_s')]
        print(f'| {action[0]:g} | {action[1]:g} | {action[2]:g} | {action[3]:g} | '
              f'{100*values[0]:.1f} | {values[1]:.2f} | {values[2]:.2f} |')
    print('* Time to 5 consecutive quiet seconds; unresolved episodes capped at 30 s.')
    print('These are paired detected-episode experiments, not full deployment or hardware validation.')


if __name__=='__main__':
    main()
