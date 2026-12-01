# NeuroControl-RL
Reinforcement learning for adaptive closed-loop seizure control in computational brain models.

Create and activate a virtual environment, then install dependencies:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

For a Linux/macOS remote machine, check out this experiment branch and use:

```bash
git clone --branch experiments_ep2 https://github.com/IvaPapukchieva/NeuroControl-RL.git
cd NeuroControl-RL
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Run the commands below from the repository root. Experiment scripts work without
a graphical desktop; figures are saved to files. Generated results and fitted
checkpoints are recreated by the scripts and are not included in Git.

Run checks from the repository root:

```powershell
python -m unittest discover -s prototype/test -p "test_*.py"
```

## Simple Epileptor-1 experiments

All experiment orchestration is in `run_experiments.py`, using the shared
six-state Nagaraj environment and tabular agent in `prototype/`.
It prints a short summary and creates no files unless `--csv` is supplied.

```powershell
python run_experiments.py
python run_experiments.py --scenario fast
python run_experiments.py --scenario switch --seeds 3
python run_experiments.py --scenario all --csv results/summary.csv
```

Defaults: one seed, 6000 seconds of training and 1500 seconds of frozen-policy
evaluation, preceded by untreated settling and calibration. The switch case
changes tau0 from 800 to 400 halfway through training without resetting the
agent. Each run compares against a paired untreated reference. Frozen evaluation
retains softmax exploration. Relative suppression is undefined when the reference
has no seizures. These are model experiments with calibrated thresholds, not
clinical results or an exact paper replication.

## Epileptor-2

Epileptor-2 controllers use the potassium estimator and four states: low,
medium, high potassium and ictal activity. Observer measurements feed the
estimator. Internal model-activity labels are used only for offline scoring.

The pulled four-state model `ChizhovEpileptor2` remains in `prototype/epileptor.py`,
with presets in `prototype/config.py`. Record a short simulation:

```powershell
python -m prototype.run --duration-ms 1000 --output results/epileptor2_trace.npz
```

The trace contains `K_o, Na_i, V, x_D`, QIF observer voltage, and observer
spike counts per output interval. A one-second run checks execution only.
`SimulationConfig.chizhov_noise_strength` controls interpolated voltage forcing
in mV; legacy TVB models use `noise_nsig` additive-noise intensities.

Run the new Epileptor-2 controller and its simple comparisons:

```powershell
python run_epileptor2.py --seeds 3 --csv results/epileptor2_summary.csv
python run_epileptor2.py --checkpoint results/epileptor2_agent.json
```

This reuses the existing tabular `Agent` with four states from the existing
potassium estimator, softmax selection, and the same immediate-reward update.
The original model, noise, observer, and estimator files are unchanged.
The adapter accelerates their equations; regression tests compare stimulated
and untreated trajectories against `Simulator`, including observer spikes.
Estimator regression is fitted on separate seeds using matching interpolated
noise and observer settings, rather than its standalone Wiener-noise generator.

Protocol: 120 s untreated warmup; 1800 s learning; frozen softmax evaluation on
a separate noise seed for 600 s after its own 120 s untreated warmup. Untreated,
fixed-frequency, untrained and trained policies share evaluation prehistory
and noise. Three training/evaluation seed pairs are used by default. Estimator
training uses seeds 10001/10002, each for 600 s with 60 s warmup. Thresholds are
main's potassium bins 3.6/4.2 mM and observer spike threshold 0.5 Hz. These are
provisional, and estimator quality is reported separately for each controller.

Stimulation is an added external population-voltage drive: `u_stim/gL=100 mV`
for 10 ms, frequencies 0--5 Hz. The derivative input is `100/tau_m` mV/ms;
this is not an electrode-current amplitude from the papers. Reward is
`-log(smoothed observer 2--15 Hz power) - 0.1 * actual pulse frequency`.
Pulse width and amplitude are fixed, so the cost is an amplitude-squared
frequency cost normalized to 0.1 per Hz. Pulse phase persists across windows.

Evaluation reports a **high-rate activity proxy**, not a validated seizure
diagnosis: at least five consecutive seconds with mean population firing above
5 Hz. Hidden model firing and potassium are used only for scoring and supervised
estimator fitting, never as the agent's online observation or reward.
Negative suppression means activity increased relative to untreated. The first
three-seed experiment found that positive pulses worsen this proxy; learning
reduced stimulation relative to an untrained policy but did not beat untreated.
Neither Chizhov paper supplies an RL performance target for this controller.
Epileptor-1 uses different dynamics and a different seizure metric, so its
suppression percentages are contextual comparisons, not a direct ranking.

Generated results and local virtual environments are ignored by Git.

Run the fixed-stimulation sweep with `python run_stimulation_sweep.py`.
It screens 36 combinations (signed inputs -100/-25/+25/+100 mV, widths
1/10/50 ms, frequencies 1/3/5 Hz) on seeds 0/1 for 300 s after 120 s warmup.
One setting per polarity is selected by activity burden, breaking ties by
amplitude-squared duty. Confirmation uses separate seeds 101/102/103, 600 s
treatment and 120 s untreated recovery; all settings share noise and prehistory.
CSV metrics and one representative seed-101 trace figure are saved under
`results/stimulation_sweep/`. The signed input is normalized population drive,
not an electrode voltage. This experiment fits no estimator and trains no agent.
Inspect mean firing alongside sustained-activity burden: the first sweep found
that +25 mV/10 ms/1 Hz lowered the burden proxy while increasing mean firing.
It therefore does not establish a successful suppression action.

## Short, charge-balanced current actions

`python run_current_actions.py` compares off, fixed 1/3 Hz, an estimated-potassium
heuristic (1 Hz when K_hat >=4.2 mM), uniform untrained actions, and the same
tabular agent restricted to off/1/3 Hz. Three seeds train for 1800 s and evaluate
for 600 s on separate noise seeds after 120 s untreated warmup. The estimator
is fitted on independent seeds with the same waveform. Main's model, observer,
noise and estimator source files are unchanged.

The effective population current has a 20 nA leading phase lasting 0.1 ms,
then -2 nA for 1 ms: 2 pC per phase and zero net charge. Using an explicitly
assumed effective conductance of 20 nS, this maps to normalized drives of
+1000/-100 mV. With tau_m=10 ms, the leading phase alone would shift a linear
passive voltage by about 10 mV; it is not a 1000 mV instantaneous voltage jump.
`--current-na` and `--polarity` expose the magnitude and leading model effect.
This is a current-controlled point-model surrogate, not a calibrated electrode
current or evidence of hardware safety. Electrode geometry, impedance, current
transfer, and charge-density limits are outside this model. Zero net charge
alone does not establish safety. The 0.1-ms leading width follows the 2024
experimental timescale; recharge and frequency choices are engineering additions.

Results are saved as `results/current_actions.csv`, including seed-level state
visit counts. The first run showed essentially untreated-level activity; the
agent did not improve suppression. Main's 0.5-Hz spike override assigned 118--119
of 120 training windows to state 3, so state calibration is a clear next task.
The heuristic uses K_hat directly to avoid this override and stimulated at about
0.59 Hz on average. It matched untreated activity rather than suppressing it.

## Potassium-based episode action screen

`python run_potassium_actions.py` retains potassium estimation and its low,
medium, high and ictal state structure. An experiment-specific ictal override
requires elevated estimated potassium AND elevated observer spike rate for five
seconds. Thresholds are selected on separate calibration seed 91000, then fixed;
the first run selected K_hat >=5 mM and observer rate >30 Hz. The original source
of the model, observer and potassium estimator is unchanged. Earlier experiment
scripts retain their original state rules for comparison.

The screen tests 48 charge-balanced actions: signed effective currents 5/20 nA,
leading widths 0.1/0.2 ms, rates 1/5/50 Hz, and symmetric or weaker 1-ms recharge.
Charge magnitude is 0.5--4 pC per phase, with net zero charge. Both phases are
0.1--1 ms; maximum duty is 6%. The assumed effective conductance remains 20 nS.
These are constrained point-model inputs, not electrode safety limits: area,
impedance, field geometry and electrode-to-population current transfer are absent.

At two confirmed potassium-triggered episodes in screening seed 510, each action
branches from the identical model/observer/estimator state and forcing sequence.
The controller applies up to 30 s stimulation only while the estimated ictal
state remains active, followed by 60 s without stimulation. The top three actions
by population firing are checked alongside no stimulation and the previous pulse
on two detected episodes in each of independent seeds 511--513. Model activity
confirms episode selection offline; it never drives the controller. This study
excludes false detections from intervention scoring and does not establish full
deployment efficacy. State validation separately reports false detections.

Compact files under `results/potassium_actions/` contain calibration parameters,
classification metrics, all screening actions and paired held-out episode data.
Time to five consecutive quiet seconds is capped at 30 s for unresolved episodes;
it is not a validated seizure-termination measure. Read it alongside treatment
and follow-up firing and high-rate time to avoid mistaking fragmentation for
suppression. Episodes naturally resolve, so improvement requires beating their
paired untreated branches.
