"""
Takes an action from agent.py and executes 15 seconds of stimulation (15 000 steps)
and gives the requested pulse to the state at (0, 500, 1000, ...) and reports how good it was
- based on the chosen action by the agent we apply the stimulus
- advance the simulation
- Reward uses the corrected interpretation -log(smoothed power) - stimulation cost.
"""

import numpy as np
from prototype.reward import calculate_reward

from tvb import simulator
from tvb.simulator.integrators import EulerStochastic
from tvb.simulator.noise import Additive
from tvb.simulator.models.epileptor import Epileptor
from prototype.epileptor import NagarajEpileptor
from prototype.features import lfp, FeatureExtractor
from prototype.plot import plot_state_space, plot_seizure_trajectory, plot_seizure_signals
from prototype.config import CONFIGS, SimulationConfig
from prototype.simulator import Simulator

config = CONFIGS["fast"]


def print_state(state, step, config=config):
    values = ', '.join(f'{name}={value:.6f}' for name, value in
                       zip(config.model_class.state_variables, state[:, 0, 0]))
    print(f't = {step * config.step_size:.3f} ms | {values}')

    print("-" * 80)
    if not np.all(np.isfinite(state)):
        raise RuntimeError(f"Non-finite state at step {step}")

def run_simulation(config: SimulationConfig):

    simulator = Simulator(config)
    print("Initial state:", simulator.state)
    print("Total steps:", simulator.total_steps)
    #Initialize return arrays for LFP and features
    fe = FeatureExtractor(fs=config.fs)
    low, high, last_power = [], [], []
    x1, x2, z, lfp_values = [], [], [], []
    states, observer_voltage, observer_spikes = [], [], []

    s = 0
    steps_per_sampple = round(config.sampling_interval / config.step_size)
    for step in range(simulator.total_steps):
        state = simulator.next_state()

        # Generate LFP every 1 ms
        if (step+1) % steps_per_sampple == 0:
            s+=1
            # Get LFP signal from the current state
            signal = simulator.observe_lfp(state)
            lfp_values.append(signal)
            states.append(state.copy())
            observer_voltage.append(simulator.observer_voltage)
            observer_spikes.append(simulator.observer_spiked)
            # Append state for data
            x1.append(state[0, 0, 0])
            x2.append(state[3, 0, 0])
            z.append(state[2, 0, 0])

            # Update filters and state estimate
            fe.push(signal)
            # Append filtered signal for data
            low.append(fe.last_low)
            high.append(fe.last_high)
            last_power.append(fe.last_power)
            

        # Apply scheduled stimulation pulse to z

        # return filtered data
    print("Expected samples:", config.simulation_length)
    print("LFP samples:", len(lfp_values))
    print("Feature samples:", len(low), len(high), len(last_power))
    print("z samples:", len(z))
    result = {
        "time": np.arange(1, len(lfp_values) + 1) * config.sampling_interval,
        "low": np.array(low),
        "high": np.array(high),
        "last_power": np.array(last_power),
        "x1": np.array(x1),
        "x2": np.array(x2),
        "z": np.array(z),
        "lfp": np.array(lfp_values),
        "states": np.array(states),
        "state_variables": simulator.model.state_variables,
        "observer_voltage": np.array(observer_voltage),
        "observer_spikes": np.array(observer_spikes),
    }
    for index, name in enumerate(simulator.model.state_variables):
        result[name] = result['states'][:, index, 0, 0]
    if simulator.observer is not None:
        # Six-state names have no physical meaning for Epileptor-2.
        for name in ('x1', 'x2', 'z'):
            result.pop(name, None)
    return result

if __name__ == '__main__':
    data = run_simulation(config)
    plot_seizure_signals(data)
