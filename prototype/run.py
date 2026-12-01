"""Record an Epileptor-2 trajectory for agent development."""

import argparse
from dataclasses import replace
from pathlib import Path
import numpy as np
from prototype.config import CONFIGS
from prototype.simulator import Simulator


def main():
    parser = argparse.ArgumentParser(description='Record Epileptor-2 and its QIF observer.')
    parser.add_argument('--duration-ms', type=float, default=1000.0)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output', type=Path, default=Path('results/epileptor2_trace.npz'))
    args = parser.parse_args()
    config = replace(CONFIGS['chizhov_2018'], simulation_length=args.duration_ms,
                     noise_seed=args.seed)
    sim = Simulator(config)
    every = round(config.sampling_interval / config.step_size)
    states, voltage, spike_counts = [], [], []
    spikes = 0
    for step in range(sim.total_steps):
        state = sim.next_state()
        spikes += int(sim.observer_spiked)
        if (step + 1) % every == 0:
            states.append(state.copy())
            voltage.append(sim.observer_voltage)
            spike_counts.append(spikes)
            spikes = 0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, states=np.asarray(states),
                        state_variables=sim.model.state_variables,
                        time=np.arange(1, len(states) + 1) * config.sampling_interval,
                        observer_voltage=voltage, observer_spike_counts=spike_counts,
                        seed=args.seed)
    print(f'Saved {len(states)} Epileptor-2 samples to {args.output}')


if __name__ == '__main__':
    main()

