"""General tabular TD(0) agent (Nagaraj et al., 2017; discount gamma=0).

The environment provides discrete states and scalar rewards. act() returns a
table column; action_value() converts it to an environment action.
"""
import json
from pathlib import Path
import numpy as np
from scipy.special import softmax


class Agent:
    """Softmax agent with optional Appendix A.3 learning-rate decay.

    beta=exp(-decision_window/ISI) is supplied externally in consistent units.
    count increases for successive matching state/action selections and is
    retained otherwise. Initialization noise is a standard deviation.
    Defaults are engineering defaults, not calibrated paper parameters.
    With learning enabled, the same table continues adapting when environment
    dynamics change. No model parameter or change notification is given to the
    agent; preserving its table and counters is essential to that experiment.
    """

    def __init__(self, n_states, actions, learning_rate=0.1, temperature=0.1,
                 initial_value=0.0, learning=True, seed=None, *,
                 baseline_reward=None, optimistic_offset=0.0,
                 initialization_noise=0.0, final_learning_rate=0.01,
                 decay_beta=None):
        if not isinstance(n_states, (int, np.integer)) or n_states < 1:
            raise ValueError("n_states must be a positive integer")
        actions = np.asarray(actions, dtype=float)
        if actions.ndim != 1 or not actions.size or not np.isfinite(actions).all():
            raise ValueError("actions must be a nonempty finite numeric vector")
        if not np.isfinite(learning_rate) or not 0 < learning_rate <= 1:
            raise ValueError("learning_rate must be in (0, 1]")
        if not np.isfinite(temperature) or temperature <= 0:
            raise ValueError("temperature must be finite and positive")
        if not np.isfinite(final_learning_rate) or not 0 < final_learning_rate <= 1:
            raise ValueError("final_learning_rate must be in (0, 1]")
        if decay_beta is not None:
            if not np.isfinite(decay_beta) or not 0 < decay_beta < 1:
                raise ValueError("decay_beta must be in (0, 1)")
            if final_learning_rate > learning_rate:
                raise ValueError("final_learning_rate must not exceed learning_rate")
        center = initial_value if baseline_reward is None else baseline_reward
        if not np.isfinite([center, optimistic_offset, initialization_noise]).all():
            raise ValueError("Initialization parameters must be finite")
        if min(optimistic_offset, initialization_noise) < 0:
            raise ValueError("Offset and noise must be nonnegative")
        self.actions = actions.copy()
        self.learning_rate = float(learning_rate)
        self.temperature = float(temperature)
        self.learning = bool(learning)
        self.decay_beta = decay_beta
        self.final_learning_rate = float(final_learning_rate)
        self.random_number = np.random.default_rng(seed)
        self.reward_matrix = np.full((n_states, len(actions)), center + optimistic_offset,
                                     dtype=float)
        if initialization_noise:
            self.reward_matrix += self.random_number.normal(
                0, initialization_noise, self.reward_matrix.shape)
        self.repeat_count = 0
        self.update_count = 0
        self.visit_counts = np.zeros_like(self.reward_matrix, dtype=np.int64)
        self._previous_pair = None
        self.last_update = None

    @staticmethod
    def _index(value, size, name):
        if not isinstance(value, (int, np.integer)) or not 0 <= value < size:
            raise ValueError(f"{name} must be an integer in [0, {size})")
        return int(value)

    @property
    def current_learning_rate(self):
        if self.decay_beta is None:
            return self.learning_rate
        return ((self.learning_rate - self.final_learning_rate)
                * self.decay_beta ** self.repeat_count + self.final_learning_rate)

    def policy(self, state):
        """Return probabilities without sampling or mutating counters."""
        state = self._index(state, self.reward_matrix.shape[0], "state")
        if not np.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError("temperature must be finite and positive")
        values = self.reward_matrix[state]
        if not np.isfinite(values).all():
            raise ValueError("Q values must be finite")
        # Shift before scaling to avoid overflow for large Q values. SciPy
        # handles exponentiation and normalization; NumPy retains seeded draws.
        with np.errstate(over="ignore", under="ignore"):
            return softmax((values - values.max()) / self.temperature)

    def act(self, state, activity=None, *, greedy=False):
        """Return an index; optional activity accepts the baseline call signature.

        learning=False freezes learning, retaining softmax exploration.
        greedy=True is a separate evaluation extension with random tie breaking.
        """
        probabilities = self.policy(state)
        if greedy:
            values = self.reward_matrix[state]
            action = int(self.random_number.choice(np.flatnonzero(values == values.max())))
        else:
            action = int(self.random_number.choice(len(self.actions), p=probabilities))
        if self.learning:
            pair = (int(state), action)
            if pair == self._previous_pair:
                self.repeat_count += 1
            self._previous_pair = pair
        return action

    def action_value(self, action_index):
        """Translate a table column into an environment action, e.g. Hz."""
        index = self._index(action_index, len(self.actions), "action_index")
        return float(self.actions[index])

    def update(self, state, action_index, reward):
        """Learn from the pair that produced reward, not the next state."""
        state = self._index(state, self.reward_matrix.shape[0], "state")
        index = self._index(action_index, len(self.actions), "action_index")
        if not np.isscalar(reward) or not np.isfinite(reward):
            raise ValueError("reward must be a finite scalar")
        if not self.learning:
            return None
        alpha = self.current_learning_rate
        error = float(reward) - float(self.reward_matrix[state, index])
        self.reward_matrix[state, index] += alpha * error
        self.visit_counts[state, index] += 1
        self.update_count += 1
        self.last_update = dict(state=int(state), action_index=index,
                               reward=float(reward), prediction_error=error,
                               learning_rate=alpha,
                               q_value=float(self.reward_matrix[state, index]))
        return self.last_update.copy()

    def save(self, path):
        """Save JSON, including RNG and counters for exact training continuation."""
        data = dict(version=1, actions=self.actions.tolist(),
                    reward_matrix=self.reward_matrix.tolist(),
                    learning_rate=self.learning_rate, temperature=self.temperature,
                    learning=self.learning, decay_beta=self.decay_beta,
                    final_learning_rate=self.final_learning_rate,
                    repeat_count=self.repeat_count, update_count=self.update_count,
                    visit_counts=self.visit_counts.tolist(),
                    previous_pair=self._previous_pair, last_update=self.last_update,
                    rng_state=self.random_number.bit_generator.state)
        Path(path).write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")

    @classmethod
    def load(cls, path):
        """Restore a saved agent without pickle execution."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data["version"] != 1:
            raise ValueError("Unsupported checkpoint version")
        matrix = np.asarray(data["reward_matrix"], dtype=float)
        if matrix.ndim != 2 or not np.isfinite(matrix).all():
            raise ValueError("Invalid checkpoint Q table")
        agent = cls(matrix.shape[0], data["actions"],
                    learning_rate=data["learning_rate"], temperature=data["temperature"],
                    learning=data["learning"], decay_beta=data["decay_beta"],
                    final_learning_rate=data["final_learning_rate"])
        visits = np.asarray(data["visit_counts"], dtype=np.int64)
        if matrix.shape != agent.reward_matrix.shape or visits.shape != matrix.shape:
            raise ValueError("Invalid checkpoint dimensions")
        if np.any(visits < 0):
            raise ValueError("Invalid checkpoint visit counts")
        agent.reward_matrix[:] = matrix
        agent.visit_counts[:] = visits
        agent.repeat_count = int(data["repeat_count"])
        agent.update_count = int(data["update_count"])
        if min(agent.repeat_count, agent.update_count) < 0:
            raise ValueError("Invalid checkpoint counters")
        pair = data["previous_pair"]
        if pair is not None:
            agent._previous_pair = (cls._index(pair[0], matrix.shape[0], "state"),
                                    cls._index(pair[1], matrix.shape[1], "action_index"))
        agent.last_update = data["last_update"]
        agent.random_number.bit_generator.state = data["rng_state"]
        return agent

