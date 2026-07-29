import os
from collections import namedtuple, deque, defaultdict
import random
from typing import List, Tuple
import numpy as np
from gymnasium import spaces
from tqdm import tqdm
import matplotlib.pyplot as plt

from gym_macro_overcooked.overcooked_env_ma import Overcooked_Env_MA, MA_ACTIONDIX


class Overcooked_Env_MA_Encoder(Overcooked_Env_MA):
    """
    Simple encoder that faithfully encodes the current observation state.
    Only focuses on encoding what is actually observed, not fixing environment inconsistencies.
    Decoding and state restoration handle the full environment manipulation.
    """

    def __init__(self, rewardDict: dict, map_file: str = " ", debug=False,
                 max_steps=100, merge_action_spaces=False):
        """
        Initialize the environment with simple state encoding capabilities.

        Parameters
        ----------
        rewardDict : dict
            The dictionary of rewards for the environment.
        map_file : str
            The file path of the map file.
        debug : bool
            Whether to print debug information.
        max_steps : int
            Maximum number of steps before termination.
        merge_action_spaces : bool
            Whether to merge action spaces into MultiDiscrete.
        """
        super().__init__(rewardDict, map_file, debug=debug, max_steps=max_steps,
                         restricted_actions=defaultdict(lambda: 0))
        self.merge_action_spaces = merge_action_spaces

        # Set up action spaces if needed
        if self.merge_action_spaces:
            self.action_space = spaces.MultiDiscrete([len(MA_ACTIONDIX)] * self.n_agent)

        if debug:
            print(f"Simple Encoder initialized for faithful observation encoding")

    def step(self, action):
        """Override step method to include encoded observations if requested."""
        raw_obs, rewards, done, info = super().run(action)

        if self.merge_action_spaces:
            rewards = sum(rewards)

        # Always store the raw observation and encoded state in info
        info['raw_obs'] = raw_obs
        # Add available actions for each agent
        available_actions = self.get_avail_macro_actions()
        info['available_actions'] = tuple(available_actions)

        # Return encoded observation if requested
        return raw_obs, rewards, done, info

    def reset(self):
        """Override reset method to include encoded observations if requested."""
        raw_obs, _ = super().reset()
        return raw_obs

    def render(self, mode='rgb_array'):
        if mode == 'rgb_array':
            return self.game.get_image_obs()
        elif mode == 'human':
            return self.game.on_render()
        return None


class QTable:
    class ActionDict:
        def __init__(self, default_q_value: float = 0.0):
            self.action_dict = {}
            self.default_q_value = default_q_value

        def __getitem__(self, action: Tuple[int, ...]) -> float:
            return self.action_dict.get(action, self.default_q_value)

        def __setitem__(self, action: Tuple[int, ...], q_value: float):
            self.action_dict[action] = q_value

        def __contains__(self, action: Tuple[int, ...]) -> bool:
            return action in self.action_dict

        def __len__(self) -> int:
            return len(self.action_dict)

        def keys(self):
            return self.action_dict.keys()

        def values(self):
            return self.action_dict.values()

        def items(self):
            return self.action_dict.items()

        def get_best_action(self) -> Tuple[Tuple[int, ...], float]:
            if not self.action_dict:
                return None, self.default_q_value

            best_action = max(self.action_dict, key=self.action_dict.get)
            return best_action, self.action_dict[best_action]

    def __init__(self, default_q_value: float = 0.0):
        self.state_dict = {}
        self.default_q_value = default_q_value

    def __setitem__(self, state: np.ndarray, action_dict: 'QTable.ActionDict'):
        state_key = self._state_to_key(state)
        self.state_dict[state_key] = action_dict

    def __getitem__(self, state: np.ndarray) -> 'QTable.ActionDict':
        state_key = self._state_to_key(state)
        if state_key not in self.state_dict:
            self.state_dict[state_key] = QTable.ActionDict(self.default_q_value)
        return self.state_dict[state_key]

    def __contains__(self, state: np.ndarray) -> bool:
        state_key = self._state_to_key(state)
        return state_key in self.state_dict

    def __len__(self) -> int:
        return len(self.state_dict)

    def _state_to_key(self, state: np.ndarray) -> tuple:
        return tuple(state.flatten().tolist())

    def _key_to_state(self, key: tuple) -> np.ndarray:
        return np.array(key)

    def get_q_value(self, state: np.ndarray, action: Tuple[int, ...]) -> float:
        return self[state][action]

    def set_q_value(self, state: np.ndarray, action: Tuple[int, ...], q_value: float):
        self[state][action] = q_value

    def get_best_action(self, state: np.ndarray) -> Tuple[Tuple[int, ...], float]:
        return self[state].get_best_action()

    def get_all_states(self) -> List[np.ndarray]:
        return [self._key_to_state(key) for key in self.state_dict.keys()]

    def save_to_file(self, filepath: str):
        save_data = {
            'state_dict': self.state_dict,
            'default_q_value': self.default_q_value
        }
        np.save(filepath, save_data)

    @classmethod
    def load_from_file(cls, filepath: str) -> 'QTable':
        if not os.path.exists(filepath):
            raise FileNotFoundError(
                f"Q-table cache not found: {filepath}. "
                "Run the Q-table precompute step for this level before using cached planners."
            )
        save_data = np.load(filepath, allow_pickle=True).item()
        q_table = cls(save_data['default_q_value'])
        for state_key, action_dict_data in save_data['state_dict'].items():
            action_dict = cls.ActionDict(save_data['default_q_value'])
            action_dict.action_dict = action_dict_data.action_dict
            q_table.state_dict[state_key] = action_dict
        return q_table

    def print_summary(self):
        print(f"Q-Table Summary:")
        print(f"  Number of states: {len(self)}")
        print(f"  Default Q-value: {self.default_q_value}")
        total_actions = sum(len(action_dict) for action_dict in self.state_dict.values())
        print(f"  Total state-action pairs: {total_actions}")
        if self.state_dict:
            avg_actions_per_state = total_actions / len(self.state_dict)
            print(f"  Average actions per state: {avg_actions_per_state:.2f}")


# Simple transition structure for replay buffer
Transition = namedtuple('Transition', ['state', 'action', 'reward', 'next_state', 'done'])


class ReplayBuffer:
    """Efficient hash-based deduplication replay buffer."""

    def __init__(self, capacity: int = 10000):
        self.capacity = capacity
        self.buffer = deque(maxlen=capacity)
        self.seen_hashes = set()  # Store compact hashes instead of full tuples
        self.hash_buffer = deque(maxlen=capacity)  # Track hashes in same order as buffer

    def _hash_transition(self, transition: Transition) -> int:
        """Create efficient hash from transition - much faster than tuple conversion."""
        # Use numpy's built-in hash for arrays + simple tuple hash
        state_hash = hash(transition.state.tobytes())  # Very fast for numpy arrays
        next_state_hash = hash(transition.next_state.tobytes())

        # Combine all components into single hash
        combined = (state_hash, transition.action,
                    int(transition.reward * 1000),  # Handle float precision
                    next_state_hash, transition.done)
        return hash(combined)

    def add(self, transition: Transition):
        """Add transition with efficient hash-based deduplication."""
        trans_hash = self._hash_transition(transition)

        if trans_hash not in self.seen_hashes:
            # Add new transition
            self.buffer.append(transition)
            self.hash_buffer.append(trans_hash)
            self.seen_hashes.add(trans_hash)

            # Handle capacity overflow - remove oldest hash when buffer rotates
            if len(self.hash_buffer) == self.capacity and len(self.seen_hashes) > self.capacity:
                # Rebuild seen_hashes from current buffer (much smaller operation)
                self.seen_hashes = set(self.hash_buffer)

    def sample(self, batch_size: int) -> List[Transition]:
        return random.sample(list(self.buffer), min(batch_size, len(self.buffer)))

    def __len__(self) -> int:
        return len(self.buffer)

    def get_all_transitions(self) -> List[Transition]:
        """Get all transitions efficiently."""
        return list(self.buffer)


class QTrainer:
    """Q-Learning trainer with integrated evaluation and visualization."""

    def __init__(
            self,
            env,
            eval_env,
            q_table: QTable,
            task_name: str,
            learning_rate: float = 0.1,
            gamma: float = 0.99,
            greedy_ratio: float = 0.3,
            softmax_ratio: float = 0.5,
            random_ratio: float = 0.2,
            softmax_temperature: float = 1.0,
            replay_buffer_size: int = 100000,
            update_frequency: int = 50,  # Steps to collect before full buffer training
            update_times: int = 1,  # How many full buffer passes per training session
            # Evaluation parameters
            eval_frequency: int = 0,  # 0 means no periodic evaluation
            eval_episodes: int = 50,
            viz_episodes: int = 3,
            save_frequency: int = 0,  # 0 means no periodic saving
            log_dir: str = "./q_table_logs",
            viz_dir: str = "./visualizations",
    ):
        # Core training components
        self.env = env
        self.eval_env = eval_env
        self.q_table = q_table
        self.task_name = task_name
        self.learning_rate = learning_rate
        self.gamma = gamma
        self.softmax_temperature = softmax_temperature

        # Action selection ratios (normalized)
        total_ratio = greedy_ratio + softmax_ratio + random_ratio
        self.greedy_ratio = greedy_ratio / total_ratio
        self.softmax_ratio = softmax_ratio / total_ratio
        self.random_ratio = random_ratio / total_ratio

        # Buffer and training parameters
        self.replay_buffer = ReplayBuffer(replay_buffer_size)
        self.update_frequency = update_frequency  # Steps between training sessions
        self.update_times = update_times  # Full buffer passes per training session
        self.buffer_training_threshold = max(1000, replay_buffer_size // 10)  # Min samples for training

        # Action space - will be updated by available actions from environment
        self.action_dims = env.action_space.nvec
        self.all_actions = self._generate_all_actions()
        self.current_available_actions = None  # Store current step's available actions

        # Training statistics
        self.episode_rewards = []
        self.episode_lengths = []
        self.total_updates = 0
        self.total_steps = 0
        self.training_sessions = 0

        # Evaluation and saving configuration
        self.eval_frequency = eval_frequency
        self.eval_episodes = eval_episodes
        self.viz_episodes = viz_episodes
        self.save_frequency = save_frequency
        self.log_dir = log_dir
        self.viz_dir = viz_dir

        # Create output directories
        os.makedirs(self.log_dir, exist_ok=True)
        os.makedirs(self.viz_dir, exist_ok=True)

        # Evaluation results history
        self.evaluation_history = []

    def _generate_all_actions(self) -> List[Tuple[int, ...]]:
        """Generate all possible action combinations for the environment."""
        import itertools
        ranges = [range(dim) for dim in self.action_dims]
        return [tuple(action) for action in itertools.product(*ranges)]

    def _convert_available_actions(self, available_actions) -> List[Tuple[int, ...]]:
        """Convert environment's available actions format to trainer's format.

        Args:
            available_actions: Tuple of two lists, each containing available actions for one agent

        Returns:
            List of valid action tuples that can be taken
        """
        if available_actions is None or len(available_actions) != 2:
            # Fallback to all actions if no available actions provided
            return self.all_actions

        agent1_actions, agent2_actions = available_actions
        valid_actions = []

        # Generate all combinations of available actions for both agents
        for a1 in agent1_actions:
            for a2 in agent2_actions:
                valid_actions.append((a1, a2))

        return valid_actions

    def _select_action(self, state: np.ndarray, available_actions=None) -> Tuple[int, ...]:
        """Select action using current policy, constrained to available actions.

        Args:
            state: Current state
            available_actions: Available actions from environment info

        Returns:
            Selected action tuple
        """
        # Convert available actions to our format
        valid_actions = self._convert_available_actions(available_actions)

        rand_val = random.random()
        if rand_val < self.greedy_ratio:
            return self._greedy_action(state, valid_actions)
        elif rand_val < self.greedy_ratio + self.softmax_ratio:
            return self._softmax_action(state, valid_actions)
        else:
            return self._random_action(valid_actions)

    def _greedy_action(self, state: np.ndarray, valid_actions: List[Tuple[int, ...]]) -> Tuple[int, ...]:
        """Select greedy action from available actions only."""
        action_dict = self.q_table[state]

        # Find best action among valid actions
        best_action = None
        best_q_value = float('-inf')

        for action in valid_actions:
            q_value = action_dict[action]
            if q_value > best_q_value:
                best_q_value = q_value
                best_action = action

        # Fallback to random if no valid action found
        if best_action is None:
            return self._random_action(valid_actions)

        return best_action

    def _softmax_action(self, state: np.ndarray, valid_actions: List[Tuple[int, ...]]) -> Tuple[int, ...]:
        """Select action using softmax policy over available actions only."""
        action_dict = self.q_table[state]

        # Get Q-values for valid actions only
        q_values = []
        for action in valid_actions:
            q_values.append(action_dict[action])

        q_values = np.array(q_values)

        # Apply softmax with temperature
        exp_values = np.exp((q_values - np.max(q_values)) / self.softmax_temperature)
        probabilities = exp_values / np.sum(exp_values)

        # Sample from the distribution
        selected_idx = np.random.choice(len(valid_actions), p=probabilities)
        return valid_actions[selected_idx]

    def _random_action(self, valid_actions: List[Tuple[int, ...]]) -> Tuple[int, ...]:
        """Select random action from available actions only."""
        return random.choice(valid_actions)

    def _update_q_value(self, state: np.ndarray, action: Tuple[int, ...],
                        reward: float, next_state: np.ndarray, done: bool,
                        next_available_actions=None) -> float:
        """Update Q-value with consideration of available actions for next state."""
        current_q = self.q_table.get_q_value(state, action)

        if done:
            target_q = reward
        else:
            # Find best next action among available actions
            if next_available_actions is not None:
                valid_next_actions = self._convert_available_actions(next_available_actions)
                action_dict = self.q_table[next_state]

                # Find max Q-value among valid next actions
                next_max_q = float('-inf')
                for next_action in valid_next_actions:
                    q_val = action_dict[next_action]
                    if q_val > next_max_q:
                        next_max_q = q_val

                # If no valid actions found, use default Q-value
                if next_max_q == float('-inf'):
                    next_max_q = self.q_table.default_q_value
            else:
                # Fallback to standard best action if no available actions info
                _, next_max_q = self.q_table.get_best_action(next_state)

            target_q = reward + self.gamma * next_max_q

        new_q = current_q + self.learning_rate * (target_q - current_q)
        self.q_table.set_q_value(state, action, new_q)
        return abs(target_q - current_q)

    def _should_evaluate(self, steps_completed: int) -> bool:
        """Check if we should run evaluation at current step."""
        return self.eval_frequency > 0 and steps_completed % self.eval_frequency == 0

    def _should_save(self, steps_completed: int) -> bool:
        """Check if we should save model at current step."""
        return self.save_frequency > 0 and steps_completed % self.save_frequency == 0

    def _steps_to_next_eval(self, steps_completed: int) -> int:
        """Calculate steps remaining until next evaluation."""
        if self.eval_frequency <= 0:
            return -1
        return self.eval_frequency - (steps_completed % self.eval_frequency)

    def _run_evaluation(self, steps_completed: int) -> dict:
        """Run evaluation and visualization."""
        print(f"\n--- Eval at step {steps_completed} ---")

        # Standard evaluation
        eval_stats = self._evaluate_policy(
            num_episodes=self.eval_episodes,
            deterministic=True,
            verbose=False
        )

        # Visualization evaluation
        viz_stats = self._evaluate_and_visualize(
            num_episodes=self.viz_episodes,
            step_idx=steps_completed,
            verbose=False
        )

        # Save results
        result = {
            'step': steps_completed,
            'eval_stats': eval_stats,
            'viz_stats': viz_stats
        }
        self.evaluation_history.append(result)

        print(f"Eval: R={eval_stats['mean_reward']:.1f}±{eval_stats['std_reward']:.1f}, "
              f"S={eval_stats['success_rate']:.1%}")

        return result

    def _save_checkpoint(self, steps_completed: int):
        """Save model checkpoint."""
        checkpoint_path = os.path.join(self.log_dir, f"{self.task_name}.npy")
        self.q_table.save_to_file(checkpoint_path)
        print(f"Saved: {os.path.basename(checkpoint_path)}")

    def _evaluate_policy(self, num_episodes: int, deterministic: bool = True, verbose: bool = False) -> dict:
        """Quick evaluation without visualization, using available actions."""
        # Store original ratios
        orig_greedy, orig_softmax, orig_random = self.greedy_ratio, self.softmax_ratio, self.random_ratio

        if deterministic:
            self.greedy_ratio, self.softmax_ratio, self.random_ratio = 1.0, 0.0, 0.0

        episode_rewards = []
        episode_lengths = []
        success_episodes = 0

        try:
            for episode in range(num_episodes):
                env_output = self.eval_env.reset()
                state = env_output[0][0] if isinstance(env_output, tuple) else env_output[0]

                episode_reward = 0
                episode_length = 0

                for step in range(1000):  # Max steps per episode
                    # Get available actions from environment state
                    available_actions = getattr(self.eval_env, 'get_avail_macro_actions', lambda: None)()

                    action = self._select_action(state, available_actions)
                    env_output = self.eval_env.step(action)

                    if len(env_output) == 4:
                        next_obs, reward, done, info = env_output
                        next_available_actions = info.get('available_actions', None)
                    else:
                        next_obs, reward, done = env_output[:3]
                        next_available_actions = None

                    next_state = next_obs[0] if isinstance(next_obs, (list, tuple)) else next_obs
                    episode_reward += reward
                    episode_length += 1
                    state = next_state

                    if done:
                        break

                episode_rewards.append(episode_reward)
                episode_lengths.append(episode_length)
                if episode_reward > 0:
                    success_episodes += 1

        finally:
            # Restore original ratios
            self.greedy_ratio, self.softmax_ratio, self.random_ratio = orig_greedy, orig_softmax, orig_random

        return {
            'mean_reward': np.mean(episode_rewards),
            'std_reward': np.std(episode_rewards),
            'success_rate': success_episodes / num_episodes,
            'episode_rewards': episode_rewards,
            'episode_lengths': episode_lengths
        }

    def _evaluate_and_visualize(self, num_episodes: int, step_idx: int, verbose: bool = False) -> dict:
        """Evaluate with visualization for both policies, using available actions."""
        # Store original ratios
        orig_greedy, orig_softmax, orig_random = self.greedy_ratio, self.softmax_ratio, self.random_ratio

        all_stats = {}
        policies = [
            ("greedy", 1.0, 0.0, 0.0),
            ("training", orig_greedy, orig_softmax, orig_random)
        ]

        for policy_name, greedy_ratio, softmax_ratio, random_ratio in policies:
            self.greedy_ratio, self.softmax_ratio, self.random_ratio = greedy_ratio, softmax_ratio, random_ratio

            episode_rewards = []
            episode_lengths = []
            success_episodes = 0

            for episode in range(num_episodes):
                frames = []
                env_output = self.eval_env.reset()
                state = env_output[0][0] if isinstance(env_output, tuple) else env_output[0]

                # Capture initial frame
                if hasattr(self.eval_env, 'render'):
                    frame = self.eval_env.render(mode='rgb_array')
                    if frame is not None:
                        frames.append(frame)

                episode_reward = 0
                episode_length = 0

                for step in range(1000):
                    # Get available actions from environment state
                    available_actions = getattr(self.eval_env, 'get_avail_macro_actions', lambda: None)()

                    action = self._select_action(state, available_actions)
                    env_output = self.eval_env.step(action)

                    if len(env_output) == 4:
                        next_obs, reward, done, info = env_output
                    else:
                        next_obs, reward, done = env_output[:3]

                    # Capture frame
                    if hasattr(self.eval_env, 'render'):
                        frame = self.eval_env.render(mode='rgb_array')
                        if frame is not None:
                            frames.append(frame)

                    next_state = next_obs[0] if isinstance(next_obs, (list, tuple)) else next_obs
                    episode_reward += reward
                    episode_length += 1
                    state = next_state

                    if done:
                        break

                episode_rewards.append(episode_reward)
                episode_lengths.append(episode_length)
                if episode_reward > 0:
                    success_episodes += 1

                # Save comic for first episode
                if episode == 0 and frames:
                    self._save_episode_comic(frames, policy_name, step_idx)

            all_stats[policy_name] = {
                'mean_reward': np.mean(episode_rewards),
                'std_reward': np.std(episode_rewards),
                'success_rate': success_episodes / num_episodes
            }

        # Restore original ratios
        self.greedy_ratio, self.softmax_ratio, self.random_ratio = orig_greedy, orig_softmax, orig_random

        return all_stats

    def _save_episode_comic(self, frames: List, policy_name: str, step_idx: int):
        """Save episode frames as comic strip."""
        if not frames:
            return

        n_frames = len(frames)
        cols = min(5, n_frames)
        rows = (n_frames + cols - 1) // cols

        fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3))
        if rows == 1 and cols == 1:
            axes = [axes]
        elif rows == 1 or cols == 1:
            axes = axes.flatten()
        else:
            axes = axes.flatten()

        for i, frame in enumerate(frames):
            if i < len(axes):
                axes[i].imshow(frame)
                axes[i].set_title(f"Step {i + 1}", fontsize=10)
                axes[i].axis('off')

        for i in range(len(frames), len(axes)):
            axes[i].axis('off')

        plt.suptitle(f"Task: {self.task_name} | Policy: {policy_name} | Step: {step_idx}",
                     fontsize=14, fontweight='bold')
        plt.tight_layout()

        filename = f"{self.task_name}_step{step_idx}_{policy_name}_comic.png"
        filepath = os.path.join(self.viz_dir, filename)
        plt.savefig(filepath, dpi=150, bbox_inches='tight')
        plt.close()

    def print_config(self):
        """Print trainer configuration."""
        print(f"Q-Learning Trainer Configuration:")
        print(f"  Task: {self.task_name}")
        print(f"  Learning rate: {self.learning_rate}")
        print(f"  Gamma: {self.gamma}")
        print(f"  Softmax temperature: {self.softmax_temperature}")
        print(f"  Action ratios - Greedy: {self.greedy_ratio:.2f}, "
              f"Softmax: {self.softmax_ratio:.2f}, Random: {self.random_ratio:.2f}")
        print(f"  Replay buffer size: {self.replay_buffer.capacity:,}")
        print(f"  Update frequency: {self.update_frequency} steps")
        print(f"  Update times per session: {self.update_times}")
        print(f"  Buffer training threshold: {self.buffer_training_threshold}")
        print(f"  Evaluation frequency: {self.eval_frequency}")
        print(f"  Save frequency: {self.save_frequency}")

    def train_steps(self, total_timesteps: int, max_steps_per_episode: int = 1000):
        """Train with integrated evaluation and visualization, using available actions."""
        # Initial evaluation before training
        print("=== Initial Evaluation ===")
        initial_result = self._run_evaluation(0)
        last_eval_reward = initial_result['eval_stats']['mean_reward']

        pbar = tqdm(total=total_timesteps, desc=f"Training {self.task_name}", unit="step")

        # Use sliding window for all metrics
        recent_td_errors = deque(maxlen=500)
        recent_episode_rewards = deque(maxlen=50)

        episode_count = 0
        current_episode_reward = 0
        current_episode_length = 0
        episode_transitions = []
        last_training_step = 0

        # Initialize first episode
        env_output = self.env.reset()
        state = env_output[0][0] if isinstance(env_output, tuple) else env_output[0]

        steps_completed = 0

        while steps_completed < total_timesteps:
            # Get available actions from environment
            if hasattr(self.env, 'get_avail_macro_actions'):
                available_actions = self.env.get_avail_macro_actions()
            else:
                available_actions = None

            # Take action from available actions only
            action = self._select_action(state, available_actions)
            env_output = self.env.step(action)

            if len(env_output) == 4:
                next_obs, reward, done, info = env_output
                next_available_actions = info.get('available_actions', None)
            else:
                next_obs, reward, done = env_output[:3]
                next_available_actions = None

            next_state = next_obs[0] if isinstance(next_obs, (list, tuple)) else next_obs

            # Store transition with available actions info
            transition = Transition(state, action, reward, next_state, done)
            episode_transitions.append((transition, next_available_actions))
            self.replay_buffer.add(transition)

            current_episode_reward += reward
            current_episode_length += 1
            steps_completed += 1
            self.total_steps += 1
            state = next_state

            # Episode end handling
            if done or current_episode_length >= max_steps_per_episode:
                # Update Q-values from episode transitions with available actions
                td_errors = []
                for transition, next_avail_actions in reversed(episode_transitions):
                    td_error = self._update_q_value(
                        transition.state, transition.action, transition.reward,
                        transition.next_state, transition.done, next_avail_actions
                    )
                    td_errors.append(td_error)
                    self.total_updates += 1

                # Add to sliding windows
                recent_td_errors.extend(td_errors)
                recent_episode_rewards.append(current_episode_reward)

                # Track statistics
                self.episode_rewards.append(current_episode_reward)
                self.episode_lengths.append(current_episode_length)
                episode_count += 1

                # Reset for next episode
                current_episode_reward = 0
                current_episode_length = 0
                episode_transitions = []

                if steps_completed < total_timesteps:
                    env_output = self.env.reset()
                    state = env_output[0][0] if isinstance(env_output, tuple) else env_output[0]

            # Full buffer training when threshold reached
            if steps_completed - last_training_step >= self.update_frequency:
                # Train on entire buffer for specified number of passes
                if len(self.replay_buffer) > 0:
                    total_td_error = 0.0
                    updates_count = 0

                    # Multiple passes through the entire buffer
                    for pass_idx in range(self.update_times):
                        buffer_transitions = self.replay_buffer.get_all_transitions()
                        random.shuffle(buffer_transitions)  # Shuffle for each pass

                        pass_td_errors = []
                        for transition in buffer_transitions:
                            # Note: For buffer training, we don't have available actions info
                            # This is acceptable as it's a retrospective update
                            td_error = self._update_q_value(
                                transition.state, transition.action, transition.reward,
                                transition.next_state, transition.done, None
                            )
                            pass_td_errors.append(td_error)
                            self.total_updates += 1
                            updates_count += 1

                        if pass_td_errors:
                            pass_avg_td = np.mean(pass_td_errors)
                            total_td_error += pass_avg_td

                    # Add training session TD errors to sliding window
                    if self.update_times > 0 and total_td_error > 0:
                        avg_td_error = total_td_error / self.update_times
                        # Add multiple entries to reflect the intensity of this training session
                        recent_td_errors.extend([avg_td_error] * min(50, updates_count // 10))

                    self.training_sessions += 1

                last_training_step = steps_completed

            # Calculate sliding averages for progress bar
            avg_episode_reward = np.mean(recent_episode_rewards) if recent_episode_rewards else 0.0
            avg_td_error = np.mean(recent_td_errors) if recent_td_errors else 0.0
            next_eval_steps = self._steps_to_next_eval(steps_completed)
            steps_since_training = steps_completed - last_training_step

            pbar.set_postfix({
                'Ep': episode_count,
                'AvgR': f'{avg_episode_reward:.1f}',
                'EvalR': f'{last_eval_reward:.1f}',
                'TDE': f'{avg_td_error:.3f}',
                'QS': len(self.q_table),
                'Buf': len(self.replay_buffer),
                'Updates': self.total_updates,
                'TSess': self.training_sessions,
                'NextE': next_eval_steps if next_eval_steps > 0 else 'N/A',
                'Train': f'{steps_since_training}/{self.update_frequency}'
            })

            # Integrated evaluation
            if self._should_evaluate(steps_completed):
                result = self._run_evaluation(steps_completed)
                last_eval_reward = result['eval_stats']['mean_reward']

            # Integrated saving
            if self._should_save(steps_completed):
                self._save_checkpoint(steps_completed)

            pbar.update(1)

        pbar.close()

        # Save final model
        final_path = os.path.join(self.log_dir, f"{self.task_name}.npy")
        self.q_table.save_to_file(final_path)

        print(f"\nTraining completed:")
        print(f"  Steps: {steps_completed}, Episodes: {episode_count}")
        print(f"  Training sessions: {self.training_sessions}")
        print(f"  Final model saved: {self.task_name}.npy")
        print(f"  Q-table size: {len(self.q_table)} states")
        print(f"  Replay buffer size: {len(self.replay_buffer)} transitions")
        print(f"  Total Q-value updates: {self.total_updates}")

        return {
            'steps_completed': steps_completed,
            'episodes_completed': episode_count,
            'training_sessions': self.training_sessions,
            'evaluation_history': self.evaluation_history
        }

if __name__ == "__main__":
    import argparse
    import gymnasium as gym
    import gym_macro_overcooked


    def parse_arguments():
        """Parse command line arguments."""
        parser = argparse.ArgumentParser(description='Train Q-Learning agent with integrated evaluation')

        # Required parameters
        parser.add_argument('--map-file', type=str, required=True,
                            help='Map file (e.g., test_level_a.txt)')
        parser.add_argument('--total-timesteps', type=int, required=True,
                            help='Total training timesteps')
        parser.add_argument('--q-default', type=float, default=0.0,
                            help='Default Q-value (default: 0.0)')
        parser.add_argument('--total-evals', type=int, default=10,
                            help='Total evaluations during training (default: 10)')

        # Training parameters
        parser.add_argument('--learning-rate', type=float, default=0.1,
                            help='Learning rate (default: 0.1)')
        parser.add_argument('--gamma', type=float, default=0.99,
                            help='Discount factor (default: 0.99)')
        parser.add_argument('--greedy-ratio', type=float, default=0.3,
                            help='Greedy action ratio (default: 0.3)')
        parser.add_argument('--softmax-ratio', type=float, default=0.5,
                            help='Softmax action ratio (default: 0.5)')
        parser.add_argument('--random-ratio', type=float, default=0.2,
                            help='Random action ratio (default: 0.2)')
        parser.add_argument('--softmax-temperature', type=float, default=1.0,
                            help='Softmax temperature (default: 1.0)')
        parser.add_argument('--max-steps', type=int, default=100,
                            help='Max steps per episode (default: 100)')

        # Buffer and update parameters
        parser.add_argument('--buffer-size', type=int, default=100000,
                            help='Replay buffer size (default: 100000)')
        parser.add_argument('--update-frequency', type=int, default=50,
                            help='Steps between training sessions (default: 50)')
        parser.add_argument('--update-times', type=int, default=1,
                            help='Full buffer passes per training session (default: 1)')

        # Reward parameters
        parser.add_argument('--reward-chopped', type=float, default=10,
                            help='Reward for chopping (default: 10)')
        parser.add_argument('--reward-correct-delivery', type=float, default=500,
                            help='Reward for correct delivery (default: 500)')
        parser.add_argument('--reward-wrong-delivery', type=float, default=-200,
                            help='Penalty for wrong delivery (default: -200)')
        parser.add_argument('--reward-step-penalty', type=float, default=-1,
                            help='Step penalty (default: -1)')

        # Evaluation parameters
        parser.add_argument('--eval-episodes', type=int, default=50,
                            help='Episodes for evaluation (default: 50)')
        parser.add_argument('--viz-episodes', type=int, default=3,
                            help='Episodes for visualization (default: 3)')

        # Output directories
        parser.add_argument('--log-dir', type=str, default='./q_table_logs',
                            help='Log directory (default: ./q_table_logs)')
        parser.add_argument('--viz-dir', type=str, default='./q_table_logs',
                            help='Visualization directory (default: ./q_table_logs)')
        parser.add_argument('--load-existing', action='store_true',
                            help='Load existing Q-table if available')

        return parser.parse_args()


    def main():
        """Main function with complete parameter support."""
        args = parse_arguments()
        task_name = os.path.splitext(args.map_file)[0]

        print(f"Training Q-Learning: {task_name}")
        print(f"  Timesteps: {args.total_timesteps:,}")
        print(f"  Evaluations: {args.total_evals}")
        print(f"  Buffer size: {args.buffer_size:,}")
        print(f"  Training frequency: {args.update_frequency}")
        print(f"  Training passes: {args.update_times}")
        print(f"  Softmax temperature: {args.softmax_temperature}")

        # Setup environment with reward configuration
        env_params = {
            'rewardDict': {
                "chopped": args.reward_chopped,
                "correct delivery": args.reward_correct_delivery,
                "wrong delivery": args.reward_wrong_delivery,
                "step penalty": args.reward_step_penalty
            },
            'map_file': args.map_file,
            'merge_action_spaces': True,
            'debug': False,
            'max_steps': args.max_steps,
        }

        train_env = Overcooked_Env_MA_Encoder(**env_params)
        eval_env = Overcooked_Env_MA_Encoder(**env_params)

        # Initialize Q-table
        q_table = QTable(default_q_value=args.q_default)
        final_model_path = os.path.join(args.log_dir, f"{task_name}.npy")

        if args.load_existing and os.path.exists(final_model_path):
            try:
                q_table = QTable.load_from_file(final_model_path)
                print(f"Loaded existing Q-table: {len(q_table)} states")
            except Exception as e:
                print(f"Could not load Q-table: {e}")

        # Calculate evaluation frequency
        eval_freq = args.total_timesteps // args.total_evals if args.total_evals > 0 else 0
        save_freq = eval_freq  # Save at same frequency as evaluation

        # Create trainer with all parameters
        trainer = QTrainer(
            env=train_env,
            eval_env=eval_env,
            q_table=q_table,
            task_name=task_name,
            learning_rate=args.learning_rate,
            gamma=args.gamma,
            greedy_ratio=args.greedy_ratio,
            softmax_ratio=args.softmax_ratio,
            random_ratio=args.random_ratio,
            softmax_temperature=args.softmax_temperature,
            replay_buffer_size=args.buffer_size,
            update_frequency=args.update_frequency,
            update_times=args.update_times,
            eval_frequency=eval_freq,
            eval_episodes=args.eval_episodes,
            viz_episodes=args.viz_episodes,
            save_frequency=save_freq,
            log_dir=args.log_dir,
            viz_dir=args.viz_dir,
        )

        # Print configuration
        trainer.print_config()
        print("")

        # Train with integrated evaluation and visualization
        try:
            results = trainer.train_steps(
                total_timesteps=args.total_timesteps,
                max_steps_per_episode=args.max_steps
            )

            # Print evaluation history
            if trainer.evaluation_history:
                print(f"\nEvaluation History:")
                for result in trainer.evaluation_history:
                    step = result['step']
                    reward = result['eval_stats']['mean_reward']
                    success = result['eval_stats']['success_rate']
                    print(f"  Step {step:,}: Reward={reward:.2f}, Success={success:.1%}")

            return 0

        except KeyboardInterrupt:
            print("\nTraining interrupted!")
            return 1
        finally:
            train_env.close()
            eval_env.close()


    try:
        exit_code = main()
    except Exception as e:
        print(f"Training failed: {e}")
        import traceback

        traceback.print_exc()
        exit_code = 1

    print("Training script finished!")

# python ./precompute/q_table.py --map-file level1-lot.txt --total-timesteps 100000000 --q-default 0.01 --total-evals 200 --eval-episodes 25 --viz-episodes 1 --buffer-size 100000 --update-frequency 100000 --update-times 5 --softmax-temperature 1.0 --learning-rate 0.25 --gamma 0.99 --greedy-ratio 0.0 --softmax-ratio 0.8 --random-ratio 0.2 --load-existing
