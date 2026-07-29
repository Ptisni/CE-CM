from precompute.q_table import QTable
import numpy as np

PRECOMPUTE_PATH = "precompute/exp_policies/"
class BaselineAgent:
    def __init__(self, game):
        self.game = game
        self.q_table = QTable.load_from_file(PRECOMPUTE_PATH + f"{game.name}.npy",)

    def step(self, state):
        # Implement a fixed policy for the baseline agent
        action = self.precomputed_policy(state)
        return action

    def precomputed_policy(self, state):
        # Define a simple fixed policy
        q_dict = self.q_table[state]
        # softmax the weights
        legal_actions = self.game.legal_actions()
        filtered_logits = [q_dict[a] for a in legal_actions]
        filtered_logits = np.array(filtered_logits, dtype=float)
        # scale by temperature
        scaled_logits = filtered_logits / (0.1 + 1e-8)
        weights = np.exp(scaled_logits - np.max(scaled_logits))   # for numerical stability
        weights /= weights.sum()   # normalize to sum to 1

        # get max weight action
        max_weight_action = np.argmax(weights)
        # map back to the action space of the game
        action = legal_actions[max_weight_action]
        
        return action
    
    def get_action_probability(self, state, action):
        # Get the probability of taking the action in the current state
        q_dict = self.q_table[state]
        legal_actions = self.game.legal_actions()
        filtered_logits = [q_dict[a] for a in legal_actions]
        filtered_logits = np.array(filtered_logits, dtype=float)
        # scale by temperature
        scaled_logits = filtered_logits / (0.1 + 1e-8)
        weights = np.exp(scaled_logits - np.max(scaled_logits))
        weights /= weights.sum()   # normalize to sum to 1
        idx = legal_actions.index(action)
        if idx == -1:
            raise ValueError(f"Action {action} not found in legal actions: {legal_actions}")
        prob = weights[idx]
        return prob  # Return the probability of the action in the current state