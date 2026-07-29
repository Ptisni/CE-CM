from planners.game import ParameterizedJointActionGame as pjag
from planners.mcts_puct import MCTSAgent, MCTSAgentConfig
from planners.top_k_puct_mcts import mcts, extract_plans
from collections import defaultdict
import gc


class Simulation:
    """
    This is a class that wraps the game environment and provides a method to step through the game, returning a trajectory.
    """
    def __init__(self, env: object, capabilities: list):
        caps = defaultdict(lambda: 1)
        for idx, cap in enumerate(capabilities):
            if cap == 0:
                caps[idx] = 0
        self.game = pjag(env=env, capabilities=caps)
        puct_cfg = MCTSAgentConfig()
        self.puct_agent = MCTSAgent(puct_cfg, self.game)
    
    def simulate(self):
        """ Runs one simulation of the game and returns the trajectory if one is found.

        Returns:
            trajectory (list): A trajectory of states visited during the simulaiton, or None if no trajectory is found.
        """
        state = self.game.reset()
        done = False
        reward = 0
        trajectory = []
        to = 0
        while not done and to < 100:
            action, info = self.puct_agent.step(self.game, state, reward, done, output_debug_info=True)
            state, reward, done, info = self.game.step(action)
            trajectory.append(state)
            to += 1
        
        self.game.close()
        del self.puct_agent
        gc.collect()
        
        return trajectory if trajectory else None
        
class DiverseSimulation:
    """
    This is a class that wraps the game environment and provides a method to step through the game, returning a set of diverse trajectories. 
    The difference from the Simulation class is that it is open-loop planning, and the horizon is reduced/not fixed as it depends on the tree depth.
    """
    def __init__(self, env: object, capabilities: list):
        caps = defaultdict(lambda: 1)
        for idx, cap in enumerate(capabilities):
            if cap == 0:
                caps[idx] = 0
        self.game = pjag(env=env, capabilities=caps)
    
    def simulate(self, diversity: float):
        """ Runs multiple simulations of the game and returns a set of diverse trajectories.
        Returns:
            trajectories (list): A list of diverse trajectories.
        """
        trajectories = []
        root, depth, plan = mcts(self.game)
        plans = extract_plans(root, diversity=diversity, k=50, max_depth=depth)
        for plan in plans:
            trajectory = self.simulate_single_trajectory(plan)
            if trajectory:
                trajectories.append(trajectory)
        self.game.close()
        gc.collect()
        
        return trajectories
    
    def simulate_single_trajectory(self, plan):
        """ Runs one simulation of the game and returns a trajectory if one is found. """
        
        state = self.game.reset()
        trajectory = []
        
        for action in plan:
            state, _, _, _ = self.game.step(action)
            trajectory.append(state)
        
        return trajectory if trajectory else None