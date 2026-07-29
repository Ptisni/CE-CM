import os
import subprocess
from .planning import POPFOutputParser
from .pddl_editor import get_all_possible_capabilities
from .paths import BUNDLED_PLANNER, PROJECT_ROOT
import random
from .learner import Learner, BernoulliLearner
from pddl.state import State

class Agent:
    def __init__(self, name: str, timeout=3, planner_path: str=None) -> None:
        self.name = name
        self.path = PROJECT_ROOT
        self.timeout = timeout
        planner_path = planner_path or os.environ.get("POPF_PATH")
        if planner_path is not None:
            self.command = "timeout " + str(self.timeout) + " " + planner_path + " -n DOMAIN PROBLEM"
        elif "data" in self.path:
            self.command = "timeout " + str(self.timeout) + " " + "/scratch/peter/popf -n DOMAIN PROBLEM"
        else:
            self.command = "timeout " + str(self.timeout) + " " + BUNDLED_PLANNER + " -n DOMAIN PROBLEM"

    def plan_from_state(self, domain_file: str, problem_file: str) -> list:
        # Runs the planner and returns the plan. For use without rosplan
        cmd = self.command.replace('DOMAIN', os.path.join(self.path, domain_file)).replace('PROBLEM', os.path.join(self.path, problem_file)) + ' | tee /tmp/grap_planner_output_norp.txt'
        #print(cmd)
        try:
            output = subprocess.check_output(cmd, shell=True, stderr=subprocess.STDOUT).decode('utf-8')  # also stderr=subprocess.DEVNULL

            plan_parser = POPFOutputParser(output)
            self.plan = plan_parser.plan
            return self.plan
            
        except subprocess.CalledProcessError as e:
            if e.returncode != 124:  # 124 is timeout's return code when killed successfully
                print("Agent Planner error:", e.returncode)
                output = e.output.decode('utf-8')
                print(output)

            else:
                print("Agent Planner timeout")
            
            return None
        
    def get_action(self) -> str:
        # Returns the next action in the plan along with the agent's name
        if self.plan is not None:
            action = self.plan.pop(0)
            return action, self.name

    def get_name(self) -> str:
        return self.name
    
class HumanAgent(Agent):
    def __init__(self, name: str, timeout=2, planner_path: str=None) -> None:
        super().__init__(name, timeout, planner_path)
    
class LearnerAgent(Agent):
    def __init__(self, name: str, sim_env: object, learner_config: dict, timeout=2, beliefs: dict=None, bernoulli: bool=False, planner_path: str=None) -> None:
        super().__init__(name, timeout, planner_path)

        possible_capabilities = get_all_possible_capabilities()
        self.beliefs_dim = len(possible_capabilities)
        if beliefs is not None:
            self.beliefs = beliefs
        else:
            self.beliefs = {capability: self._cf() for capability in possible_capabilities}

        self.sim_env = sim_env
        if bernoulli:
            self.learner = BernoulliLearner(sim_env, self.beliefs_dim, **learner_config)
        else:
            self.learner = Learner(sim_env, self.beliefs_dim)
    
    def update_beliefs(self, trace: list, cfg: dict) -> None:
        # Main learner loop to update robot beliefs over the predicates.
        self.learner.learn(cfg, trace)
        print(self.learner.best_params)
        if self.learner.best_params is not None:
            self.beliefs = {capability: p for capability, p in zip(self.beliefs.keys(), self.learner.best_params)}
        return self.beliefs
    
    def _cf(self) -> int:
        p = 0.8
        r = random.random()
        return 1 if r < p else 0
    
    def get_beliefs(self) -> dict:
        return self.beliefs
    
    def reset_beliefs(self) -> None:
        self.beliefs = {capability: self._cf() for capability in self.beliefs.keys()}

class OptimisticBaselineAgent(Agent):
    def __init__(self, name: str, timeout=2, planner_path: str=None) -> None:
        super().__init__(name, timeout, planner_path)

class PessimisticBaselineAgent(Agent):
    def __init__(self, name: str, timeout=2, planner_path: str=None) -> None:
        super().__init__(name, timeout, planner_path)
