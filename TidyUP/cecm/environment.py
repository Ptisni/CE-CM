from .simulation import Simulation
from .agents import Agent, HumanAgent, LearnerAgent, OptimisticBaselineAgent, PessimisticBaselineAgent
from .pddl_editor import Editor
from .pddl_editor import get_all_possible_capabilities
from .paths import CONFIG_DIR, DOMAIN_DIR
import os
import json
from pddl.state import State
from typing_extensions import Self


''' This is the main "ground truth" environment script which takes in actions from both agents and updates the state of the environment.
Each agent also runs its own internal simulation which they use to plan.'''


class Environment:
    """
    Base class for the Environment. Contains all ubiqutous simulation functions and general setup. 
    However, this environment does not allow parameterisation of the robot's beliefs and starting state.
    """

    @classmethod
    def from_config(cls, config: str, cecm_config, verbose: bool=False) -> Self:
        cfg = cls._read_config(config)
        domain_path = os.path.join(DOMAIN_DIR, cfg['domain_file'])
        problem_path = os.path.join(DOMAIN_DIR, cfg['problem_file'])
        human_actions = cfg['human_actions']
        return cls(domain_path, problem_path, human_actions, cecm_config, None, verbose)


    def __init__(self, domain: str, problem: str, human_actions: list, cecm_config: dict, robot_beliefs: dict=None, verbose: bool=False) -> None:
        '''Initializes the environment from a config file. 
        The config file should contain the domain and problem files for the simulation, as well as human's available actions.
        This initialises an environment with random beliefs, and the start and goal state as given in the problem file.
        '''
        self.verbose = verbose
        self.robot = LearnerAgent("cecm-robot", ParameterisedEnvironment, learner_config=cecm_config, beliefs=robot_beliefs, bernoulli=True)
        self.human = HumanAgent("human")
        self.pessimistic_beliefs = {capability: 0 for capability in get_all_possible_capabilities()}
        self.optimistic_baseline = OptimisticBaselineAgent("optimistic_baseline")
        self.pessimistic_baseline = PessimisticBaselineAgent("pessimistic_baseline")
        self.domain_path = domain
        self.problem_path = problem # current problem file for ground truth
        self.problem_no_actions = problem # this problem file goes to CECM so it can edit its own actions on top
        self.human_actions = human_actions
        self.empty_problem = self.problem_path # this problem file should be used when generating new start and goal states

        self.setup_problem()

        # Set up the belief map used by CECM. It starts as all zeros and is then filled out with the robot's current beliefs.
        self.beliefs_map = {capability: 0 for capability in get_all_possible_capabilities()}
        self.beliefs_map.update(self.str_to_beliefs(self.robot_model_actions))

        start_state = self.simulation.get_state()

        self.trace = [start_state] # list of states visited in simulation, to be passed to CECM for learning capabilities
        
        if self.verbose:
            print("Environment initialized")
            print("Human ground truth capabilities: ", human_actions)
            print("Robot model of human capabilities: ", self.robot_model_actions)
            print("-------------------DEBUG-------------------")
            print("Human PDDL actions:")
            print(self.editor.get_human_actions(self.domain_path, self.human_problem_path))
            print("Robot PDDL actions:")
            print(self.editor.get_human_actions(self.domain_path, self.robot_problem_path))
            print("Path to human problem:")
            print(self.human_problem_path)
            print("Path to robot problem:")
            print(self.robot_problem_path)
            print("-------------------------------------------")

    def setup_problem(self) -> None:
        self.editor = Editor()
        self.human_problem_path = self.editor.edit_problem_actions(self.domain_path, self.problem_path, self.human_actions)
        self.robot_model_actions = self.beliefs_2_str(self.robot.get_beliefs())
        print("Robot model actions: ", self.robot_model_actions)
        self.robot_problem_path = self.editor.edit_problem_actions(self.domain_path, self.problem_path, self.robot_model_actions)
        print("Robot PDDL File after setup and action editing: ", self.robot_problem_path)
        self.optimistic_problem_path = self.editor.edit_problem_actions(self.domain_path, self.problem_path, get_all_possible_capabilities()) # add all possible actions
        self.pessimistic_problem_path = self.editor.edit_problem_actions(self.domain_path, self.problem_path, self.beliefs_2_str(self.pessimistic_beliefs)) if sum(self.beliefs_2_vect(self.pessimistic_beliefs)) > 0 else self.problem_no_actions
        self.simulation = Simulation(self.domain_path, self.human_problem_path)

    def get_plans_from_agents(self) -> list:
        '''Get the plans from both agents.'''
        robot_plan = self.robot.plan_from_state(self.domain_path, self.robot_problem_path)
        
        human_plan = self.human.plan_from_state(self.domain_path, self.human_problem_path)

        ob_plan = self.optimistic_baseline.plan_from_state(self.domain_path, self.optimistic_problem_path)

        pb_plan = self.pessimistic_baseline.plan_from_state(self.domain_path, self.pessimistic_problem_path) if sum(list(self.pessimistic_beliefs.values())) > 0 else None

        return human_plan, robot_plan, ob_plan, pb_plan
    
    def replan_from_state(self, state: State) -> list:
        '''Replan from a given state. This is used when the agents don't agree on the plan.'''
        
        new_robot_problem_path = self.editor.edit_problem_state(self.domain_path, self.robot_problem_path, state)
        new_human_problem_path = self.editor.edit_problem_state(self.domain_path, self.human_problem_path, state)

        if self.verbose:
            print("-------------------DEBUG-------------------")
            print("After editing problem state")
            print("Human PDDL actions:")
            print(self.editor.get_human_actions(self.domain_path, new_human_problem_path))
            print("Robot PDDL actions:")
            print(self.editor.get_human_actions(self.domain_path, new_robot_problem_path))
            print("Path to human problem:")
            print(new_human_problem_path)
            print("Path to robot problem:")
            print(new_robot_problem_path)
            print("-------------------------------------------")

        self.robot_problem_path = new_robot_problem_path
        self.human_problem_path = new_human_problem_path

        robot_plan = self.robot.plan_from_state(self.domain_path, self.robot_problem_path)
        human_plan = self.human.plan_from_state(self.domain_path, self.human_problem_path)

        # reset the trace
        self.trace = [state]

        return human_plan, robot_plan
    
    def step(self, robot_action: str, human_action: str) -> State:
        '''Apply the actions from both agents to the simulation and return the new state.'''
        if robot_action == human_action:
            print("Both agents agreed on the plan") if self.verbose else None
            new_state = self.simulation.step(human_action)
            self.trace.append(new_state)
            return new_state, True
        
        else:
            print("The agents did not agree on the plan") if self.verbose else None
            new_state = self.simulation.step(human_action)
            self.trace.append(new_state)
            return new_state, False
        
    @staticmethod
    def _read_config(config: str) -> dict:
        file = os.path.join(CONFIG_DIR, config)
        with open(file, 'r') as f:
            try:
                cfg = json.load(f)
                return cfg
            except:
                print("Error reading config file")
                print("Please make sure the config file is a valid JSON file and the path below is correct: ")
                print(file)
                return None    
        
    def reset(self) ->None:
        self.simulation.reset()
        self.trace = [self.simulation.get_state()]

    def beliefs_2_vect(self, beliefs: dict) -> list:
        # Returns the robot's beliefs over all predicate dimensions as a binary vector
        return list(beliefs.values())
    
    def str_to_beliefs(self, beliefs: list) -> dict:
        # Returns a dictionary of all the predicates and their values
        caps = get_all_possible_capabilities()
        # handle global capabilities
        if 'global_move' in beliefs:
            [beliefs.append(c) for c in caps if 'move' in c]
            beliefs.remove('global_move')
        if 'global_pick' in beliefs:
            [beliefs.append(c) for c in caps if 'pick' in c]
            beliefs.remove('global_pick')
        if 'global_place' in beliefs:
            [beliefs.append(c) for c in caps if 'place' in c]
            beliefs.remove('global_place')
        if 'global_wash' in beliefs:
            [beliefs.append(c) for c in caps if 'wash' in c]
            beliefs.remove('global_wash')

        return {capability: 1 if capability in beliefs else 0 for capability in caps}
    
    def beliefs_2_str(self, beliefs: dict) -> list:
        # Returns a list of capabilities that the robot currently believes are present
        return [capability for capability, belief in beliefs.items() if belief == 1]
    
    def vect_2_beliefs(self, beliefs_vect: list) -> dict:
        # Returns a dictionary of all the predicates and their values
        caps = get_all_possible_capabilities()
        return {capability: 1 if belief == 1 else 0 for capability, belief in zip(caps, beliefs_vect)}
    
    def sample_new_interaction(self) -> None:
        '''Sample a new start and goal state for the simulation.'''
        self.reset()
        editor = Editor()
        # sample new start and goal states 
        new_problem_path = editor.get_random_start_state(self.domain_path, self.empty_problem)
        self.problem_path = editor.get_random_goal_state(self.domain_path, new_problem_path)
        self.problem_no_actions = self.problem_path
        self.setup_problem()

    def update_beliefs(self, trace: list):
        '''Update the robot's beliefs using the trace of states visited in the simulation.'''
        cfg = {'domain': self.domain_path, 'problem': self.problem_no_actions}
        new_beliefs = self.robot.update_beliefs(trace, cfg)
        self.beliefs_map.update(new_beliefs)

    def replan_from_state_update_beliefs(self, state: State) -> list:
        
        new_robot_problem_path = self.editor.edit_problem_state(self.domain_path, self.robot_problem_path, state)
        new_human_problem_path = self.editor.edit_problem_state(self.domain_path, self.human_problem_path, state)

        cfg = {'domain': self.domain_path, 'problem': new_robot_problem_path}

        new_beliefs = self.robot.update_beliefs(self.trace, cfg)
        self.beliefs_map.update(new_beliefs)
        self.robot_problem_path = self.editor.edit_problem_actions(self.domain_path, new_robot_problem_path, self.beliefs_map)
        self.human_problem_path = new_human_problem_path

        robot_plan = self.robot.plan_from_state(self.domain_path, self.robot_problem_path)
        human_plan = self.human.plan_from_state(self.domain_path, self.human_problem_path)

        # reset the trace
        self.trace = [state]

        return human_plan, robot_plan

class ParameterisedEnvironment():
    
    def __init__(self, domain:str, problem: str, robot_beliefs: list, start_state: State, goal_state: State, change_goal: bool=False) -> None:
       
        '''Initializes the environment from a config file. 
        The config file should contain the domain and problem files for the simulation, as well as human's available actions.
        This initialises an environment with random beliefs, and the start and goal state as given in the problem file.
        '''
        self.agent = Agent("imaginary_agent")
        self.domain_path = domain
        self.problem_path = problem
        self.human_actions = self.vect_2_str_beliefs(robot_beliefs)

        self.editor = Editor()
        self.robot_problem_path = self.editor.edit_problem_state(self.domain_path, self.problem_path, start_state)
        self.robot_problem_path = self.editor.edit_problem_actions(self.domain_path, self.problem_path, self.human_actions)
        if change_goal:
            self.robot_problem_path = self.editor.edit_problem_goal(self.domain_path, self.robot_problem_path, goal_state)

        self.simulation = Simulation(self.domain_path, self.robot_problem_path)

        start_state = self.simulation.get_state()

        self.trace = [start_state] # list of states visited in simulation, to be passed to CECM for learning capabilities
        
    @classmethod
    def from_params(cls, domain: str, problem: str, robot_beliefs: list, start_state: State, goal_state: State=None, change_goal: bool=False) -> Self:
        return cls(domain, problem, robot_beliefs, start_state, goal_state, change_goal)
    
    def simulate(self) -> list:
        """
        Simulates the environment and returns the trace of states visited until the agents disagree or the goal is reached
        """
        self.robot_plan = self.get_plan()

        if self.robot_plan is None:
            return None
        
        while len(self.robot_plan) != 0:
            action, _ = self.agent.get_action()
            new_state = self.simulation.step(action[1])
            self.trace.append(new_state)

        return self.trace
    
    def get_plan(self) -> list:
        robot_plan = self.agent.plan_from_state(self.domain_path, self.robot_problem_path)
        return robot_plan
    
    def vect_2_str_beliefs(self, beliefs_vect) -> list[str]:
        # Returns a list of capabilities that the robot currently believes are present
        caps = get_all_possible_capabilities()
        return [capability for capability, belief in zip(caps, beliefs_vect) if belief == 1]
    
