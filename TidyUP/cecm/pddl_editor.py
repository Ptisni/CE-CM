from pddl import parser
import os
import shutil
import random
from pddl.state import State
from pddl.problem import Problem
from copy import deepcopy

ACTIONS_TO_PREDICATES = {'global_move': [('can_move', ['person', 'kitchen']), ('can_move', ['person', 'living_room']), ('can_move', ['person', 'bedroom']), ('can_move', ['person', 'bathroom']), ('can_move', ['person', 'study'])],
                         'global_pick': [('can_pick', ['person', 'kitchen']), ('can_pick', ['person', 'living_room']), ('can_pick', ['person', 'bedroom']), ('can_pick', ['person', 'bathroom']), ('can_pick', ['person', 'study'])],
                         'global_place': [('can_place', ['person', 'kitchen']), ('can_place', ['person', 'living_room']), ('can_place', ['person', 'bedroom']), ('can_place', ['person', 'bathroom']), ('can_place', ['person', 'study'])],
                         'global_wash': [('can_wash', ['person', 'kitchen']), ('can_wash', ['person', 'living_room']), ('can_wash', ['person', 'bedroom']), ('can_wash', ['person', 'bathroom']), ('can_wash', ['person', 'study'])],
                         'place_living_room': [('can_place', ['person', 'living_room'])],
                         'place_kitchen': [('can_place', ['person', 'kitchen'])],
                         'place_bedroom': [('can_place', ['person', 'bedroom'])],
                         'place_bathroom': [('can_place', ['person', 'bathroom'])],
                         'place_study': [('can_place', ['person', 'study'])],
                         'pick_living_room': [('can_pick', ['person', 'living_room'])],
                         'pick_kitchen': [('can_pick', ['person', 'kitchen'])],
                         'pick_bedroom': [('can_pick', ['person', 'bedroom'])],
                         'pick_bathroom': [('can_pick', ['person', 'bathroom'])],
                         'pick_study': [('can_pick', ['person', 'study'])],
                         'move_living_room': [('can_move', ['person', 'living_room'])],
                         'move_kitchen': [('can_move', ['person', 'kitchen'])],
                         'move_bedroom': [('can_move', ['person', 'bedroom'])],
                         'move_bathroom': [('can_move', ['person', 'bathroom'])],
                         'move_study': [('can_move', ['person', 'study'])],
                         'wash_living_room': [('can_wash', ['person', 'living_room'])],
                         'wash_kitchen': [('can_wash', ['person', 'kitchen'])],
                         'wash_bedroom': [('can_wash', ['person', 'bedroom'])],
                         'wash_bathroom': [('can_wash', ['person', 'bathroom'])],
                         'wash_study': [('can_wash', ['person', 'study'])]   
                         }

AGENTS = ['person', 'robot']
OBJECTS = ['small_plate', 'bowl', 'duvet', 'toothbrush']
LOCATIONS = ['kitchen', 'living_room', 'bedroom', 'bathroom', 'study']

def get_all_possible_capabilities() -> list:
    """
    Get all possible predicates from the domain file.
    """
    actions = list(ACTIONS_TO_PREDICATES.keys())
    #remove globals
    actions = [action for action in actions if 'global' not in action]

    return actions

class Editor:
    def __init__(self, verbose: bool=False) -> None:
        self.path = '/tmp/domains/'
        if not os.path.exists(self.path):
            os.mkdir(self.path)
            print('Directory created') if verbose else None
        else:
            print('Directory already exists') if verbose else None

    def get_random_actions(self) -> list:
        """
        Get a random list of actions that the human can't perform.
        :returns (list): A list of random subset of capabilities out of the set of all capabilities.
        """
        actions = list(ACTIONS_TO_PREDICATES.keys())
        #remove globals
        actions = [action for action in actions if 'global' not in action]
        random.shuffle(actions)
        return actions[:random.randint(1, 5)]

    def get_all_problem_actions(self, domain_file: str, problem_file: str) -> list:
        """
        Get all actions that are in the problem file as strings.
        :args domain_file (str): The path to the domain file.
        :args problem_file (str): The path to the problem file.
        :returns (list): A list of strings representing the capabilities in the problem file, for both the robot and the human.
        """
        p = parser.Parser()
        domain = p.parse_domain_file(domain_file)
        problem = p.parse_problem_file(problem_file)
    
        preds = []

        for p in problem.propositions:
            # filter out the propositions that are not actions
            if p.name == 'can_pick' or p.name == 'can_move' or p.name == 'can_place' or p.name == 'can_wash':
                    preds.append(p)

        return preds
    
    def get_human_actions(self, domain_file: str, problem_file: str) -> list:
        """
        Get all actions that the human can perform in the current problem file.
        :args domain_file (str): The path to the domain file.
        :args problem_file (str): The path to the problem file.
        :returns (list): A list of strings representing the capabilities in the problem file, for the human.
        """
        p = parser.Parser()
        domain = p.parse_domain_file(domain_file)
        problem = p.parse_problem_file(problem_file)
        preds = []

        for p in problem.propositions:
            # filter out the propositions that are not actions
            if p.name == 'can_pick' or p.name == 'can_move' or p.name == 'can_place' or p.name == 'can_wash':
                    if p.typed_parameters[0].value == 'person':
                        preds.append(p)
        
        return preds
    
    def edit_problem_actions(self, domain_file: str, problem_file: str, available_actions: list) -> str:
        """
        Edit the domain file to remove the actions that the human can't perform.
        :args domain_file (str): The path to the domain file to edit.
        :args problem_file (str): The list of actions that the human can't perform.
        :args available_actions (list): The list of human capabilities.
        :returns (str): The path to the new problem file.

        """
        predicates = []
        for action in available_actions:
                predicates.extend(ACTIONS_TO_PREDICATES[action]) if action not in predicates else None
        
        p = parser.Parser()
        domain = p.parse_domain_file(domain_file)
        problem = p.parse_problem_file(problem_file)
        problem.ground()

        for pred in predicates:
                problem.add_proposition_from_str(pred[0], pred[1])
                #problem.add_proposition_from_str(STR, PARAMS)
                #problem.add_proposition_from_str('can_pick', ['robot1', 'kitchen']) -> (can_pick robot1 kitchen)
                
        problem_name = str(random.randint(0, 1000000))
        new_path = self.write_problem(problem_name, problem)
        return new_path
    
    def edit_problem_state(self, domain_file: str, problem_file: str, state: State) -> str:
        """
        Edit the problem file to change the initial state.
        :args domain_file (str): The domain file.
        :args problem_file (str): The problem file.
        :args state (State): The state that represents the new initial state.
        :returns (str): The path to the new problem file.
        """
        p = parser.Parser()
        domain = p.parse_domain_file(domain_file)
        problem = p.parse_problem_file(problem_file)
        problem.ground()

        if state == problem.get_initial_state():
            print("The state is the same as the initial state")
        else:
            # change the initial state of the problem to the current state
            new_problem = problem.copy_with_state(state)

        problem_name = str(random.randint(0, 1000000))
        new_path = self.write_problem(problem_name, new_problem)
        del problem
        del p
        return new_path
    
    def edit_problem_goal(self, domain_file: str, problem_file: str, goal: State) -> str:
        """
        Edit the problem file to change the goal state.
        :args domain_file (str): The domain file.
        :args problem_file (str): The problem file.
        :args goal (State): The state that represents the new goal state.
        :returns (str): The path to the new problem file.
        """
        p = parser.Parser()
        domain = p.parse_domain_file(domain_file)
        problem = p.parse_problem_file(problem_file)
        problem.ground()

        # get a list of str preds from the goal state
        pos_props = []
        for i in range(len(goal.logical)):
            prop = problem.grounding.get_proposition_from_id(i)
            if problem.grounding.statics[prop.name]:
                continue
            if goal.logical[i]:
                pos_props.append(prop)

        if goal == problem.goal:
            print("The goal is the same as the initial goal")
        else:
            problem.goal = None
            for prop in pos_props:
                problem.add_simple_goal(prop)

        problem_name = str(random.randint(0, 1000000))
        new_path = self.write_problem(problem_name, problem)
        del problem
        del p
        return new_path
    
    def get_random_start_state(self, domain_file: str, problem_file: str) -> str:
        """
        Get a random state from the problem file.
        :args domain_file (str): The path to the domain file.
        :args problem_file (str): The path to the problem file.
        :returns (str): The path to the new problem file with a random initial state.
        """
        p = parser.Parser()
        domain = p.parse_domain_file(domain_file)
        problem = p.parse_problem_file(problem_file)

        # first resolve agent locations:
        for agent in AGENTS:
            problem.add_proposition_from_str('agent_at', [random.choice(LOCATIONS), agent])

        # then resolve object locations:
        for obj in OBJECTS:
            problem.add_proposition_from_str('in_room', [obj, random.choice(LOCATIONS)])
        
        # then resolve object states:
        for obj in OBJECTS:
            problem.add_proposition_from_str(random.choice(['clean', 'dirty']), [obj])

        new_problem = deepcopy(problem)

        problem_name = str(random.randint(0, 1000000))
        new_path = self.write_problem(problem_name, new_problem)
        del problem
        del p
        return new_path
    
    def get_random_goal_state(self, domain_file: str, problem_file: str) -> str:
        """
        Get a random goal from the problem file.
        :args domain_file (str): The path to the domain file.
        :args problem_file (str): The path to the problem file.
        :returns (str): The path to the new problem file with a random goal state.
        """
        p = parser.Parser()
        domain = p.parse_domain_file(domain_file)
        problem = p.parse_problem_file(problem_file)

        problem.goal = None

        # resolve object locations first:
        for obj in OBJECTS:
            problem.add_simple_goal_from_str('in_room', [obj, random.choice(LOCATIONS)])
        
        # all objects have to be clean
        for obj in OBJECTS:
            problem.add_simple_goal_from_str('clean', [obj])

        problem_name = str(random.randint(0, 1000000))
        new_path = self.write_problem(problem_name, problem)
        del problem
        del p
        return new_path

    def write_problem(self, name: str, problem: Problem) -> str:
        """
        Write a problem to a file.
        :args name (str): The name of the file.
        :args problem (Problem): The problem to write.
        :returns (str): The path to the new problem file.
        """
        
        with open(self.path+name+'.pddl', 'w') as f:
            f.write(str(problem))

        return self.path+name+'.pddl'

    def clean_up(self):
        shutil.rmtree(self.path)