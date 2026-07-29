from pddl.parser import Parser
from pddl.state import State
from pddl.time_spec import TimeSpec
from pddl.atomic_formula import AtomicFormula
from copy import deepcopy

class Simulation:
    """
    Class that carries the trace-based simulation. It stores the current state, the goal, and configuration (which robot can do what).
    The simulation is executed for 1 step by calling the step() method, which applies the provided actions and updates the state.
    """
    def __init__(self, domain_file: str, problem_file: str) -> None:
        self.domain_file = domain_file
        self.problem_file = problem_file
        self.reset()

    def reset(self) -> None:
        self.parser = Parser()
        self.domain = self.parser.parse_domain_file(self.domain_file)
        self.problem = self.parser.parse_problem_file(self.problem_file)
        self.state = self.problem.get_initial_state()
    
    def _convert_action(self, action: str) -> int:
        """
        Convert the action string to an action ID as encoded by the grounding of the problem.
        param action: The action string to convert.
        """
        # convert the action to a dictionary
        action = action[1:-1].split(" ")
        ug_action = self.domain.operators[action[0]]
        af = AtomicFormula.from_string(action[0],
                                        {x.label: x.type for x in ug_action.formula.typed_parameters},
                                        {ug_action.formula.typed_parameters[i].label: action[i+1] for i in range(len(ug_action.formula.typed_parameters))})
        action_id = self.problem.grounding.get_id_from_action_formula(af)
        return action_id

    def step(self, action: str) -> State:
        """
        Apply the given action to the current state and return the new state.
        param action: The action to apply. Must be a string in the form of a PDDL action.
        """
        action_id = self._convert_action(action)

        assert self.problem.grounding.grounded, "The problem must be grounded before simulation can start."

        # apply the action to the state using the grounding, making sure to apply the effects at the start and end of the action.
        self.problem.grounding.apply_simple_action_effects(action_id, self.state, time_spec=TimeSpec.AT_START)
        self.problem.grounding.apply_simple_action_effects(action_id, self.state, time_spec=TimeSpec.AT_END)

        self.state = deepcopy(self.state)

        return self.get_state()
    
    def get_state_str(self):
        """
        Function to take the current state and print it into a string-like form of predicates that are currently true.
        """
        pos_props = []
        for i in range(len(self.state.logical)):
            prop = self.problem.grounding.get_proposition_from_id(i)
            if self.problem.grounding.statics[prop.name]:
                continue
            if self.state.logical[i]:
                pos_props.append(prop)
        return pos_props
    
    def get_state(self) -> State:
        return self.state
    
    def get_str_from_state(self, state: State):
        """
        Function to take the current state and print it into a string-like form of predicates that are currently true.
        """
        pos_props = []
        for i in range(len(state.logical)):
            prop = self.problem.grounding.get_proposition_from_id(i)
            if self.problem.grounding.statics[prop.name]:
                continue
            if state.logical[i]:
                pos_props.append(prop)
        return pos_props