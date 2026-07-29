import os
import sys
import inspect
import random

currentdir = os.path.dirname(os.path.abspath(inspect.getfile(inspect.currentframe())))
parentdir = os.path.dirname(currentdir)
sys.path.insert(0, parentdir) 

from cecm.pddl_editor import Editor, State

def test_change_initial_state():

    editor = Editor()
    domain_path = "tests/test_domain.pddl"
    problem_path = "tests/test_problem.pddl"
    state = State()
    new_problem_path = editor.edit_problem_state(domain_path, problem_path, state)
    # compare the contents of the two files and they have to be different

    with open(problem_path, 'r') as f:
        original = f.read()
    with open(new_problem_path, 'r') as f:
        new = f.read()
    print("Original file:")
    print(original)
    print("File with changed initial state:")
    print(new)
    assert original != new


def test_change_problem_actions():

    editor = Editor()
    domain_path = "tests/test_domain.pddl"
    problem_path = "tests/test_problem_empty.pddl"
    random_actions = editor.get_random_actions()
    print(random_actions)
    new_problem_path = editor.edit_problem_actions(domain_path, problem_path, random_actions)
    # compare the contents of the two files and they have to be different

    with open(problem_path, 'r') as f:
        original = f.read()
    with open(new_problem_path, 'r') as f:
        new = f.read()
    print("Original file:")
    print(original)
    print("File with changed actions:")
    print(new)
    assert original != new


def test_change_problem_goal():
    editor = Editor()
    domain_path = "tests/test_domain.pddl"
    problem_path = "tests/test_problem.pddl"
    new_problem_path = editor.edit_problem_goal(domain_path, problem_path, State())
    # compare the contents of the two files and they have to be different

    with open(problem_path, 'r') as f:
        original = f.read()
    with open(new_problem_path, 'r') as f:
        new = f.read()
    print("Original file:")
    print(original)
    print("File with changed goal:")
    print(new)
    assert original != new

def test_random_init_state():
    editor = Editor()
    domain_path = "tests/test_domain.pddl"
    problem_path = "tests/test_problem_empty.pddl"
    new_problem_path = editor.get_random_start_state(domain_path, problem_path)

    with open(problem_path, 'r') as f:
        original = f.read()
    with open(new_problem_path, 'r') as f:
        new = f.read()
    print("Original file:")
    print(original)
    print("File with changed initial state:")
    print(new)
    assert original != new

def test_random_goal_state():
    editor = Editor()
    domain_path = "tests/test_domain.pddl"
    problem_path = "tests/test_problem_empty.pddl"
    new_problem_path = editor.get_random_goal_state(domain_path, problem_path)

    with open(problem_path, 'r') as f:
        original = f.read()
    with open(new_problem_path, 'r') as f:
        new = f.read()
    print("Original file:")
    print(original)
    print("File with changed goal state:")
    print(new)
    assert original != new

def test_get_actions():
    editor = Editor()
    actions = editor.get_all_problem_actions("tests/test_domain.pddl", "tests/test_problem.pddl")
    print(actions)
    assert len(actions) > 0
