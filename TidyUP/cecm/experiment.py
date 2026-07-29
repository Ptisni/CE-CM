import argparse
import json
import os
import random

from .environment import Environment as Env
from .metrics import compute_allocation_overlaps, compute_iou, get_preconditions_from_actions


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the experiment")
    parser.add_argument("--human_config", type=str, default="only_wash_dense.json", help="Name of the human config file")
    parser.add_argument("--n_problems", type=int, default=5, help="Number of problems to solve")
    parser.add_argument("--patience", type=int, default=8, help="Number of replans before giving up")
    parser.add_argument("--planner_path", type=str, default=None, help="Path to a POPF executable to use instead of the bundled planner")
    parser.add_argument("--samples", type=int, default=500, help="Number of samples for CECM")
    parser.add_argument("--debug", action="store_true", help="Print out detailed information about plans and simulations")
    parser.add_argument("--threshold", type=float, default=0.24, help="Threshold for CECM")
    parser.add_argument("--verbose", action="store_true", help="Verbosity of CECM")
    parser.add_argument("--parallel", action=argparse.BooleanOptionalAction, default=True, help="Parallelism of CECM")
    parser.add_argument("--replanning", action="store_true", help="Replanning after failure")
    parser.add_argument("--r_cecm", action="store_true", help="Trigger CECM for replanning")
    parser.add_argument("--save", action=argparse.BooleanOptionalAction, default=True, help="Save results")
    return parser


def main() -> None:
    args = build_parser().parse_args()

    if args.planner_path is not None:
        os.environ["POPF_PATH"] = args.planner_path

    cecm_config = {
        "samples": args.samples,
        "threshold": args.threshold,
        "verbose": args.verbose,
        "parallel": args.parallel,
    }

    n_problems = 0
    p = 0
    res_dict = {}
    disagreements = []
    replanning_patience = 3

    env = Env.from_config(args.human_config, cecm_config, verbose=False)
    ground_truth_capabilities = list(env.beliefs_2_vect(env.str_to_beliefs(env.human_actions)))
    cecm_beliefs = []
    pessimistic_beliefs = []
    overlaps = []
    ious = []
    res_dict["gt_capabilities"] = ground_truth_capabilities
    init_beliefs = env.robot.get_beliefs()
    cecm_beliefs.append(list(env.beliefs_2_vect(init_beliefs)))
    pessimistic_beliefs.append(env.beliefs_2_vect(env.pessimistic_beliefs))

    while n_problems < args.n_problems:
        env.sample_new_interaction()
        print("New interaction")
        print("Problem number: " + str(n_problems))
        print("Init beliefs:" + str(init_beliefs))

        human_plan, cecm_plan, optimistic_plan, pessimistic_plan = env.get_plans_from_agents()
        if (cecm_plan is None or human_plan is None) and p < args.patience:
            if args.debug:
                print("No plans found")
                print("Is human plan none? " + str(human_plan is None))
                print("Is CECM plan none? " + str(cecm_plan is None))
            if p < args.patience:
                p += 1
                continue
            raise SystemExit(f"No plans found after {p} attempts")

        overlap = compute_allocation_overlaps(human_plan, cecm_plan, optimistic_plan, pessimistic_plan)
        iou_cecm = compute_iou(human_plan, cecm_plan)
        iou_optimistic = compute_iou(human_plan, optimistic_plan)
        iou_pessimistic = compute_iou(human_plan, pessimistic_plan)
        print("IOU CECM: " + str(iou_cecm))
        print("IOU OPTIMISTIC: " + str(iou_optimistic))
        print("IOU PESSIMISTIC: " + str(iou_pessimistic))

        new_pessimistic_beliefs_vector = get_preconditions_from_actions(human_plan)
        print("Observed capabilities:")
        print(new_pessimistic_beliefs_vector)
        print("Overlap: " + str(overlap))
        overlaps.append(overlap)
        ious.append([iou_cecm, iou_optimistic, iou_pessimistic])
        state = env.simulation.get_state()

        n_replans = 0
        replan_trigger = 0

        if args.debug:
            print("Start state:")
            print(env.simulation.get_state_str())

        d = 0
        plan_length = len(human_plan)
        while len(human_plan) != 0 and len(cecm_plan) != 0:
            robot_action, _ = env.robot.get_action()
            human_action, _ = env.human.get_action()

            if args.debug:
                print("Actions:")
                print(robot_action, human_action)
            new_state, success = env.step(robot_action[1], human_action[1])

            if args.debug:
                print("Success, proposed actions match") if success else None
            replan_trigger += 1 if not success else 0

            if not success and args.replanning and n_replans < 10 and replan_trigger > replanning_patience:
                if args.debug:
                    print("Replanning from state")
                    print(env.simulation.get_state_str())
                if args.r_cecm:
                    human_plan, cecm_plan = env.replan_from_state_update_beliefs(new_state)
                else:
                    human_plan, cecm_plan = env.replan_from_state(new_state)
                if args.debug:
                    print("Init beliefs:" + str(init_beliefs))
                    print(cecm_plan)
                    print("\n \n \n \n")
                    print(human_plan)
                    print("\n \n")
                n_replans += 1
                replan_trigger = 0

            elif not success and n_replans >= 10:
                print("Goal not reached after 10 replans")
                n_problems += 1
                break

            if not success:
                d += 1

            if args.debug:
                print("State:")
                print(env.simulation.get_state_str())
            state = new_state

        print("Simulation ended") if args.debug else None

        print("Proportion of disagreements: " + str(d / plan_length))
        disagreements.append(d / plan_length)
        env.update_beliefs(env.trace)
        beliefs = env.robot.get_beliefs()
        print("New beliefs:" + str(beliefs))

        bel = [a | b for a, b in zip(env.beliefs_2_vect(env.pessimistic_beliefs), new_pessimistic_beliefs_vector)]
        print("New pessimistic beliefs:" + str(bel))
        env.pessimistic_beliefs = env.vect_2_beliefs(bel)
        cecm_beliefs.append(list(env.beliefs_2_vect(beliefs)))
        pessimistic_beliefs.append(bel)
        n_problems += 1

    env.editor.clean_up()

    print("Ground truth capabilities")
    print(ground_truth_capabilities)
    print("CECM beliefs")
    for b in cecm_beliefs:
        print(b)

    print("Pessimistic beliefs")
    for b in pessimistic_beliefs:
        print(b)

    print("Overlaps")
    for o in overlaps:
        print(o)

    print("Disagreements")
    for d in disagreements:
        print(d)

    print("IOUs")
    for i in ious:
        print(i)

    if args.save:
        res_dict["cecm_beliefs"] = cecm_beliefs
        res_dict["overlaps"] = overlaps
        res_dict["pessimistic_baseline"] = pessimistic_beliefs
        res_dict["disagreements"] = disagreements,
        res_dict["ious"] = ious
        res_dict["metadata"] = {
            "human_config": args.human_config,
            "n_problems": args.n_problems,
            "samples": args.samples,
            "threshold": args.threshold,
            "verbose": args.verbose,
            "parallel": args.parallel,
            "replanning": args.replanning,
        }

        if args.replanning:
            rep = "replanning"
        else:
            rep = "no_replanning"
        num = random.randint(10000000, 99999999)
        os.makedirs("results", exist_ok=True)
        results_filename = str(args.human_config) + "_" + str(args.samples) + "_" + rep + "_" + str(num) + ".json"
        results_path = os.path.join("results", results_filename)
        with open(results_path, "w") as f:
            json.dump(res_dict, f)

        print("Results saved!")


if __name__ == "__main__":
    main()
