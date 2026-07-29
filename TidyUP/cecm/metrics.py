from .pddl_editor import get_all_possible_capabilities

def compute_allocation_overlaps(human_plan:list, cecm_plan: list, optimistic_plan: list, pessimistic_plan: list):
    human_actions = [action[1] for action in human_plan]
    cecm_actions = [action[1] for action in cecm_plan]
    optimistic_actions = [action[1] for action in optimistic_plan]
    pessimistic_actions = [action[1] for action in pessimistic_plan] if pessimistic_plan is not None else None

    overlaps = []

    for p in [cecm_actions, optimistic_actions, pessimistic_actions]:
        if p is None:
            overlaps.append(0)
            continue
        ALLOCATIONS = {"duvet": None,
                "small_plate": None,
                "bowl": None,
                "toothbrush": None}
        
        overlap = 0
        
        for action in p:
            split = action.strip("(").strip(")").split(" ")

            if "pick_pick" in action:
                ent_1 = split[1]
                obj_1 = split[2]
                ALLOCATIONS[obj_1] = ent_1

                ent_2 = split[-3]
                obj_2 = split[-2]
                ALLOCATIONS[obj_2] = ent_2

            elif "_pick" in action:
                ent_2 = split[-3]
                obj_2 = split[-2]
                ALLOCATIONS[obj_2] = ent_2

            elif "pick_" in action:
                ent_1 = split[1]
                obj = split[2]
                ALLOCATIONS[obj] = ent_1

        for action in human_actions:
            split = action.strip("(").strip(")").split(" ")
            if "pick_pick" in action:
                ent_1 = split[1]
                obj_1 = split[2]
                
                if ALLOCATIONS[obj_1] == ent_1:
                    overlap += 1
                ent_2 = split[-3]
                obj_2 = split[-2]
               
                if ALLOCATIONS[obj_2] == ent_2:
                    overlap += 1

            elif "_pick" in action:
                ent_2 = split[-3]
                obj_2 = split[-2]
                
                if ALLOCATIONS[obj_2] == ent_2:
                    overlap += 1

            elif "pick_" in action:
                ent_1 = split[1]
                obj = split[2]
                
                if ALLOCATIONS[obj] == ent_1:
                    overlap += 1
        # all allocations that aren't None
        overlap = min(overlap, 4)
        overlap_norm = overlap/len([val for val in ALLOCATIONS.values() if val is not None])
        overlaps.append(overlap_norm)

    return overlaps

def get_preconditions_from_actions(human_plan: list):
    caps = get_all_possible_capabilities()
    preconds = []

    human_actions = [action[1] for action in human_plan]
    for action in human_actions:
        split = action.strip("(").strip(")").split(" ")
        # find the person's action
        action_name = split[0]
        # find what position the person is in the split
        person_position = split.index('person') if 'person' in split else None
        

        if action_name == "move_to_move_to":
            preconds.append("move_"+split[3] if person_position == 1 else "move_"+split[-1])

        elif action_name == "pick_pick":
            preconds.append("pick_"+split[3] if person_position == 1 else "pick_"+split[-1])

        elif action_name == "place_place":
            preconds.append("place_"+split[3] if person_position == 1 else "place_"+split[-1])

        elif action_name == "wash_wash":
            preconds.append("wash_"+split[3] if person_position == 1 else "wash_"+split[-1])

        elif "_pick" in action_name and person_position != 1:
            preconds.append("pick_"+split[-1])

        elif "pick_" in action_name and person_position == 1:
            preconds.append("pick_"+split[3])

        elif "_place" in action_name and person_position != 1:
            preconds.append("place_"+split[-1])
        
        elif "place_" in action_name and person_position == 1:
            preconds.append("place_"+split[3])

        elif "_wash" in action_name and person_position != 1:
            preconds.append("wash_"+split[-1])

        elif "wash_" in action_name and person_position == 1:
            preconds.append("wash_"+split[3])

    vector = [1 if cap in preconds else 0 for cap in caps]
    return vector


def compute_iou(plan_1: list, plan_2: list):
    if plan_1:
        plan_1_actions = [action[1] for action in plan_1]
    else:
        return 0
    if plan_2:
        plan_2_actions = [action[1] for action in plan_2]
    else:
        return 0

    intersection = len(set(plan_1_actions).intersection(set(plan_2_actions)))
    union = len(set(plan_1_actions).union(set(plan_2_actions)))

    return intersection/union
