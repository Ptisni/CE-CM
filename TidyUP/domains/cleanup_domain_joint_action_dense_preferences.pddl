(define (domain cleanup)

(:requirements :strips :disjunctive-preconditions :typing :fluents)

(:types
    room
    item
    agent
)

(:functions
    ; cost assigner function based on what agent handles what object
    (agent_cost ?p - agent ?a - item)
    ; the cost of the plan
    (plan_cost)
)

(:predicates



    ; item ?it is in room ?room
    (in_room ?it - item ?room - room)

    ; item ?it is clean
    (clean ?it - item)

    ; item ?it is dirty
    (dirty ?it - item)

    ; agent ?p is holding item ?it
    (holding ?it - item ?p - agent)

    ; agent is not carrying something
    (empty_hand ?p - agent)

    ; agent ?p is in room ?loc
    (agent_at ?room - room ?p - agent)

    ; rooms ?r1 and ?r2 are connected
    (connected ?r1 - room ?r2 - room)

    ; room ?room has a sink where dirty objects can be washed
    (has_sink ?room - room)

    ; agents ?p1 and ?p2 are different. Prevents the same agent executing both actions
    (different ?p1 - agent ?p2 - agent)

    ; items ?it1 and ?it2 are different. Prevents the same object being manipulated by both agents
    (different_item ?it1 - item ?it2 - item)
    
    ; agent ?p can move to room ?room
    (can_move ?p - agent ?room - room)

    ; agent ?p can pick in room ?room
    (can_pick ?p - agent ?room - room)

    ; agent ?p can place in room ?room
    (can_place ?p - agent ?room - room)

    ; agent ?p can wash in room ?room
    (can_wash ?p - agent ?room - room)

)

(:action move_to_move_to
    :parameters (?a1 - agent ?f1 - room ?t1 - room ?a2 - agent ?f2 - room ?t2 - room)
    :precondition
        (and
            (agent_at ?f1 ?a1)
            (connected ?f1 ?t1)
            (agent_at ?f2 ?a2)
            (connected ?f2 ?t2)
            (different ?a1 ?a2)
            (can_move ?a1 ?t1)
            (can_move ?a2 ?t2)
            )
    :effect 
        (and 
            (agent_at ?t1 ?a1)
            (not (agent_at ?f1 ?a1))
            (agent_at ?t2 ?a2)
            (not (agent_at ?f2 ?a2))
            (increase (plan_cost) 1)
            )
)

(:action move_to_pick
    :parameters (?a1 - agent ?f1 - room ?t1 - room ?a2 - agent ?it2 - item ?r2 - room)
    :precondition 
        (and
            (agent_at ?f1 ?a1)
            (connected ?f1 ?t1)
            (in_room ?it2 ?r2)
            (agent_at ?r2 ?a2)
            (different ?a1 ?a2)
            (can_move ?a1 ?t1)
            (can_pick ?a2 ?r2)
            (empty_hand ?a2)
            )
    :effect
        (and
            (agent_at ?t1 ?a1)
            (not (agent_at ?f1 ?a1))
            (holding ?it2 ?a2) 
            (not (in_room ?it2 ?r2))
            (not (empty_hand ?a2))
            (increase (plan_cost) (agent_cost ?a2 ?it2))
            )
)

(:action move_to_place
    :parameters (?a1 - agent ?f1 - room ?t1 - room ?a2 - agent ?it2 - item ?r2 - room)
    :precondition
        (and
            (agent_at ?f1 ?a1)
            (connected ?f1 ?t1)
            (holding ?it2 ?a2)
            (agent_at ?r2 ?a2)
            (different ?a1 ?a2)
            (can_move ?a1 ?t1)
            (can_place ?a2 ?r2)
            )
    :effect
        (and
            (agent_at ?t1 ?a1)
            (not (agent_at ?f1 ?a1))
            (not (holding ?it2 ?a2))
            (in_room ?it2 ?r2)
            (empty_hand ?a2)
            (increase (plan_cost) 1)
            )
)

(:action move_to_wash
    :parameters (?a1 - agent ?f1 - room ?t1 - room ?a2 - agent ?it2 - item ?r2 - room)
    :precondition
        (and
            (agent_at ?f1 ?a1)
            (connected ?f1 ?t1)
            (agent_at ?r2 ?a2)
            (holding ?it2 ?a2)
            (has_sink ?r2)
            (dirty ?it2)
            (different ?a1 ?a2)
            (can_move ?a1 ?t1)
            (can_wash ?a2 ?r2)
            )
    :effect
        (and
            (agent_at ?t1 ?a1)
            (not (agent_at ?f1 ?a1))
            (clean ?it2)
            (not (dirty ?it2))
            (increase (plan_cost) 1)
            )
)

(:action move_to_noop
    :parameters (?a1 - agent ?f1 - room ?t1 - room ?a2 - agent)
    :precondition
        (and
            (agent_at ?f1 ?a1)
            (connected ?f1 ?t1)
            (different ?a1 ?a2)
            (can_move ?a1 ?t1)
            )
    :effect
        (and
            (agent_at ?t1 ?a1)
            (not (agent_at ?f1 ?a1))
            (increase (plan_cost) 1)
            )
)

(:action pick_pick
    :parameters (?a1 - agent ?it1 - item ?r1 - room ?a2 - agent ?it2 - item ?r2 - room)
    :precondition
        (and
            (in_room ?it1 ?r1)
            (agent_at ?r1 ?a1)
            (in_room ?it2 ?r2)
            (agent_at ?r2 ?a2)
            (different ?a1 ?a2)
            (different_item ?it1 ?it2)
            (can_pick ?a1 ?r1)
            (can_pick ?a2 ?r2)
            (empty_hand ?a1)
            (empty_hand ?a2)
            )
    :effect
        (and
            (holding ?it1 ?a1) 
            (not (in_room ?it1 ?r1))
            (holding ?it2 ?a2) 
            (not (in_room ?it2 ?r2))
            (not (empty_hand ?a1))
            (not (empty_hand ?a2))
            (increase (plan_cost) (+ (agent_cost ?a2 ?it2) (agent_cost ?a1 ?it1)))
            )
)

(:action pick_place
    :parameters (?a1 - agent ?it1 - item ?r1 - room ?a2 - agent ?it2 - item ?r2 - room)
    :precondition
        (and
            (in_room ?it1 ?r1)
            (agent_at ?r1 ?a1)
            (holding ?it2 ?a2)
            (agent_at ?r2 ?a2)
            (different ?a1 ?a2)
            (different_item ?it1 ?it2)
            (can_pick ?a1 ?r1)
            (can_place ?a2 ?r2)
            (empty_hand ?a1)
            )
    :effect
        (and
            (holding ?it1 ?a1) 
            (not (in_room ?it1 ?r1))
            (not (holding ?it2 ?a2))
            (in_room ?it2 ?r2)
            (empty_hand ?a2)
            (not (empty_hand ?a1))
            (increase (plan_cost) (agent_cost ?a1 ?it1))
            )
)

(:action pick_wash
    :parameters (?a1 - agent ?it1 - item ?r1 - room ?a2 - agent ?it2 - item ?r2 - room)
    :precondition 
        (and
            (in_room ?it1 ?r1)
            (agent_at ?r1 ?a1)
            (agent_at ?r2 ?a2)
            (holding ?it2 ?a2)
            (has_sink ?r2)
            (dirty ?it2)
            (different ?a1 ?a2)
            (different_item ?it1 ?it2)
            (can_pick ?a1 ?r1)
            (can_wash ?a2 ?r2)
            (empty_hand ?a1)
            )
    :effect
        (and
            (holding ?it1 ?a1) 
            (not (in_room ?it1 ?r1))
            (clean ?it2)
            (not (dirty ?it2))
            (not (empty_hand ?a1))
            (increase (plan_cost) 1)
            )
)

(:action pick_noop
    :parameters (?a1 - agent ?it1 - item ?r1 - room ?a2 - agent)
    :precondition
        (and
            (in_room ?it1 ?r1)
            (agent_at ?r1 ?a1)
            (different ?a1 ?a2)
            (can_pick ?a1 ?r1)
            (empty_hand ?a1)
            )
    :effect
        (and
            (holding ?it1 ?a1) 
            (not (in_room ?it1 ?r1))
            (not (empty_hand ?a1))
            (increase (plan_cost) 1)
            )
)

(:action place_place
    :parameters (?a1 - agent ?it1 - item ?r1 - room ?a2 - agent ?it2 - item ?r2 - room)
    :precondition
        (and
            (holding ?it1 ?a1)
            (agent_at ?r1 ?a1)
            (holding ?it2 ?a2)
            (agent_at ?r2 ?a2)
            (different ?a1 ?a2)
            (different_item ?it1 ?it2)
            (can_place ?a1 ?r1)
            (can_place ?a2 ?r2)
            )
    :effect
        (and
            (not (holding ?it1 ?a1))
            (in_room ?it1 ?r1)
            (not (holding ?it2 ?a2))
            (in_room ?it2 ?r2)
            (empty_hand ?a1)
            (empty_hand ?a2)
            (increase (plan_cost) 1)
            )
)

(:action place_wash
    :parameters (?a1 - agent ?it1 - item ?r1 - room ?a2 - agent ?it2 - item ?r2 - room)
    :precondition
        (and
            (holding ?it1 ?a1)
            (agent_at ?r1 ?a1)
            (agent_at ?r2 ?a2)
            (holding ?it2 ?a2)
            (has_sink ?r2)
            (dirty ?it2)
            (different ?a1 ?a2)
            (different_item ?it1 ?it2)
            (can_place ?a1 ?r1)
            (can_wash ?a2 ?r2)
            )
    :effect
        (and
            (not (holding ?it1 ?a1))
            (empty_hand ?a1)
            (in_room ?it1 ?r1)
            (clean ?it2)
            (not (dirty ?it2))
            (increase (plan_cost) 1)
            )
)

(:action place_noop
    :parameters (?a1 - agent ?it1 - item ?r1 - room ?a2 - agent)
    :precondition
        (and
            (holding ?it1 ?a1)
            (agent_at ?r1 ?a1)
            (different ?a1 ?a2)
            (can_place ?a1 ?r1)
            )
    :effect
        (and
            (not (holding ?it1 ?a1))
            (empty_hand ?a1)
            (in_room ?it1 ?r1)
            (increase (plan_cost) 1)
            )
)

(:action wash_wash
    :parameters (?a1 - agent ?it1 - item ?r1 - room ?a2 - agent ?it2 - item ?r2 - room)
    :precondition
        (and
            (agent_at ?r1 ?a1)
            (holding ?it1 ?a1)
            (has_sink ?r1)
            (dirty ?it1)
            (agent_at ?r2 ?a2)
            (holding ?it2 ?a2)
            (has_sink ?r2)
            (dirty ?it2)
            (different ?a1 ?a2)
            (different_item ?it1 ?it2)
            (can_wash ?a1 ?r1)
            (can_wash ?a2 ?r2)
            )
    :effect
        (and
            (clean ?it1)
            (not (dirty ?it1))
            (clean ?it2)
            (not (dirty ?it2))
            (increase (plan_cost) 1)
            )
)

(:action wash_noop
    :parameters (?a1 - agent ?it1 - item ?r1 - room ?a2 - agent)
    :precondition
        (and
            (agent_at ?r1 ?a1)
            (holding ?it1 ?a1)
            (has_sink ?r1)
            (dirty ?it1)
            (different ?a1 ?a2)
            (can_wash ?a1 ?r1)
            )
    :effect
        (and
            (clean ?it1)
            (not (dirty ?it1))
            (increase (plan_cost) 1)
            )
)
)