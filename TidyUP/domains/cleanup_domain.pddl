(define (domain cleanup)

(:requirements :strips :disjunctive-preconditions :typing)

(:types
    living_room kitchen study bedroom bathroom - room
    small_plate bowl duvet toothbrush - item
    person robot - agent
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

    ; agent ?p is in room ?loc
    (agent_at ?room - room ?p - agent)

    ; rooms ?r1 and ?r2 are connected
    (connected ?r1 - room ?r2 - room)

    ; room ?room has a sink where dirty objects can be washed
    (has_sink ?room - room)
)

(:action move_to
    :parameters (?agent - agent ?from - room ?to - room)
    :precondition 
        (and 
            (agent_at ?from ?agent)
            (connected ?from ?to))
    :effect (and (agent_at ?to ?agent) (not (agent_at ?from ?agent)))
)

(:action pick
    :parameters (?agent - agent ?it - item ?room - room)
    :precondition (and (in_room ?it ?room) (agent_at ?room ?agent))
    :effect (and (holding ?it ?agent) (not (in_room ?it ?room)))
)

(:action place
    :parameters (?agent - agent ?it - item ?room - room)
    :precondition (and (holding ?it ?agent) (agent_at ?room ?agent))
    :effect (and (not (holding ?it ?agent)) (in_room ?it ?room))
)

(:action wash
    :parameters (?agent - agent ?it - item ?room - room)
    :precondition 
        (and
            (agent_at ?room ?agent)
            (holding ?it ?agent)
            (has_sink ?room)
            (dirty ?it))
    :effect (and (clean ?it) (not (dirty ?it)))
)

)