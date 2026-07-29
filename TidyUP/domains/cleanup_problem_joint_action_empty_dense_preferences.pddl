(define (problem cleanup_problem)
  (:domain cleanup)
  (:objects
    living_room kitchen study bedroom bathroom - room
    small_plate bowl duvet toothbrush - item
    person robot - agent
  )

  (:init
    ; Costs
    (= (plan_cost) 0)
    (= (agent_cost person small_plate) 1)
    (= (agent_cost robot small_plate) 4)
    (= (agent_cost person bowl) 1)
    (= (agent_cost robot bowl) 4)
    (= (agent_cost person duvet) 1)
    (= (agent_cost robot duvet) 1)
    (= (agent_cost person toothbrush) 1)
    (= (agent_cost robot toothbrush) 2)

    ; Locations
    (connected living_room kitchen)
    (connected living_room study)
    (connected living_room bedroom)
    (connected living_room bathroom)
    (connected kitchen living_room)
    (connected study living_room)
    (connected bedroom living_room)
    (connected bathroom living_room)
    (has_sink bathroom)
    (has_sink kitchen)

    ; Empty hands
    (empty_hand robot)
    (empty_hand person)

    ; Differences (restricts joint actions)
    (different person robot)
    (different robot person)

    ; Robot capabilities
    (can_move robot kitchen)
    (can_move robot living_room)
    (can_move robot bathroom)
    (can_move robot bedroom)
    (can_move robot study)

    (can_pick robot kitchen)
    (can_pick robot living_room)
    (can_pick robot bathroom)
    (can_pick robot bedroom)
    (can_pick robot study)

    (can_place robot kitchen)
    (can_place robot living_room)
    (can_place robot bathroom)
    (can_place robot bedroom)
    (can_place robot study)

    (can_wash robot kitchen)
    (can_wash robot living_room)
    (can_wash robot bathroom)
    (can_wash robot bedroom)
    (can_wash robot study)
  )

  (:goal ()
  )
  (:metric minimize (plan_cost))
)
