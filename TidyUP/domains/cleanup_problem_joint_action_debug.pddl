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
    (= (agent_cost person) 4)
    (= (agent_cost robot) 2)

    ; Locations
    (agent_at living_room person)
    (agent_at living_room robot)
    (connected living_room kitchen)
    (connected living_room study)
    (connected living_room bedroom)
    (connected living_room bathroom)
    (connected kitchen living_room)
    (connected study living_room)
    (connected bedroom living_room)
    (connected bathroom living_room)

    ; Objects in rooms
    (in_room small_plate study)
    (in_room bowl living_room)
    (in_room duvet living_room)
    (in_room toothbrush kitchen)
    (has_sink bathroom)
    (has_sink kitchen)

    ; Object states
    (dirty small_plate)
    (dirty bowl)
    (clean duvet)
    (clean toothbrush)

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

    ; Person capabilities
    (can_move person kitchen)
    (can_move person living_room)
    (can_move person bathroom)
    (can_move person bedroom)
    (can_move person study)

    (can_pick person kitchen)
    (can_pick person living_room)
    (can_pick person bathroom)
    (can_pick person bedroom)
    (can_pick person study)

    (can_place person kitchen)
    (can_place person living_room)
    (can_place person bathroom)
    (can_place person bedroom)
    (can_place person study)

    (can_wash person kitchen)
    (can_wash person living_room)
    (can_wash person bathroom)
    (can_wash person bedroom)
    (can_wash person study)
  )

  (:goal
    (and
      (in_room small_plate kitchen)
      (in_room bowl kitchen)
      (in_room duvet bedroom)
      (in_room toothbrush bathroom)
      (clean small_plate)
      (clean bowl)
    )
  )
  (:metric minimize (plan_cost))
)
