(define (problem cleanup_problem)
(:domain cleanup)
(:objects
  living_room - room
  kitchen - room
  study - room
  bedroom - room
  bathroom - room
  small_plate - item
  bowl - item
  duvet - item
  toothbrush - item
  person - agent
  robot - agent
)
(:init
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
  (has_sink bathroom)
  (has_sink kitchen)
  (empty_hand robot)
  (empty_hand person)
  (different person robot)
  (different robot person)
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
  (= (plan_cost) 0.0)
  (= (agent_cost person) 4.0)
  (= (agent_cost robot) 2.0)
)
(:goal ())
(:metric minimize (plan_cost))
)