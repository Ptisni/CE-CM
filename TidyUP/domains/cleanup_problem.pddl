(define (problem cleanup_problem)
  (:domain cleanup)
  (:objects
    living_room kitchen study bedroom bathroom - room
    small_plate bowl duvet toothbrush - item
    person robot - agent
  )

  (:init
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

    ; Initial states
    (clean duvet)
    (clean toothbrush)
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
)
