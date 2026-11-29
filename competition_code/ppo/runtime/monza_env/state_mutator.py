def mutate_state(env, options):
    waypoint = options.get("waypoint", int(env.np_random.integers(len(env.points))) if env.random_start else None)
    if waypoint is None:
        env.sim.reset()
        env.settle()
    else:
        env.spawn(waypoint, options.get("speed", env.start_speed))
