def reset_env(env):
    """Return only the observation from Gymnasium or legacy Gym reset output."""
    env_output = env.reset()
    if isinstance(env_output, tuple) and len(env_output) == 2 and isinstance(env_output[1], dict):
        return env_output[0]
    return env_output


def step_env(env, action):
    """Normalize Gymnasium and legacy Gym step output to obs, reward, done, info."""
    env_output = env.step(action)
    if len(env_output) == 5:
        obs, reward, terminated, truncated, info = env_output
        return obs, reward, terminated or truncated, info
    return env_output
