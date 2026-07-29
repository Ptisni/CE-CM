import numpy as np
import gymnasium as gym
import os
from itertools import product
from copy import deepcopy
from collections import defaultdict
from utils.gym_compat import reset_env, step_env

PATH = os.getcwd() + "/traj-compare/images/"

class JointActionGame:
    def __init__(self, env: gym.Env):
        assert isinstance(env.action_space, gym.spaces.Discrete), "Gymnasium env must have discrete action space!"
        self.env = deepcopy(env)
        self.name = self.env.nametag
        self.render_copy = None
        self.actions = self.legal_actions()

    def reset(self):
        return reset_env(self.env)[0]

    def close(self):
        self.env.close()
        if self.render_copy is not None:
            self.render_copy.close()

    def step(self, joint_action):
        ja = list(joint_action)
        obs, rew, done, info = self.env.run(ja)
        return obs[0], rew[0], done, info
    
    def micro_step(self, action):
        obs, rew, done, info = step_env(self.env, action)
        return obs[0], rew[0], done, info

    def render(self, mode='human', save=False, **kwargs):
        img = None
        if self.render_copy is None:
            self.render_copy = self.get_copy()
            self.render_copy.env.render(mode, **kwargs)
        else:
            self.render_copy.close()
            self.render_copy = self.get_copy()
            self.render_copy.env.render(mode, **kwargs)

        if save:
            i = 0
            while f"render_{i}.npy" in os.listdir(PATH):
                i += 1
            img = self.render_copy.env.render('rgb_array', **kwargs)
            np.save(PATH + f"render_{i}.npy", img)

    def legal_actions(self):
        actions = self.env.get_avail_macro_actions()
        la = list(product(actions[0], actions[1]))
        la.remove((0, 0)) if (0, 0) in la else None
        for action in la:
            if action[0] == action[1]:
                la.remove(action)
        return la

    def sample_action(self, rng: np.random.default_rng):
        legal_actions = self.legal_actions()
        return legal_actions[rng.integers(0, len(legal_actions))]

    def get_copy(self) -> "JointActionGame":
        return JointActionGame(deepcopy(self.env))

    def __str__(self):
        return str(self.env).split('<')[-1].split('>')[0].split(' ')[0]

    def get_state(self):
        return self.env.unwrapped.get_macro_vector_obs()[0]
 
class ParameterizedJointActionGame(JointActionGame):
    def __init__(self, capabilities: defaultdict, env: gym.Env):
        self.capabilities = capabilities
        super().__init__(env)

    def legal_actions(self):
        actions = self.env.get_avail_macro_actions()
        actions_0 = actions[0]
        actions_1 = [a for a in actions[1] if self.capabilities[a] != 0]
        la = list(product(actions_0, actions_1))
        la.remove((0, 0)) if (0, 0) in la else None
        for action in la:
            if action[0] == action[1]:
                la.remove(action)

        return la
    
    def get_copy(self) -> "ParameterizedJointActionGame":
        return ParameterizedJointActionGame(self.capabilities, deepcopy(self.env))
