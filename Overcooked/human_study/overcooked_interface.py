import pygame
from collections import defaultdict
from planners.mcts_puct import MCTSAgentConfig, MCTSAgent
from planners.game import ParameterizedJointActionGame as pjag
from copy import deepcopy
import os
import json
import numpy as np
from PIL import Image
from planners.baseline import BaselineAgent
from utils.gym_compat import reset_env, step_env

# This interface belongs to the capability-experiment project, not the
# Overcooked environment package, because it depends on local planners.
PATH = os.getcwd() + "/trajectories/"
MACRO_PATH = os.getcwd() + "/macro_trajectories/"
MA_ACTIONIDX = {"stay": 0, "get tomato": 1, "get lettuce": 2, "get onion": 3, "get plate 1": 4, "get plate 2": 5, "go to knife 1": 6, "go to knife 2": 7, "deliver": 8, "chop": 9, "go to counter": 10}
ACTIONIDX = {"right": 0, "down": 1, "left": 2, "up": 3, "stay": 4}
class OvercookedInterface:
    def __init__(self, env: object, agent_beliefs: defaultdict, save: bool=True):
        """
        Initialize the interface.

        Parameters:
        - env: Overcooked_Env instance
        - agent_beliefs: Dictionary of beliefs about the agents in the environment. To believe that human-controlled agent can perform all macro actions, pass in a defaultdict with all macro actions set to 1.
        """

        self.sim_env = env
        self.planner_env = deepcopy(env)
        self.planner_env.restricted_actions = defaultdict(lambda: 0)  # Default to no restrictions
        self.game = pjag(capabilities=agent_beliefs, env=self.planner_env)
        self.planner_state = self.game.reset()
        self.sim_state = reset_env(self.sim_env)
        self.player_agent_index = 1 # by convention, the player agent is always index 1.
        puct_cfg = MCTSAgentConfig()
        self.puct_agent = MCTSAgent(puct_cfg, self.game)
        self.reward = 0
        self.done = False
        self.ai_macro_action = None
        self.save = save
        self.state_traj = []
        self.image_traj = []
        # Initialize pygame for keyboard input
        pygame.init()
        pygame.font.init()
        self.font = pygame.font.SysFont('Arial', 20)

        self.key_to_action = {
            pygame.K_RIGHT: "right",  # Movement action
            pygame.K_DOWN: "down",    # Movement action
            pygame.K_LEFT: "left",    # Movement action
            pygame.K_UP: "up",        # Movement action
            pygame.K_SPACE: "stay"    # Movement action
        }

        self.sim_env.game.on_init(play=True) # Initialize pygame screen for rendering
        self.sim_env.render()

    def loop(self):
        """
        Perform a step in the environment. Non-player agent will use MCTS to plan their actions, while the player agent will use the keyboard for input.
        The player agent's actions are restricted to the allowed actions defined in the capabilities.

        Parameters:
        
        Returns:
        - obs, rewards, done, info: Environment step outputs.
        """
        mac_done = self.sim_env.computeMacroActionDone() # this could be replaced by a call to check if we are in a macro state or not.
        # If we are in a macro state, we can get a new macro action. If not, we wait/keep going until we are in a macro state.

        # get the plan of the AI agent:
        if mac_done[0]:
            self.render_planner_action("Thinking...")
            macro_action, _ = self.puct_agent.step(self.game, self.planner_state, self.reward, self.done, output_debug_info=False)

            self.ai_macro_action = macro_action[0]
    
        self.render_planner_action(self.sim_env.macroActionName[self.ai_macro_action])
        ai_micro_action = self.sim_env.computeLowLevelActions([self.ai_macro_action, 0])[0] # Get the micro action for the AI agent

        pygame.event.clear()
        player_action = None
        while player_action is None:
            for event in pygame.event.get():
                if event.type == pygame.KEYDOWN:
                    if event.key in self.key_to_action:
                        player_action = self.key_to_action[event.key]
                        player_action = ACTIONIDX[player_action]  # Convert to action index
                        break

        actions = [ai_micro_action, player_action]

        self.sim_state, reward, self.done, info = step_env(self.sim_env, actions)
        self.planner_state, _, _, _ = self.game.micro_step(actions)
        self.reward = reward[0]  # To work with MCTS
        
        if self.save:
            self.state_traj.append(deepcopy(self.sim_state))
        
        # render the env and save the image
        img = self.sim_env.render()
        if self.save:
            self.image_traj.append(img)

        return self.sim_state, reward, self.done, info
    
    def render_planner_action(self, action_name):
        """
        Render the planner-controlled agent's action on the screen.

        Parameters:
        - action_name: The name of the action to render.
        """

        # Create a text surface for the planner's actions
        text_surface = self.font.render(f"Robbie's Action: {action_name}", True, (255, 255, 255))  # White text

        # Render the text on the screen
        screen = pygame.display.get_surface()
        rect = pygame.Rect(10, 10, 280, 50)  # match your text position and size
        pygame.draw.rect(screen, (0, 0, 0), rect)
        if screen is not None:
            screen.blit(text_surface, (10, 10))  # Position at the top-left corner
            pygame.display.flip()

    def close(self):
        """Close the pygame window."""
        pygame.quit()

        filename = self._save() if self.save else None
        print(f"Game saved to {filename}" if filename else "Game not saved.")


    def _save(self):
        """
        Save the game state and images to a file.

        Returns:
        - fname: The name of the saved file, or None if saving was not successful.
        """
        os.makedirs(PATH, exist_ok=True)
        dirs = os.listdir(PATH)
        
        # Find next available 4-digit folder name
        existing = [int(d) for d in dirs]
        next_id = max(existing) + 1 if existing else 0
        fname = f"{next_id:04d}/"
        traj_dir = PATH + fname
        os.mkdir(traj_dir)
        imgs_dir = traj_dir + "imgs/"
        os.mkdir(imgs_dir)

        # Save vector trajectory as .npy
        vector_path = traj_dir + "trajectory.npy"
        np.save(vector_path, np.array(self.state_traj))

        # Save each image
        for i, frame in enumerate(self.image_traj):
            np.save(os.path.join(imgs_dir, f"frame_{i:04d}.npy"), frame)

        # Save metadata
        metadata = {
            "gt_restrictions": self.sim_env.restricted_actions,
            "datetime": str(np.datetime64('now')),
            "map": self.sim_env.initMap,
            "task": self.sim_env.task,
            "agent_beliefs": self.game.capabilities,
        }
        
        with open(traj_dir + "metadata.json", "w") as f:
            json.dump(metadata, f, indent=4)
        
        return fname

class OvercookedMacroInterface:
    def __init__(self, env: object, agent_beliefs: defaultdict, save: bool=True):
        """
        Initialize the interface.

        Parameters:
        - env: Overcooked_Env instance
        - agent_beliefs: Dictionary of beliefs about the agents in the environment. To believe that human-controlled agent can perform all macro actions, pass in a defaultdict with all macro actions set to 1.
        """

        self.sim_env = env
        self.restrictions = env.restricted_actions
        self.planner_env = deepcopy(env)
        self.planner_env.restricted_actions = defaultdict(lambda: 0)  # Default to no restrictions
        self.game = pjag(capabilities=agent_beliefs, env=self.planner_env)
        self.planner_state = self.game.reset()
        self.sim_state = reset_env(self.sim_env)
        self.player_agent_index = 1 # by convention, the player agent is always index 1.
        puct_cfg = MCTSAgentConfig()
        self.puct_agent = MCTSAgent(puct_cfg, self.game)
        self.reward = 0
        self.done = False
        self.save = save
        self.state_traj = []
        self.image_traj = []
        self.macro_actions = [0, 0]
        # Initialize pygame for keyboard input
        pygame.init()
        pygame.font.init()
        self.font = pygame.font.SysFont('Arial', 20)

        self.key_to_action = {
            pygame.K_1: "get tomato",  
            pygame.K_2: "get lettuce",    
            pygame.K_3: "get onion",    
            pygame.K_4: "get plate 1",        
            pygame.K_5: "get plate 2",
            pygame.K_6: "go to knife 1",
            pygame.K_7: "go to knife 2",
            pygame.K_8: "deliver",
            pygame.K_9: "chop",
            pygame.K_0: "go to counter",
            pygame.K_SPACE: "stay"
        }

        # TODO: Add the mappings on the screen to show the player.

        self.sim_env.game.on_init(play=False) # Initialize pygame screen for rendering
        img = self.sim_env.render()
        self._init_macro_screen(img)
        self._render_macro_screen(img)

    def loop(self, debug=True):
        """
        Perform a step in the environment. Non-player agent will use MCTS to plan their actions, while the player agent will use the keyboard for input.
        The player agent's actions are restricted to the allowed actions defined in the capabilities.

        Parameters:
        
        Returns:
        - obs, rewards, done, info: Environment step outputs.
        """
        
        self.render_planner_action("Thinking...")
        macro_action, info = self.puct_agent.step(self.game, self.planner_state, self.reward, self.done, output_debug_info=True)
        print(info) if debug else None
        self.ai_macro_action = macro_action[0]
        self.render_planner_action(self.sim_env.macroActionName[self.ai_macro_action])

        pygame.event.clear()
        player_action = None

        while player_action is None:
            for event in pygame.event.get():
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_t:
                        # Ask for planner suggestion
                        self.render_planner_action("Tell me what to do!")
                        # Wait for the user to choose an action for the AI
                        waiting_for_ai_action = True
                        while waiting_for_ai_action:
                            for inner_event in pygame.event.get():
                                if inner_event.type == pygame.KEYDOWN:
                                    if inner_event.key in self.key_to_action:
                                        _action = self.key_to_action[inner_event.key]
                                        self.ai_macro_action = MA_ACTIONIDX[_action]
                                        waiting_for_ai_action = False
                                        break  # exit the inner for loop
                        # Go back to waiting for player's own action
                        player_action = None  # redundant, but explicit
                        self.render_planner_action("Choose your action!")
                        break  # break current event loop to return to top of while
                    elif event.key in self.key_to_action:
                        player_action = self.key_to_action[event.key]
                        player_action = MA_ACTIONIDX[player_action]
                        break  # valid action picked, exit loop
                        
        self.macro_actions = [self.ai_macro_action, player_action]
        self.planner_state, _, _, _ = self.game.step(self.macro_actions)
        
        macro_actions_done = False
        timeout = 0
        while not macro_actions_done and timeout < 20:
            micro_actions = self.sim_env.computeLowLevelActions(self.macro_actions)  # Get the micro actions for both agents
            self.sim_state, reward, self.done, info = step_env(self.sim_env, micro_actions)
            self.reward = reward[0]  # To work with MCTS
            img = self.sim_env.render()
            self._render_macro_screen(img)  # Render the macro screen with the current game state
            ma = self.sim_env.computeMacroActionDone()  # Check if the macro actions are done
            if self.done:
                break # Exit if game is done
            if all(ma):
                macro_actions_done = True

            if self.save:
                self.state_traj.append(deepcopy(self.sim_state))
                self.image_traj.append(img)

            timeout += 1

        return self.sim_state, reward, self.done, info
    
    def render_planner_action(self, action_name):
        """
        Render the planner-controlled agent's action on the screen.

        Parameters:
        - action_name: The name of the action to render.
        """

        # Create a text surface for the planner's actions
        text_surface = self.font.render(f"Robbie's Action: {action_name}", True, (255, 255, 255))  # White text

        # Render the text on the screen
        screen = pygame.display.get_surface()
        rect = pygame.Rect(10, 10, 310, 50)  # match your text position and size
        pygame.draw.rect(screen, (0, 0, 0), rect)
        if screen is not None:
            screen.blit(text_surface, (10, 10))  # Position at the top-left corner
            pygame.display.flip()

    def close(self):
        """Close the pygame window."""
        pygame.quit()

        filename = self._save() if self.save else None
        print(f"Game saved to {filename}" if filename else "Game not saved.")


    def _save(self):
        """
        Save the game state and images to a file.

        Returns:
        - fname: The name of the saved file, or None if saving was not successful.
        """
        os.makedirs(MACRO_PATH, exist_ok=True)
        dirs = os.listdir(MACRO_PATH)
        
        # Find next available 4-digit folder name
        existing = [int(d) for d in dirs]
        next_id = max(existing) + 1 if existing else 0
        fname = f"{next_id:04d}/"
        traj_dir = MACRO_PATH + fname
        os.mkdir(traj_dir)
        imgs_dir = traj_dir + "imgs/"
        os.mkdir(imgs_dir)

        # Save vector trajectory as .npy
        vector_path = traj_dir + "trajectory.npy"
        np.save(vector_path, np.array(self.state_traj))

        # Save each image
        for i, frame in enumerate(self.image_traj):
            np.save(os.path.join(imgs_dir, f"frame_{i:04d}.npy"), frame)

        # Save metadata
        metadata = {
            "gt_restrictions": self.sim_env.restricted_actions,
            "datetime": str(np.datetime64('now')),
            "map": self.sim_env.initMap,
            "task": self.sim_env.task,
            "agent_beliefs": self.game.capabilities,
        }
        
        with open(traj_dir + "metadata.json", "w") as f:
            json.dump(metadata, f, indent=4)
        
        return fname
    
    def _init_macro_screen(self, img):
        """
        Initialize the macro screen for rendering.
        """
        # get dimensions from the image
        surface_width, surface_height = img.shape[1], img.shape[0]
        self.screen = pygame.display.set_mode((surface_width*1.3, surface_height))
        pygame.display.set_caption("Overcooked Game")
        self.screen.fill((0, 0, 0))

        # display the macro actions on the screen as instructions
        instructions = [
            "Commands:",
            "1: Get Tomato",
            "2: Get Lettuce",
            "3: Get Onion",
            "4: Get Plate 1",
            "5: Get Plate 2",
            "6: Go to Knife 1",
            "7: Go to Knife 2",
            "8: Deliver",
            "9: Chop",
            "0: Go to Counter",
            "Space bar: Stay",
            "T: Tell Robbie what to do"
        ]
        task = self.sim_env.task.split(" ")[0].split("-")
        goal = ["Ingredients:"] + task if len(task) > 1 else ["Ingredients: " + task[0]]
        surface_width = img.shape[1]  # width from (H, W, C)
        text_x = surface_width + 20
        y_offset = 20
        for instruction in instructions:
            text_surface = self.font.render(instruction, True, (255, 255, 255))
            self.screen.blit(text_surface, (text_x, y_offset))
            y_offset += 30
        y_offset += 30
        for line in goal:
            # Render each line of the goal
            text_surface = self.font.render(line, True, (255, 255, 255))
            self.screen.blit(text_surface, (text_x, y_offset))
            y_offset += 30
        
        # add capabilities (call them restricted actions)
        y_offset += 30
        restrictions = []

        for action in self.restrictions.keys():
            if self.restrictions[action] == 1:
                restrictions.append(f"{action} restricted")
        if restrictions:
            text_surface = self.font.render("Restricted Actions:", True, (255, 255, 255))
            self.screen.blit(text_surface, (text_x, y_offset))
            y_offset += 30
            for restriction in restrictions:
                text_surface = self.font.render(restriction, True, (255, 255, 255))
                self.screen.blit(text_surface, (text_x, y_offset))
                y_offset += 30

        pygame.display.flip()
        pygame.display.update()

    def _render_macro_screen(self, img):
        """
        Render the macro screen with the current game state and instructions.

        Parameters:
        - img: The current game image to display.
        """
        self.screen.fill((0, 0, 0))
        
        img_surface = pygame.surfarray.make_surface(img.swapaxes(0, 1))
        self.screen.blit(img_surface, (0, 0))
        # Render the instructions again
        instructions = [
            "Commands:",
            "1: Get Tomato",
            "2: Get Lettuce",
            "3: Get Onion",
            "4: Get Plate 1",
            "5: Get Plate 2",
            "6: Go to Knife 1",
            "7: Go to Knife 2",
            "8: Deliver",
            "9: Chop",
            "0: Go to Center",
            "Space bar: Stay",
            "T: Instruct Robbie"
        ]
        task = self.sim_env.task.split(" ")[0].split("-")
        goal = ["Ingredients:"] + task if len(task) > 1 else ["Ingredients: " + task[0]]
        surface_width = img.shape[1]  # width from (H, W, C)
        text_x = surface_width + 20
        y_offset = 20
        for instruction in instructions:
            text_surface = self.font.render(instruction, True, (255, 255, 255))
            self.screen.blit(text_surface, (text_x, y_offset))
            y_offset += 30
        y_offset += 30
        for line in goal:
            # Render each line of the goal
            text_surface = self.font.render(line, True, (255, 255, 255))
            self.screen.blit(text_surface, (text_x, y_offset))
            y_offset += 30
        # add capabilities (call them restricted actions)
        y_offset += 30
        restrictions = []

        for action in self.restrictions.keys():
            if self.restrictions[action] == 1:
                restrictions.append(f"{action} restricted")
        if restrictions:
            text_surface = self.font.render("Restricted Actions:", True, (255, 255, 255))
            self.screen.blit(text_surface, (text_x, y_offset))
            y_offset += 30
            for restriction in restrictions:
                text_surface = self.font.render(restriction, True, (255, 255, 255))
                self.screen.blit(text_surface, (text_x, y_offset))
                y_offset += 30
        
        pygame.display.flip()

class OvercookedMacroInterfaceBaseline(OvercookedMacroInterface):
    def __init__(self, sim_env: object, save: bool=False):
        beliefs = defaultdict(lambda: 1)  # Assume all macro actions are allowed
        super().__init__(sim_env, beliefs, save)
        self.baseline_agent = BaselineAgent(self.game)

    def loop(self, debug=True):
        """
        Perform a step in the environment. Non-player agent will use a baseline policy to perform their actions, while the player agent will use the keyboard for input.
        The player agent's actions are restricted to the allowed actions defined in the capabilities.

        Parameters:
        
        Returns:
        - obs, rewards, done, info: Environment step outputs.
        """
        
        self.render_planner_action("Thinking...")
        macro_action = self.baseline_agent.step(self.planner_state)
        self.ai_macro_action = macro_action[0]
        self.render_planner_action(self.sim_env.macroActionName[self.ai_macro_action])

        pygame.event.clear()
        player_action = None

        while player_action is None:
            for event in pygame.event.get():
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_t:
                        # Ask for planner suggestion
                        self.render_planner_action("Tell me what to do!")
                        # Wait for the user to choose an action for the AI
                        waiting_for_ai_action = True
                        while waiting_for_ai_action:
                            for inner_event in pygame.event.get():
                                if inner_event.type == pygame.KEYDOWN:
                                    if inner_event.key in self.key_to_action:
                                        _action = self.key_to_action[inner_event.key]
                                        self.ai_macro_action = MA_ACTIONIDX[_action]
                                        waiting_for_ai_action = False
                                        break  # exit the inner for loop
                        # Go back to waiting for player's own action
                        player_action = None  # redundant, but explicit
                        self.render_planner_action("Choose your action!")
                        break  # break current event loop to return to top of while
                    elif event.key in self.key_to_action:
                        player_action = self.key_to_action[event.key]
                        player_action = MA_ACTIONIDX[player_action]
                        break  # valid action picked, exit loop
                    
                    elif event.key == pygame.K_ESCAPE:
                        print("Exiting the game.")
                        return self.sim_state, 0, True, {}  # Exit the game
                    
        self.macro_actions = [self.ai_macro_action, player_action]
        self.planner_state, _, _, _ = self.game.step(self.macro_actions)
        
        macro_actions_done = False
        timeout = 0
        while not macro_actions_done and timeout < 20:
            micro_actions = self.sim_env.computeLowLevelActions(self.macro_actions)  # Get the micro actions for both agents
            self.sim_state, reward, self.done, info = step_env(self.sim_env, micro_actions)
            self.reward = reward[0]  # To work with MCTS
            img = self.sim_env.render()
            self._render_macro_screen(img)  # Render the macro screen with the current game state
            ma = self.sim_env.computeMacroActionDone()  # Check if the macro actions are done
            if self.done:
                break # Exit if game is done
            if all(ma):
                macro_actions_done = True

            if self.save:
                self.state_traj.append(deepcopy(self.sim_state))
                self.image_traj.append(img)

            timeout += 1

        return self.sim_state, reward, self.done, info
