import numpy as np
import random
import os
import re

#Taken from gym macro overcooked
ITEMIDX = {
    "space": 0, "counter": 1, "agent": 2, "tomato": 3,
    "lettuce": 4, "plate": 5, "knife": 6, "delivery": 7, "onion": 8
}
TASKLIST = {1: "tomato salad", 2:"lettuce salad", 3:"onion salad", 4:"lettuce-tomato salad", 5:"onion-tomato salad", 6:"lettuce-onion salad", 7:"lettuce-onion-tomato salad"}

current_dir = os.getcwd()
FOLDER_PATH = os.path.join(current_dir, "generated_levels")

def get_next_level_number(folder):
    os.makedirs(folder, exist_ok=True)

    # Find all files matching the pattern "level<number>.txt"
    existing_files = os.listdir(folder)
    level_numbers = []

    for filename in existing_files:
        match = re.match(r"level(\d+)\.txt", filename)
        if match:
            level_numbers.append(int(match.group(1)))

    return max(level_numbers, default=0) + 1

# Function to generate the grid and save it to a file
def generate_random_grid(grid_size, item_counts, recipe):
    grid = np.full((grid_size, grid_size), ITEMIDX["space"])

    # Set the border to "counter" (1) initially
    grid[0, :] = ITEMIDX["counter"]
    grid[-1, :] = ITEMIDX["counter"]
    grid[:, 0] = ITEMIDX["counter"]
    grid[:, -1] = ITEMIDX["counter"]

    #border positions excluding corners(unreachable by agents)
    border_positions = [(0, i) for i in range(1, grid_size - 1)] + \
                       [(grid_size - 1, i) for i in range(1, grid_size - 1)] + \
                       [(i, 0) for i in range(1, grid_size - 1)] + \
                       [(i, grid_size - 1) for i in range(1, grid_size - 1)]

    # Place food items randomly on the border
    for item, count in item_counts.items():
        for _ in range(count):
            while True:
                row, col = random.choice(border_positions)
                if grid[row, col] == ITEMIDX["counter"]:
                    grid[row, col] = ITEMIDX[item]
                    break

    # Place two agents randomly in the inner area of the grid
    for _ in range(2):
        while True:
            row, col = random.randint(1, grid_size - 2), random.randint(1, grid_size - 2)
            if grid[row, col] == ITEMIDX["space"]:
                grid[row, col] = ITEMIDX["agent"]
                break

    filename = f"level{get_next_level_number(FOLDER_PATH)}.txt"
    filepath = os.path.join(FOLDER_PATH, filename)

    # Save the grid to a text file
    with open(filepath, 'w') as f:
        for row in grid:
            f.write(' '.join(map(str, row)) + '\n')
        f.write("---\n")
        f.write(TASKLIST[recipe])

    print(f"Grid saved to {filename}")


if __name__ == "__main__":
    grid_size = int(input("Enter the grid size: "))
    no_of_levels = int(input("How many levels would you like to generate"))
    recipe = int(input("Enter the number of the recipe you would like:\n 1: tomato salad\n 2:lettuce salad\n 3:onion salad\n 4:lettuce-tomato salad\n 5:onion-tomato salad\n 6:lettuce-onion salad\n 7:lettuce-onion-tomato salad"))

    if grid_size < 3 or grid_size < 3:
        print("Grid size must be at least 3x3.")
    else:
        item_counts = {}
        for item in ["tomato", "lettuce", "plate", "knife", "delivery", "onion"]:
            if item == "plate":
                item_counts[item] = 2
            else:
                count = int(input(f"Enter the number of '{item}' items: "))
                item_counts[item] = count

        for i in range(0, no_of_levels):
            generate_random_grid(grid_size, item_counts, recipe)