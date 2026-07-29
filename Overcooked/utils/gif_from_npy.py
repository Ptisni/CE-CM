import os
import numpy as np
from PIL import Image
import re

def npy_folder_to_gif(folder_path, output_path, fps=10):
    """
    Load all .npy image arrays from a folder and save them as a GIF.

    Parameters:
        folder_path (str): Path to folder containing .npy RGB image arrays.
        output_path (str): File path to save the resulting .gif.
        fps (int): Frames per second for the GIF.
    """
    def extract_frame_number(filename):
        match = re.search(r'\d+', filename)
        return int(match.group()) if match else -1

    files = sorted(
        [f for f in os.listdir(folder_path) if f.endswith('.npy')],
        key=extract_frame_number
    )

    frames = []
    for file in files:
        img_array = np.load(os.path.join(folder_path, file))
        if img_array.dtype != np.uint8:
            img_array = np.clip(img_array, 0, 255).astype(np.uint8)
        frame = Image.fromarray(img_array)
        frames.append(frame)

    if not frames:
        raise ValueError("No valid .npy files found in the specified folder.")

    # Save as GIF
    duration = 1000 / fps  # duration per frame in milliseconds
    frames[0].save(
        output_path,
        save_all=True,
        append_images=frames[1:],
        duration=duration,
        loop=0
    )
    print(f"Saved GIF to {output_path}")


if __name__ == "__main__":

    gifs_folder = 'gifs'

    if not os.path.exists(gifs_folder):
        os.makedirs(gifs_folder)

    folders = [f for f in os.listdir('macro_trajectories') if os.path.isdir(os.path.join('macro_trajectories', f))]

    for idx, folder in enumerate(folders):
        npy_folder_to_gif(folder_path=f'macro_trajectories/{folder}/imgs/', output_path=f'{gifs_folder}/trajectory_{folder}.gif', fps=8)
