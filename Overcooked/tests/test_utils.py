import random

import numpy as np
import pytest
from PIL import Image

from utils.generate_levels import ITEMIDX, TASKLIST, generate_random_grid, get_next_level_number
from utils.gif_from_npy import npy_folder_to_gif


def test_get_next_level_number_ignores_nonmatching_files(tmp_path):
    (tmp_path / "level1.txt").write_text("")
    (tmp_path / "level3.txt").write_text("")
    (tmp_path / "level_bad.txt").write_text("")

    assert get_next_level_number(tmp_path) == 4


def test_generate_random_grid_writes_level_file(tmp_path, monkeypatch):
    import utils.generate_levels as generate_levels_module

    monkeypatch.setattr(generate_levels_module, "FOLDER_PATH", str(tmp_path))
    random.seed(0)

    generate_random_grid(
        grid_size=5,
        item_counts={
            "tomato": 1,
            "lettuce": 1,
            "plate": 1,
            "knife": 1,
            "delivery": 1,
            "onion": 1,
        },
        recipe=4,
    )

    path = tmp_path / "level1.txt"
    body, task = path.read_text().split("---\n")
    grid = np.array([[int(value) for value in line.split()] for line in body.strip().splitlines()])

    assert task == TASKLIST[4]
    assert grid.shape == (5, 5)
    assert np.count_nonzero(grid == ITEMIDX["agent"]) == 2
    assert np.count_nonzero(grid == ITEMIDX["space"]) > 0


def test_npy_folder_to_gif_sorts_frames_and_writes_gif(tmp_path):
    frames = tmp_path / "frames"
    frames.mkdir()
    np.save(frames / "frame_0002.npy", np.full((2, 2, 3), 255, dtype=np.uint8))
    np.save(frames / "frame_0001.npy", np.zeros((2, 2, 3), dtype=float))
    output = tmp_path / "out.gif"

    npy_folder_to_gif(frames, output, fps=8)

    with Image.open(output) as image:
        assert image.format == "GIF"
        assert image.n_frames == 2


def test_npy_folder_to_gif_rejects_empty_folder(tmp_path):
    with pytest.raises(ValueError, match="No valid .npy files"):
        npy_folder_to_gif(tmp_path, tmp_path / "out.gif")
