from pathlib import Path
from unittest.mock import Mock

from medmnist.utils import save_frames_as_gif


def test_gif_path():
    frame = Mock()
    path = Path("frames.gif")
    save_frames_as_gif([frame], path)
    frame.save.assert_called_once_with(
        str(path), save_all=True, append_images=[], duration=200, loop=0
    )
