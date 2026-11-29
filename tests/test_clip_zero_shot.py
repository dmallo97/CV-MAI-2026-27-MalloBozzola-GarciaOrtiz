import unittest
from unittest.mock import MagicMock, patch

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
from torch import nn

from forensics_app.core import ImageDocument
from forensics_app.tools.clip_zero_shot import (
    CLIP_MODELS,
    ClipZeroShotTool,
    build_prompts,
    parse_labels,
    plot_zero_shot,
    zero_shot,
)


class FakeInputs(dict):
    def to(self, device: torch.device) -> "FakeInputs":
        return self


class FakeProcessor:
    """Passes the prompts through so the fake model can embed them."""

    def __call__(self, images: list | None = None, text: list[str] | None = None, **kwargs) -> FakeInputs:
        return FakeInputs(images=images) if images is not None else FakeInputs(text=text)


class FakeOutput:
    def __init__(self, pooler_output: torch.Tensor) -> None:
        self.pooler_output = pooler_output


class FakeClip(nn.Module):
    """The image embedding is [1, 0]; a prompt with 'cat' embeds to [1, 0], any other to [0, 1]."""

    def __init__(self) -> None:
        super().__init__()
        self.logit_scale = nn.Parameter(torch.tensor(np.log(100.0)))

    def get_image_features(self, images: list) -> FakeOutput:  # transformers >= 5 returns an output object
        return FakeOutput(torch.tensor([[2.0, 0.0]]))

    def get_text_features(self, text: list[str]) -> torch.Tensor:  # older versions return the tensor
        return torch.tensor([[1.0, 0.0] if "cat" in prompt else [0.0, 1.0] for prompt in text])


class LabelsAndPromptsTests(unittest.TestCase):
    def test_one_label_per_line_without_blanks_or_repeats(self) -> None:
        self.assertEqual(parse_labels(" cat \n\ndog\ncat\n  \nfox\n"), ["cat", "dog", "fox"])

    def test_template_is_filled_with_each_label(self) -> None:
        self.assertEqual(build_prompts(["one cat", "two cats"], "a photo of {}."),
                         ["a photo of one cat.", "a photo of two cats."])

    def test_template_needs_one_placeholder(self) -> None:
        for template in ("a photo", "{} and {}"):
            with self.assertRaises(ValueError):
                build_prompts(["cat"], template)


class ZeroShotTests(unittest.TestCase):
    def test_probabilities_follow_the_cosine_similarity(self) -> None:
        probabilities = zero_shot(FakeClip(), FakeProcessor(), Image.new("RGB", (8, 8)), ["cat", "dog", "fox"])

        # cosine similarities 1, 0, 0 scaled by 100 -> almost all the probability goes to 'cat'
        self.assertEqual(probabilities.shape, (3,))
        self.assertAlmostEqual(float(probabilities.sum()), 1.0, places=5)
        self.assertGreater(probabilities[0], 0.99)
        self.assertAlmostEqual(float(probabilities[1]), float(probabilities[2]), places=6)

    def test_plot_has_image_and_one_bar_per_label(self) -> None:
        figure = plot_zero_shot(Image.new("RGB", (40, 30)), ["a", "b", "c"], np.array([0.2, 0.7, 0.1]), "{}")

        image_axis, bar_axis = figure.axes
        self.assertEqual(len(bar_axis.patches), 3)
        self.assertEqual(bar_axis.get_yticklabels()[-1].get_text(), "b")  # most probable on top
        self.assertEqual(bar_axis.get_title(), 'template: "{}"')
        plt.close(figure)


class ClipZeroShotToolTests(unittest.TestCase):
    def test_classifies_the_current_image(self) -> None:
        document = ImageDocument()
        document.current = Image.new("RGB", (40, 30), "white")

        with patch("forensics_app.tools.clip_zero_shot._ask_options",
                   return_value=(CLIP_MODELS[0], "a photo of a {}.", ["dog", "cat"])), \
                patch("forensics_app.tools.clip_zero_shot.load_clip", return_value=(FakeClip(), FakeProcessor())), \
                patch("forensics_app.tools.clip_zero_shot.training_device", return_value="cpu"):
            result = ClipZeroShotTool().run(MagicMock(), document)

        self.assertIn("'cat'", result.message)
        self.assertEqual(result.details["Model"], CLIP_MODELS[0])
        self.assertEqual(list(result.details)[-2:], ["p(cat)", "p(dog)"])  # most probable first
        self.assertIsNotNone(result.image)

    @patch("forensics_app.tools.clip_zero_shot._ask_options", return_value=None)
    def test_cancel_returns_none(self, _ask_options) -> None:
        self.assertIsNone(ClipZeroShotTool().run(MagicMock(), ImageDocument()))


if __name__ == "__main__":
    unittest.main()
