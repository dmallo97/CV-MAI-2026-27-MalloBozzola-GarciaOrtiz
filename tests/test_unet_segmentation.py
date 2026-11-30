from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch

from forensics_app.core import ImageDocument
from forensics_app.tools.unet_segmentation import (
    FIRST_FOOD,
    H,
    W,
    UNet,
    UnetSegmentationTool,
    UnetTrainingTool,
    build_loaders,
    dice_coef,
    evaluate,
    ground_truth_for,
    load_pairs,
    load_trained,
    mask_dice,
    pair_files,
    plot_segmentation,
    save_trained,
    segment,
    split_train_val,
    train_unet,
)


def _write_pair(folder: Path, image_folder: str, mask_folder: str, name: str, extension: str = ".jpg") -> None:
    """A 416 x 256 tray whose left half is food (class 11, cucumber) and right half tray (class 1)."""
    (folder / image_folder).mkdir(parents=True, exist_ok=True)
    (folder / mask_folder).mkdir(parents=True, exist_ok=True)
    image = np.zeros((256, 416, 3), dtype=np.uint8)
    image[:, :208] = (0, 200, 0)
    Image.fromarray(image).save(folder / image_folder / f"{name}{extension}")
    mask = np.ones((256, 416), dtype=np.uint8)
    mask[:, :208] = 11
    Image.fromarray(np.stack([mask] * 3, axis=-1)).save(folder / mask_folder / f"{name}.png")  # RGB, like the dataset


def _write_dataset(folder: Path) -> None:
    for name in ("a", "b", "c"):
        _write_pair(folder, "XTrain", "yTrain", name)
    _write_pair(folder, "XTrain", "yTrain", "d", ".JPG")  # some images of the dataset are upper case
    _write_pair(folder, "XTest", "yTest", "t")


class DiceTests(unittest.TestCase):
    def test_notebook_example(self) -> None:
        # Two 2x2 squares shifted by two columns: they share 2 of their 4 pixels
        pred = torch.tensor([[0, 1, 1, 0], [0, 1, 1, 0], [0, 0, 0, 0], [0, 0, 0, 0]]).float()[None, None]
        target = torch.tensor([[0, 0, 1, 1], [0, 0, 1, 1], [0, 0, 0, 0], [0, 0, 0, 0]]).float()[None, None]
        self.assertAlmostEqual(float(dice_coef(pred, target)), 0.5, places=5)

    def test_one_dice_per_image(self) -> None:
        ones, zeros = torch.ones(1, 1, 4, 4), torch.zeros(1, 1, 4, 4)
        dices = dice_coef(torch.cat([ones, ones]), torch.cat([ones, zeros]))
        self.assertAlmostEqual(float(dices[0]), 1.0, places=5)
        self.assertAlmostEqual(float(dices[1]), 0.0, places=5)

    def test_two_empty_masks_match(self) -> None:
        self.assertAlmostEqual(mask_dice(np.zeros((3, 3), np.uint8), np.zeros((3, 3), np.uint8)), 1.0)


class DataTests(unittest.TestCase):
    def test_pairs_by_name_and_binary_food_masks(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            _write_dataset(Path(folder))
            pairs = pair_files(Path(folder) / "XTrain", Path(folder) / "yTrain")
            images, masks = load_pairs(pairs)

        self.assertEqual([image.stem for image, _ in pairs], ["a", "b", "c", "d"])
        self.assertEqual(images.shape, (4, H, W, 3))
        self.assertEqual(masks.shape, (4, H, W))
        self.assertEqual(set(np.unique(masks)), {0, 1})
        self.assertTrue((masks[:, :, : W // 2] == 1).all())  # class 11 >= FIRST_FOOD is food
        self.assertTrue((masks[:, :, W // 2:] == 0).all())  # class 1 (tray) is not
        self.assertGreater(11, FIRST_FOOD)

    def test_split_is_disjoint_and_reproducible(self) -> None:
        train, val = split_train_val(100)
        self.assertEqual(len(val), 15)
        self.assertEqual(set(train) | set(val), set(range(100)))
        self.assertEqual(set(train) & set(val), set())
        np.testing.assert_array_equal(split_train_val(100)[1], val)

    def test_loaders_need_the_four_folders(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            _write_pair(Path(folder), "XTrain", "yTrain", "a")
            with self.assertRaises(ValueError):
                build_loaders(Path(folder))

    def test_ground_truth_is_the_mask_of_the_same_name(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            _write_dataset(Path(folder))
            self.assertEqual(ground_truth_for(Path(folder) / "XTest" / "t.jpg"), Path(folder) / "yTest" / "t.png")
            self.assertEqual(ground_truth_for(Path(folder) / "XTrain" / "d.JPG"), Path(folder) / "yTrain" / "d.png")
            self.assertIsNone(ground_truth_for(Path(folder) / "XTest" / "missing.jpg"))
        self.assertIsNone(ground_truth_for(Path("photos/tray.jpg")))
        self.assertIsNone(ground_truth_for(None))


class ModelTests(unittest.TestCase):
    def test_output_has_one_logit_per_pixel(self) -> None:
        self.assertEqual(UNet()(torch.zeros(2, 3, H, W)).shape, (2, 1, H, W))

    def test_train_keeps_best_epoch_and_evaluates(self) -> None:
        torch.manual_seed(0)
        with tempfile.TemporaryDirectory() as folder:
            _write_dataset(Path(folder))
            train_loader, val_loader, test_loader = build_loaders(Path(folder))
            model = UNet(base=4)

            history, best_dice = train_unet(model, train_loader, val_loader, epochs=2)

            self.assertEqual(len(history["train_loss"]), 2)
            self.assertEqual(best_dice, max(history["val_dice"]))
            self.assertEqual(evaluate(model, test_loader).shape, (1,))

    def test_save_load_and_segment_at_original_size(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            model = UNet()
            path = save_trained(model, Path(folder) / "models" / "unet.pt")
            loaded = load_trained(path)
            with self.assertRaises(ValueError):
                load_trained(Path(folder) / "missing.pt")

        for name, value in model.state_dict().items():
            torch.testing.assert_close(loaded.state_dict()[name], value)
        mask = segment(loaded, Image.new("RGB", (300, 150)))
        self.assertEqual(mask.shape, (150, 300))
        self.assertTrue(set(np.unique(mask)) <= {0, 1})

    def test_plot_adds_ground_truth_panel_with_dice(self) -> None:
        image, mask = Image.new("RGB", (40, 20)), np.ones((20, 40), np.uint8)

        figure = plot_segmentation(image, mask)
        self.assertEqual([axis.get_title() for axis in figure.axes],
                         ["Original Image", "Segmentation Mask", "Overlayed Mask"])
        plt.close(figure)
        figure = plot_segmentation(image, mask, mask)
        self.assertEqual(figure.axes[2].get_title(), "Segmentation Mask (Dice = 1.00)")
        plt.close(figure)


class UnetToolTests(unittest.TestCase):
    def test_trains_and_saves(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            _write_dataset(Path(folder))
            with patch("forensics_app.tools.unet_segmentation._ask_dataset_folder", return_value=Path(folder)), \
                    patch("forensics_app.tools.unet_segmentation._ask_epochs", return_value=1), \
                    patch("forensics_app.tools.unet_segmentation.training_device", return_value="cpu"), \
                    patch("forensics_app.tools.unet_segmentation.MODEL_FILE", Path(folder) / "unet.pt"):
                result = UnetTrainingTool().run(MagicMock(), ImageDocument())

            self.assertTrue((Path(folder) / "unet.pt").is_file())
        self.assertIn("unet.pt", result.message)
        # int(0.15 * 4) = 0 validation images -> validates on one training image
        self.assertEqual(result.details["Train / val / test images"], "4 / 1 / 1")
        self.assertEqual(result.details["Epochs"], "1")
        self.assertIn("(n = 1)", result.details["Test Dice"])
        self.assertIsNotNone(result.image)

    def test_segments_and_compares_with_ground_truth(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            _write_dataset(Path(folder))
            document = ImageDocument()
            document.load(Path(folder) / "XTest" / "t.jpg")
            with patch("forensics_app.tools.unet_segmentation._ask_threshold", return_value=0.5), \
                    patch("forensics_app.tools.unet_segmentation.load_trained", return_value=UNet()), \
                    patch("forensics_app.tools.unet_segmentation.segment",
                          return_value=np.ones((256, 416), np.uint8)):
                result = UnetSegmentationTool().run(MagicMock(), document)

        # Everything predicted as food, half of it is: Dice = 2 * 0.5 / (1 + 0.5)
        self.assertEqual(result.details["Dice"], "0.667")
        self.assertEqual(result.details["Food pixels"], "100.0%")
        self.assertEqual(result.details["Ground truth food pixels"], "50.0%")

    def test_without_ground_truth_only_segments(self) -> None:
        document = ImageDocument()
        document.current = Image.new("RGB", (40, 20))
        with patch("forensics_app.tools.unet_segmentation._ask_threshold", return_value=0.5), \
                patch("forensics_app.tools.unet_segmentation.load_trained", return_value=UNet()):
            result = UnetSegmentationTool().run(MagicMock(), document)

        self.assertEqual(result.details["Ground truth file"], "not found")
        self.assertNotIn("Dice", result.details)

    @patch("forensics_app.tools.unet_segmentation._ask_dataset_folder", return_value=None)
    def test_training_cancel_returns_none(self, _ask_dataset_folder) -> None:
        self.assertIsNone(UnetTrainingTool().run(MagicMock(), ImageDocument()))

    @patch("forensics_app.tools.unet_segmentation._ask_threshold", return_value=None)
    def test_segmentation_cancel_returns_none(self, _ask_threshold) -> None:
        self.assertIsNone(UnetSegmentationTool().run(MagicMock(), ImageDocument()))


if __name__ == "__main__":
    unittest.main()
