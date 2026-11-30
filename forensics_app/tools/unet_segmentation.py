"""Semantic segmentation of hospital meal trays with a small U-Net (Set 11.1): food vs. not food.
The model is trained from scratch on TrayDataset and evaluated with the Dice coefficient.
"""
from __future__ import annotations

import copy
from pathlib import Path
import random
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from forensics_app.core import ImageDocument
from .base import ForensicsTool, ToolResult
from .bow_classification import figure_to_image
from .yolo_detection import PROJECT_ROOT
from .yolo_training import training_device

DATASET_DIR = PROJECT_ROOT / "datasets" / "TrayDataset"  # Kaggle 'Tray Food Segmentation': XTrain, yTrain, XTest, yTest
MODEL_FILE = PROJECT_ROOT / "models" / "unet_tray.pt"
TRAIN_FOLDERS = ("XTrain", "yTrain")
TEST_FOLDERS = ("XTest", "yTest")
MASK_FOLDERS = {"XTrain": "yTrain", "XTest": "yTest"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

# Mask values are class indices: 0-4 are background, tray, cutlery, form and straw; 5 (meatball) onwards is food
FIRST_FOOD = 5
H, W = 128, 208  # keeps the 256 x 416 aspect ratio and is divisible by 8 (the U-Net downsamples 3 times)
BASE_CHANNELS = 16  # ~0.5 M parameters
BATCH_SIZE = 16
LEARNING_RATE = 1e-3
VAL_FRACTION = 0.15  # of XTrain, to choose the best epoch; XTest is only used at the end
SEED = 42
DEFAULT_EPOCHS = 15
DEFAULT_THRESHOLD = 0.5
OVERLAY_ALPHA = 0.5
FOOD_COLOR = (1.0, 0.85, 0.0)  # yellow, as the brightest class of the viridis mask in the slide


# ---------- Model ----------

def conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
    """Two 3x3 convolutions, each followed by BatchNorm and ReLU."""
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False), nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False), nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
    )


class UNet(nn.Module):
    """Encoder (conv + max-pool) x3, bottleneck, decoder (up-conv + skip connection + conv) x3, 1x1 head."""

    def __init__(self, in_channels: int = 3, out_channels: int = 1, base: int = BASE_CHANNELS) -> None:
        super().__init__()
        c1, c2, c3, c4 = base, base * 2, base * 4, base * 8
        self.enc1, self.enc2, self.enc3 = conv_block(in_channels, c1), conv_block(c1, c2), conv_block(c2, c3)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = conv_block(c3, c4)
        # Decoder: upsample, concatenate the skip connection, then convolve
        self.up3, self.dec3 = nn.ConvTranspose2d(c4, c3, 2, stride=2), conv_block(c3 * 2, c3)
        self.up2, self.dec2 = nn.ConvTranspose2d(c3, c2, 2, stride=2), conv_block(c2 * 2, c2)
        self.up1, self.dec1 = nn.ConvTranspose2d(c2, c1, 2, stride=2), conv_block(c1 * 2, c1)
        self.head = nn.Conv2d(c1, out_channels, 1)  # one score (logit) per pixel

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.bottleneck(self.pool(e3))
        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.head(d1)


class TraySegmentationDataset(Dataset):
    """(3, H, W) image in [0, 1] and (1, H, W) food mask; augment = random horizontal flip of both."""

    def __init__(self, images: np.ndarray, masks: np.ndarray, augment: bool = False) -> None:
        self.images, self.masks, self.augment = images, masks, augment

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.from_numpy(self.images[index]).permute(2, 0, 1).float() / 255.0
        y = torch.from_numpy(self.masks[index]).float().unsqueeze(0)
        if self.augment and random.random() < 0.5:
            x, y = x.flip(-1), y.flip(-1)
        return x, y


# ---------- Pure functions ----------

def list_images(folder: Path) -> list[Path]:
    return sorted(path for path in folder.iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS)


def pair_files(image_dir: Path, mask_dir: Path) -> list[tuple[Path, Path]]:
    """Match each image with the mask of the same name (7001a02.jpg <-> 7001a02.png)."""
    masks = {path.stem: path for path in list_images(mask_dir)}
    return [(path, masks[path.stem]) for path in list_images(image_dir) if path.stem in masks]


def read_mask(path: Path) -> np.ndarray:
    """(H, W) class indices; the masks are saved as RGB with 3 identical channels."""
    mask = np.array(Image.open(path))
    return mask[..., 0] if mask.ndim == 3 else mask


def food_mask(mask: np.ndarray) -> np.ndarray:
    """Class indices -> 1 for food (class >= 5), 0 for background, tray, cutlery, form and straw."""
    return (mask >= FIRST_FOOD).astype(np.uint8)


def load_pairs(pairs: list[tuple[Path, Path]]) -> tuple[np.ndarray, np.ndarray]:
    """Every pair resized to H x W in memory: (N, H, W, 3) uint8 images and (N, H, W) binary food masks."""
    images = np.zeros((len(pairs), H, W, 3), dtype=np.uint8)
    masks = np.zeros((len(pairs), H, W), dtype=np.uint8)
    for index, (image_path, mask_path) in enumerate(pairs):
        images[index] = np.array(Image.open(image_path).convert("RGB").resize((W, H), Image.BILINEAR))
        # NEAREST for the masks: interpolating would invent class values that do not exist
        masks[index] = np.array(Image.fromarray(read_mask(mask_path)).resize((W, H), Image.NEAREST))
    return images, food_mask(masks)


def split_train_val(n: int, fraction: float = VAL_FRACTION, seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    """Random (train, validation) indices; the validation set has int(fraction * n) images."""
    order = np.random.default_rng(seed).permutation(n)
    n_val = int(fraction * n)
    return order[n_val:], order[:n_val]


def build_loaders(dataset_dir: Path) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Train (with flips), validation and test loaders of a folder with XTrain, yTrain, XTest and yTest."""
    folders = [dataset_dir / name for name in (*TRAIN_FOLDERS, *TEST_FOLDERS)]
    missing = [folder.name for folder in folders if not folder.is_dir()]
    if missing:
        raise ValueError(f"'{dataset_dir.name}' has no {', '.join(missing)} folder(s).")
    images, masks = load_pairs(pair_files(*folders[:2]))
    test_images, test_masks = load_pairs(pair_files(*folders[2:]))
    if len(images) < 2 or len(test_images) == 0:
        raise ValueError(f"'{dataset_dir.name}' needs at least 2 training and 1 test image with their masks.")
    train_index, val_index = split_train_val(len(images))
    val_index = val_index if len(val_index) else train_index[:1]  # tiny datasets: validate on one training image
    return (
        DataLoader(TraySegmentationDataset(images[train_index], masks[train_index], augment=True),
                   batch_size=BATCH_SIZE, shuffle=True),
        DataLoader(TraySegmentationDataset(images[val_index], masks[val_index]), batch_size=BATCH_SIZE),
        DataLoader(TraySegmentationDataset(test_images, test_masks), batch_size=BATCH_SIZE),
    )


# Dice = 2 |P ∩ G| / (|P| + |G|): 1 if the masks match, 0 if they do not overlap. Unlike pixel accuracy, it is
# not fooled by the large background: predicting 'no food' everywhere gives a high accuracy but a Dice of 0.
def dice_coef(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """pred, target: (B, 1, H, W) in [0, 1]. Returns one Dice per image."""
    intersection = (pred * target).sum(dim=(1, 2, 3))
    total = pred.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    return (2 * intersection + eps) / (total + eps)


def loss_fn(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """BCE + (1 - soft Dice): the soft Dice uses probabilities instead of 0/1, so it is differentiable."""
    bce = F.binary_cross_entropy_with_logits(logits, target)
    return bce + (1 - dice_coef(torch.sigmoid(logits), target).mean())


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, threshold: float = DEFAULT_THRESHOLD) -> np.ndarray:
    """Hard Dice (thresholded 0/1 masks) of every image of the loader."""
    model.eval()
    device = next(model.parameters()).device
    dices = []
    for x, y in loader:
        pred = (torch.sigmoid(model(x.to(device))) > threshold).float()
        dices.append(dice_coef(pred, y.to(device)).cpu())
    return torch.cat(dices).numpy()


def train_unet(model: nn.Module, train_loader: DataLoader, val_loader: DataLoader,
               epochs: int) -> tuple[dict[str, list[float]], float]:
    """Adam on BCE + Dice; keeps the weights of the epoch with the best validation Dice.
    Returns the history (train_loss, val_dice per epoch) and the best validation Dice.
    """
    device = next(model.parameters()).device
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    history: dict[str, list[float]] = {"train_loss": [], "val_dice": []}
    best_dice, best_state = -1.0, copy.deepcopy(model.state_dict())
    for _ in range(epochs):
        model.train()
        running = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            optimizer.step()
            running += loss.item() * len(x)
        val_dice = float(evaluate(model, val_loader).mean())
        history["train_loss"].append(running / len(train_loader.dataset))
        history["val_dice"].append(val_dice)
        if val_dice > best_dice:
            best_dice, best_state = val_dice, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return history, best_dice


def save_trained(model: nn.Module, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)
    return path


def load_trained(path: Path = MODEL_FILE, device: str = "cpu") -> UNet:
    if not path.is_file():
        raise ValueError("No trained U-Net found. Run 'Train U-Net (trays)' first.")
    model = UNet()
    # weights_only: only tensors are unpickled, never arbitrary objects
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return model.to(device).eval()


@torch.no_grad()
def segment(model: nn.Module, image: Image.Image, threshold: float = DEFAULT_THRESHOLD) -> np.ndarray:
    """(height, width) 0/1 food mask of the image: predicted at H x W, then resized back with NEAREST."""
    model.eval()
    device = next(model.parameters()).device
    small = np.array(image.convert("RGB").resize((W, H), Image.BILINEAR))
    x = torch.from_numpy(small).permute(2, 0, 1).float().div(255).unsqueeze(0).to(device)
    mask = (torch.sigmoid(model(x)) > threshold)[0, 0].cpu().numpy().astype(np.uint8)
    return np.array(Image.fromarray(mask).resize(image.size, Image.NEAREST))


def ground_truth_for(image_path: Path | None) -> Path | None:
    """XTest/7001a02.jpg -> yTest/7001a02.png (and XTrain -> yTrain), if that mask exists."""
    if image_path is None or image_path.parent.name not in MASK_FOLDERS:
        return None
    mask_path = image_path.parent.parent / MASK_FOLDERS[image_path.parent.name] / f"{image_path.stem}.png"
    return mask_path if mask_path.is_file() else None


def mask_dice(pred: np.ndarray, target: np.ndarray) -> float:
    """Dice of two (H, W) 0/1 masks."""
    return float(dice_coef(torch.from_numpy(pred).float()[None, None], torch.from_numpy(target).float()[None, None]))


def overlay(image: Image.Image, mask: np.ndarray) -> np.ndarray:
    """RGB image in [0, 1] with the food pixels blended with FOOD_COLOR."""
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255
    blended = rgb.copy()
    blended[mask == 1] = (1 - OVERLAY_ALPHA) * rgb[mask == 1] + OVERLAY_ALPHA * np.array(FOOD_COLOR)
    return blended


def plot_segmentation(image: Image.Image, mask: np.ndarray, ground_truth: np.ndarray | None = None) -> plt.Figure:
    """Original | (ground truth) | predicted mask | overlay, as in the Set 11.1 slide."""
    panels = [("Original Image", np.asarray(image.convert("RGB")), None)]
    if ground_truth is not None:
        panels.append(("Ground truth (food)", ground_truth, "gray"))
    title = "Segmentation Mask" if ground_truth is None else f"Segmentation Mask (Dice = {mask_dice(mask, ground_truth):.2f})"
    panels += [(title, mask, "gray"), ("Overlayed Mask", overlay(image, mask), None)]
    figure, axes = plt.subplots(1, len(panels), figsize=(4.5 * len(panels), 3.4))
    for axis, (name, data, cmap) in zip(axes, panels):
        axis.imshow(data, cmap=cmap, vmin=0 if cmap else None, vmax=1 if cmap else None, interpolation="nearest")
        axis.set_title(name, fontsize=10)
    figure.tight_layout()
    return figure


def plot_history(history: dict[str, list[float]]) -> plt.Figure:
    """Training loss and validation Dice per epoch."""
    epochs = np.arange(1, len(history["train_loss"]) + 1)
    figure, (loss_axis, dice_axis) = plt.subplots(1, 2, figsize=(10, 3.5))
    loss_axis.plot(epochs, history["train_loss"], marker="o")
    loss_axis.set_title("Training loss (BCE + Dice)")
    dice_axis.plot(epochs, history["val_dice"], marker="o")
    dice_axis.set_title("Validation Dice")
    for axis in (loss_axis, dice_axis):
        axis.set_xlabel("epoch")
    figure.tight_layout()
    return figure


# ---------- Dialogs ----------

class TrainUnetDialog(simpledialog.Dialog):
    def __init__(self, parent: tk.Misc) -> None:
        self.epochs: int | None = None
        super().__init__(parent, "Train U-Net")

    def body(self, master: tk.Frame) -> tk.Widget:
        frame = ttk.LabelFrame(master, text="Parameters", padding=8)
        frame.pack(fill="x", padx=8, pady=8)
        self.epochs_value = tk.StringVar(master, value=str(DEFAULT_EPOCHS))
        ttk.Label(frame, text="Epochs:").grid(row=0, column=0, sticky="w", pady=2)
        first = ttk.Spinbox(frame, from_=1, to=200, increment=5, textvariable=self.epochs_value, width=8)
        first.grid(row=0, column=1, padx=(6, 0), pady=2)
        return first

    def validate(self) -> bool:
        try:
            epochs = int(self.epochs_value.get())
        except ValueError:
            epochs = 0
        if epochs < 1:
            messagebox.showwarning(self.title(), "Epochs must be a whole number >= 1.", parent=self)
            return False
        self.epochs = epochs
        return True


class ThresholdDialog(simpledialog.Dialog):
    def __init__(self, parent: tk.Misc) -> None:
        self.threshold: float | None = None
        super().__init__(parent, "Segment image (U-Net)")

    def body(self, master: tk.Frame) -> tk.Widget:
        frame = ttk.LabelFrame(master, text="Parameters", padding=8)
        frame.pack(fill="x", padx=8, pady=8)
        self.threshold_value = tk.StringVar(master, value=str(DEFAULT_THRESHOLD))
        ttk.Label(frame, text="Food probability threshold (0-1):").grid(row=0, column=0, sticky="w", pady=2)
        first = ttk.Spinbox(frame, from_=0.0, to=1.0, increment=0.05, textvariable=self.threshold_value, width=8)
        first.grid(row=0, column=1, padx=(6, 0), pady=2)
        return first

    def validate(self) -> bool:
        try:
            threshold = float(self.threshold_value.get())
            valid = 0.0 < threshold < 1.0
        except ValueError:
            valid = False
        if not valid:
            messagebox.showwarning(self.title(), "The threshold must be a number in (0, 1).", parent=self)
            return False
        self.threshold = threshold
        return True


def _ask_dataset_folder(parent: tk.Misc) -> Path | None:
    """Yes -> datasets/TrayDataset, No -> any folder with XTrain, yTrain, XTest and yTest."""
    use_trays = messagebox.askyesnocancel(
        "Train U-Net",
        f"Use the tray dataset in '{DATASET_DIR.relative_to(PROJECT_ROOT)}'?\n"
        "(No = choose your own folder with XTrain, yTrain, XTest and yTest)",
        parent=parent,
    )
    if use_trays is None:
        return None
    if use_trays:
        return DATASET_DIR
    folder = filedialog.askdirectory(title="Dataset folder (XTrain, yTrain, XTest, yTest)", parent=parent, mustexist=True)
    return Path(folder) if folder else None


def _ask_epochs(parent: tk.Misc) -> int | None:
    return TrainUnetDialog(parent).epochs


def _ask_threshold(parent: tk.Misc) -> float | None:
    return ThresholdDialog(parent).threshold


# ---------- Tools ----------

class UnetTrainingTool(ForensicsTool):
    tool_id = "unet_training"
    title = "Train U-Net (trays)"
    category = "Segmentation"
    description = (
        "Train a small U-Net from scratch to find the food on meal tray images (TrayDataset), keeping the "
        "epoch with the best validation Dice, and save it to models/unet_tray.pt."
    )
    requires_image = False

    def run(self, parent: tk.Misc, document: ImageDocument) -> ToolResult | None:
        dataset_dir = _ask_dataset_folder(parent)
        if dataset_dir is None:
            return None
        epochs = _ask_epochs(parent)
        if epochs is None:
            return None

        # Loading the dataset + training block the window for minutes: show a busy cursor meanwhile
        window = parent.winfo_toplevel()
        window.configure(cursor="watch")
        window.update_idletasks()
        try:
            random.seed(SEED)
            torch.manual_seed(SEED)
            train_loader, val_loader, test_loader = build_loaders(dataset_dir)
            device = training_device()
            model = UNet().to(device)
            history, best_dice = train_unet(model, train_loader, val_loader, epochs)
            test_dice = evaluate(model, test_loader)
            model_file = save_trained(model, MODEL_FILE)
        finally:
            window.configure(cursor="")

        figure = plot_history(history)
        image = figure_to_image(figure)
        plt.close(figure)
        return ToolResult(
            image=image,
            message=f"Trained the U-Net for {epochs} epoch(s): Dice = {test_dice.mean():.3f} on the test set. "
            f"Saved to {model_file.name}.",
            details={
                "Operation": "Train U-Net",
                "Dataset": str(dataset_dir),
                "Task": f"food (class >= {FIRST_FOOD}) vs. not food",
                "Input size (h x w)": f"{H} x {W}",
                "Parameters": f"{sum(p.numel() for p in model.parameters()):,}",
                "Train / val / test images": f"{len(train_loader.dataset)} / {len(val_loader.dataset)} / "
                f"{len(test_loader.dataset)}",
                "Epochs": str(epochs),
                "Device": device,
                "Final training loss": f"{history['train_loss'][-1]:.3f}",
                "Best validation Dice": f"{best_dice:.3f}",
                # XTest has only 8 images: the standard deviation shows how noisy this number is
                "Test Dice": f"{test_dice.mean():.3f} ± {test_dice.std():.3f} (n = {len(test_dice)})",
                "Model file": str(model_file),
            },
        )


class UnetSegmentationTool(ForensicsTool):
    tool_id = "unet_segmentation"
    title = "Segment food (U-Net)"
    category = "Segmentation"
    description = (
        "Segment the food of the current tray image with the U-Net trained by 'Train U-Net (trays)'. "
        "Open an image from TrayDataset/XTest to compare with its ground truth mask and get its Dice."
    )

    def run(self, parent: tk.Misc, document: ImageDocument) -> ToolResult | None:
        threshold = _ask_threshold(parent)
        if threshold is None:
            return None

        assert document.current is not None
        # Loading the model blocks the window: show a busy cursor meanwhile
        window = parent.winfo_toplevel()
        window.configure(cursor="watch")
        window.update_idletasks()
        try:
            model = load_trained(MODEL_FILE, training_device())
            mask = segment(model, document.current, threshold)
        finally:
            window.configure(cursor="")

        mask_file = ground_truth_for(document.path)
        ground_truth = None
        if mask_file is not None:
            ground_truth = food_mask(np.array(Image.fromarray(read_mask(mask_file)).resize(document.current.size,
                                                                                          Image.NEAREST)))
        figure = plot_segmentation(document.current, mask, ground_truth)
        image = figure_to_image(figure)
        plt.close(figure)

        width, height = document.current.size
        details = {
            "Operation": "Segment food (U-Net)",
            "Model": MODEL_FILE.name,
            "Image size (w x h)": f"{width} x {height}",
            "Threshold": f"{threshold:g}",
            "Food pixels": f"{mask.mean():.1%}",
            "Ground truth file": str(mask_file) if mask_file else "not found",
        }
        if ground_truth is not None:
            dice = mask_dice(mask, ground_truth)
            details["Ground truth food pixels"] = f"{ground_truth.mean():.1%}"
            details["Dice"] = f"{dice:.3f}"
            message = f"Food covers {mask.mean():.1%} of the image; Dice with the ground truth = {dice:.2f}."
        else:
            message = (
                f"Food covers {mask.mean():.1%} of the image. No ground truth found: open the image from "
                "TrayDataset/XTest (or XTrain) to compare with its mask."
            )
        return ToolResult(image=image, message=message, details=details)
