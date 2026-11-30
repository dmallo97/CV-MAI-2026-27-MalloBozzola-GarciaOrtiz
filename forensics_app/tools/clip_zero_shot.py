"""Zero-shot classification with CLIP (Set 10.1): the classes are just sentences, nothing is trained."""
from __future__ import annotations

import tkinter as tk
from tkinter import messagebox, simpledialog, ttk
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from forensics_app.core import ImageDocument
from .base import ForensicsTool, ToolResult
from .bow_classification import figure_to_image
from .yolo_detection import PROJECT_ROOT
from .yolo_training import training_device

if TYPE_CHECKING:  # transformers is imported lazily, as Ultralytics in yolo_detection
    import torch
    from transformers import CLIPModel, CLIPProcessor

# ViT-B/32 is the small one (~600 MB); ViT-L/14 is bigger, slower and better (~1.7 GB)
CLIP_MODELS = ("openai/clip-vit-base-patch32", "openai/clip-vit-large-patch14")
CACHE_DIR = PROJECT_ROOT / "models" / "clip"  # Hugging Face downloads the weights here the first time
DEFAULT_TEMPLATE = "a photo of a {}."
DEFAULT_LABELS = ("cat", "dog", "tiger", "rabbit", "fox", "owl")
BAR_COLOR = "#3b6ea8"


# ---------- Pure functions ----------

def load_clip(name: str = CLIP_MODELS[0], device: str = "cpu") -> tuple[CLIPModel, CLIPProcessor]:
    from transformers import CLIPModel, CLIPProcessor

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    model = CLIPModel.from_pretrained(name, cache_dir=str(CACHE_DIR)).to(device).eval()
    return model, CLIPProcessor.from_pretrained(name, cache_dir=str(CACHE_DIR))


def parse_labels(text: str) -> list[str]:
    """One class per line, without empty lines or repeated classes (keeping the first order)."""
    labels = [line.strip() for line in text.splitlines()]
    return list(dict.fromkeys(label for label in labels if label))


def build_prompts(labels: list[str], template: str) -> list[str]:
    """'a photo of a {}.' + 'cat' -> 'a photo of a cat.'"""
    if template.count("{}") != 1:
        raise ValueError("The template must contain '{}' exactly once, where the class goes.")
    return [template.format(label) for label in labels]


def _as_tensor(output: torch.Tensor | object) -> torch.Tensor:
    """transformers >= 5 returns an output object with the projected embedding in pooler_output."""
    import torch

    return output if torch.is_tensor(output) else output.pooler_output


def zero_shot(model: CLIPModel, processor: CLIPProcessor, image: Image.Image, labels: list[str],
              template: str = DEFAULT_TEMPLATE) -> np.ndarray:
    """Probability of each label: softmax over the scaled cosine similarity of the image and every prompt."""
    import torch
    import torch.nn.functional as F

    device = next(model.parameters()).device
    with torch.no_grad():
        image_inputs = processor(images=[image.convert("RGB")], return_tensors="pt").to(device)
        text_inputs = processor(text=build_prompts(labels, template), return_tensors="pt", padding=True).to(device)
        image_embedding = F.normalize(_as_tensor(model.get_image_features(**image_inputs)), dim=-1)  # (1, D)
        text_embeddings = F.normalize(_as_tensor(model.get_text_features(**text_inputs)), dim=-1)  # (C, D)
        logits = model.logit_scale.exp() * image_embedding @ text_embeddings.T  # (1, C)
        return logits.softmax(dim=-1)[0].cpu().numpy()


def plot_zero_shot(image: Image.Image, labels: list[str], probabilities: np.ndarray, template: str) -> plt.Figure:
    """Image | horizontal bars with the probability of each label, most probable on top (as in the slide)."""
    order = np.argsort(probabilities)
    figure, (image_axis, bar_axis) = plt.subplots(
        1, 2, figsize=(10, max(3.2, 0.45 * len(labels))), gridspec_kw={"width_ratios": [1, 1.4]}
    )
    image_axis.imshow(image.convert("RGB"))
    image_axis.axis("off")
    bar_axis.barh(np.array(labels)[order], probabilities[order], color=BAR_COLOR)
    bar_axis.set_xlim(0, 1)
    bar_axis.set_xlabel("probability")
    bar_axis.set_title(f'template: "{template}"')
    for row, value in enumerate(probabilities[order]):
        bar_axis.text(min(value + 0.02, 0.9), row, f"{value:.2f}", va="center")
    figure.tight_layout()
    return figure


# ---------- Dialog ----------

class ClipZeroShotDialog(simpledialog.Dialog):
    def __init__(self, parent: tk.Misc) -> None:
        self.options: tuple[str, str, list[str]] | None = None
        super().__init__(parent, "CLIP zero-shot classification")

    def body(self, master: tk.Frame) -> tk.Widget:
        frame = ttk.LabelFrame(master, text="Parameters", padding=8)
        frame.pack(fill="both", expand=True, padx=8, pady=8)
        self.model_name = tk.StringVar(master, value=CLIP_MODELS[0])
        self.template = tk.StringVar(master, value=DEFAULT_TEMPLATE)

        ttk.Label(frame, text="Model:").grid(row=0, column=0, sticky="w", pady=2)
        ttk.Combobox(frame, values=CLIP_MODELS, textvariable=self.model_name, state="readonly", width=32).grid(
            row=0, column=1, sticky="we", padx=(6, 0), pady=2
        )
        ttk.Label(frame, text="Template ({} = class):").grid(row=1, column=0, sticky="w", pady=2)
        ttk.Entry(frame, textvariable=self.template, width=34).grid(row=1, column=1, sticky="we", padx=(6, 0), pady=2)
        ttk.Label(frame, text="Classes (one per line):").grid(row=2, column=0, sticky="nw", pady=2)
        self.labels = tk.Text(frame, width=34, height=8)
        self.labels.insert("1.0", "\n".join(DEFAULT_LABELS))
        self.labels.grid(row=2, column=1, sticky="we", padx=(6, 0), pady=2)
        return self.labels

    def validate(self) -> bool:
        labels = parse_labels(self.labels.get("1.0", "end"))
        template = self.template.get().strip()
        if len(labels) < 2:
            messagebox.showwarning(self.title(), "Write at least two classes, one per line.", parent=self)
            return False
        if template.count("{}") != 1:
            messagebox.showwarning(self.title(), "The template must contain '{}' exactly once.", parent=self)
            return False
        self.options = (self.model_name.get(), template, labels)
        return True


def _ask_options(parent: tk.Misc) -> tuple[str, str, list[str]] | None:
    return ClipZeroShotDialog(parent).options


# ---------- Tools ----------

class ClipZeroShotTool(ForensicsTool):
    tool_id = "clip_zero_shot"
    title = "Zero-shot classification (CLIP)"
    category = "Vision transformers"
    description = (
        "Classify the image into any classes you write, without training: CLIP compares the image with "
        "a sentence per class ('a photo of a {}.') and turns the similarities into probabilities."
    )

    def run(self, parent: tk.Misc, document: ImageDocument) -> ToolResult | None:
        options = _ask_options(parent)
        if options is None:
            return None
        model_name, template, labels = options

        assert document.current is not None
        # Loading PyTorch + CLIP (and the first download) block the window: show a busy cursor meanwhile
        window = parent.winfo_toplevel()
        window.configure(cursor="watch")
        window.update_idletasks()
        try:
            model, processor = load_clip(model_name, training_device())
            probabilities = zero_shot(model, processor, document.current, labels, template)
        finally:
            window.configure(cursor="")

        figure = plot_zero_shot(document.current, labels, probabilities, template)
        image = figure_to_image(figure)
        plt.close(figure)
        order = np.argsort(probabilities)[::-1]
        best = labels[order[0]]
        return ToolResult(
            image=image,
            message=f"CLIP says '{best}' with probability {probabilities[order[0]]:.2f} ({len(labels)} classes).",
            details={
                "Operation": "Zero-shot classification (CLIP)",
                "Model": model_name,
                "Template": template,
                "Classes": str(len(labels)),
                **{f"p({labels[index]})": f"{probabilities[index]:.3f}" for index in order},
            },
        )
