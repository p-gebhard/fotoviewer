from typing import Any

import numpy as np
import torch
from torch.nn.functional import normalize
from transformers import SiglipModel, SiglipProcessor


class ImageProcessor:
    def __init__(self, model_name: str = "google/siglip2-base-patch16-224", device: str = "cpu") -> None:
        self.model_name = model_name
        self.device = device
        self._model = SiglipModel.from_pretrained(model_name)
        self._model.to(device)
        self._model.eval()
        self._processor = SiglipProcessor.from_pretrained(model_name)

    def _to_device(self, inputs) -> dict:
        return {key: value.to(self.device) for key, value in inputs.items()}

    def compute_image_features(self, image: Any) -> np.ndarray:
        inputs = self._to_device(self._processor(images=image, return_tensors="pt"))
        with torch.inference_mode():
            image_embeds = self._model.get_image_features(**inputs).pooler_output
        return normalize(image_embeds).cpu().numpy()

    def match_probabilities(self, image_features: np.ndarray, text_features: np.ndarray) -> np.ndarray:
        """Probability (N images x M texts) that a text describes an image, computed the way
        SigLIP was trained: an independent sigmoid per pair (not a softmax over the texts),
        so an image can match several texts or none."""
        scale = float(self._model.logit_scale.detach().exp())
        bias = float(self._model.logit_bias.detach())
        logits = np.asarray(image_features, dtype=np.float32) @ np.asarray(text_features, dtype=np.float32).T
        return 1.0 / (1.0 + np.exp(-(logits * scale + bias)))

    def compute_text_features(self, text: str) -> np.ndarray:
        # SigLIP was trained on text padded to a fixed length; dynamic padding
        # (padding=True) produces poorly aligned embeddings.
        inputs = self._to_device(self._processor(text=text, return_tensors="pt", padding="max_length"))
        with torch.inference_mode():
            text_embeds = self._model.get_text_features(**inputs).pooler_output
        return normalize(text_embeds).cpu().numpy()
