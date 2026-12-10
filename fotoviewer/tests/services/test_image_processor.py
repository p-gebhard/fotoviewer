from unittest.mock import MagicMock

import numpy as np
import torch

from fotoviewer.services.image_processor import ImageProcessor


class FakeOutput:
    def __init__(self, tensor):
        self.pooler_output = tensor


def make_processor(monkeypatch, model, processor):
    monkeypatch.setattr(
        "fotoviewer.services.image_processor.SiglipModel.from_pretrained",
        lambda name: model,
    )
    monkeypatch.setattr(
        "fotoviewer.services.image_processor.SiglipProcessor.from_pretrained",
        lambda name: processor,
    )
    return ImageProcessor()


def test_compute_image_features_returns_normalized_numpy_array(monkeypatch):
    model = MagicMock()
    model.get_image_features.return_value = FakeOutput(torch.tensor([[3.0, 4.0]]))
    processor = MagicMock(return_value={"pixel_values": torch.zeros(1, 3, 2, 2)})

    ip = make_processor(monkeypatch, model, processor)
    result = ip.compute_image_features(object())

    assert isinstance(result, np.ndarray)
    assert result.shape == (1, 2)
    assert np.allclose(np.linalg.norm(result, axis=1), 1.0)
    model.get_image_features.assert_called_once()


def test_compute_text_features_returns_normalized_numpy_array(monkeypatch):
    model = MagicMock()
    model.get_text_features.return_value = FakeOutput(torch.tensor([[1.0, 0.0, 0.0]]))
    processor = MagicMock(return_value={"input_ids": torch.zeros(1, 3, dtype=torch.long)})

    ip = make_processor(monkeypatch, model, processor)
    result = ip.compute_text_features("a camel")

    assert isinstance(result, np.ndarray)
    assert np.allclose(result, [[1.0, 0.0, 0.0]])
    processor.assert_called_once_with(text="a camel", return_tensors="pt", padding="max_length")
    model.get_text_features.assert_called_once()


def test_model_and_inputs_are_moved_to_the_device(monkeypatch):
    model = MagicMock()
    model.get_image_features.return_value = FakeOutput(torch.tensor([[3.0, 4.0]]))
    pixel_values = MagicMock()
    pixel_values.to.return_value = torch.zeros(1, 3, 2, 2)
    processor = MagicMock(return_value={"pixel_values": pixel_values})
    monkeypatch.setattr("fotoviewer.services.image_processor.SiglipModel.from_pretrained", lambda name: model)
    monkeypatch.setattr("fotoviewer.services.image_processor.SiglipProcessor.from_pretrained", lambda name: processor)

    ImageProcessor(device="cuda:7").compute_image_features(object())

    model.to.assert_called_once_with("cuda:7")
    model.eval.assert_called_once()
    pixel_values.to.assert_called_once_with("cuda:7")


def test_match_probabilities_use_siglip_scale_and_bias(monkeypatch):
    model = MagicMock()
    model.logit_scale = torch.tensor(np.log(10.0))
    model.logit_bias = torch.tensor(-5.0)
    monkeypatch.setattr("fotoviewer.services.image_processor.SiglipModel.from_pretrained", lambda name: model)
    monkeypatch.setattr("fotoviewer.services.image_processor.SiglipProcessor.from_pretrained", lambda name: MagicMock())

    probabilities = ImageProcessor().match_probabilities(np.array([[1.0, 0.0], [0.5, 0.0]]), np.array([[1.0, 0.0]]))

    # sigmoid(cos * 10 - 5): cos 1.0 -> sigmoid(5), cos 0.5 -> sigmoid(0) = 0.5
    assert probabilities.shape == (2, 1)
    assert np.allclose(probabilities[:, 0], [1 / (1 + np.exp(-5)), 0.5])
