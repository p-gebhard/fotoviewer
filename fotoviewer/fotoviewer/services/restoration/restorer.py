"""Running a restoration tool on a photo: downloading missing weights, loading the model
onto the GPU only for the duration of one job (so it does not permanently compete with
the search and detection models for GPU memory), falling back to smaller tiles and
finally the CPU on out-of-memory, and the background job that stores the result as an
intermediate image.
"""

import threading
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from fotoviewer.services.faces import FaceDetector, NoFacesFoundError, yunet_detector
from fotoviewer.services.gpu import exclusive_gpu
from fotoviewer.services.inpainting import EmptyMaskError
from fotoviewer.services.restoration.inference import (
    GLOBAL_MAX_SIDE,
    LoadedModel,
    from_uint8_image,
    is_out_of_memory,
    load_spandrel_model,
    run_faces,
    run_global,
    run_inpaint,
    run_tiled,
    to_uint8_image,
)
from fotoviewer.services.restoration.tools import (
    MAX_OUTPUT_MEGAPIXELS,
    TOOLS,
    OutputTooLargeError,
    ProgressCallback,
    RestorationTool,
    WeightFile,
    download_weights,
)


class Restorer:
    """Runs RestorationTools on images; weights are cached in model_dir."""

    def __init__(
        self,
        device: str,
        model_dir: str,
        loader: Callable[[Path, str], LoadedModel] = load_spandrel_model,
        downloader: Callable[[RestorationTool | WeightFile, Path, ProgressCallback | None], None] = download_weights,
        tools: dict[str, RestorationTool] = TOOLS,
        face_detector_factory: Callable[[Path], FaceDetector] = yunet_detector,
    ) -> None:
        self.device = device
        self.model_dir = Path(model_dir)
        self.tools = tools
        self._loader = loader
        self._downloader = downloader
        self._face_detector_factory = face_detector_factory

    def weights_path(self, weights: RestorationTool | WeightFile) -> Path:
        return self.model_dir / weights.filename

    def is_downloaded(self, tool: RestorationTool) -> bool:
        return all(self.weights_path(w).is_file() for w in (tool, *tool.extra_weights))

    def tool_overview(self) -> list[dict]:
        return [
            {"key": t.key, "size_mb": t.size_mb, "scale": t.scale, "mode": t.mode, "downloaded": self.is_downloaded(t)}
            for t in self.tools.values()
        ]

    def check_output_size(self, tool: RestorationTool, width: int, height: int) -> None:
        if width * height * tool.scale**2 > MAX_OUTPUT_MEGAPIXELS * 1_000_000:
            raise OutputTooLargeError(tool.key)

    def run(
        self,
        tool_key: str,
        image: Image.Image,
        on_progress: ProgressCallback | None = None,
        mask: np.ndarray | None = None,
        strength: float = 1.0,
    ) -> Image.Image:
        """Applies a tool. mask ((H, W) bool, True = remove) is required for "inpaint";
        strength (0..1) blends restored faces with the originals for "faces"."""
        tool = self.tools[tool_key]
        self.check_output_size(tool, image.width, image.height)
        if tool.mode == "inpaint" and (mask is None or mask.shape != (image.height, image.width)):
            raise ValueError("inpaint needs a mask of the image size")

        for weights in (tool, *tool.extra_weights):
            if not self.weights_path(weights).is_file():
                self._downloader(weights, self.weights_path(weights), on_progress)

        if on_progress:
            on_progress("loading", 0, 0)
        rgb = np.array(image.convert("RGB"), dtype=np.uint8)
        detector = (
            self._face_detector_factory(self.weights_path(tool.extra_weights[0])) if tool.mode == "faces" else None
        )

        # Try the configured device (with shrinking tiles for tiled models), finally the CPU.
        if self.device == "cpu":
            attempts = [("cpu", 512)]
        elif tool.mode in ("tiled", "global"):
            attempts = [(self.device, 512), (self.device, 256), (self.device, 128), ("cpu", 512)]
        else:
            attempts = [(self.device, 512), ("cpu", 512)]

        last_error: BaseException | None = None
        for device, tile in attempts:
            model = None
            try:
                model = self._loader(self.weights_path(tool), device)
                if tool.mode == "faces":
                    out = run_faces(model, rgb, device, detector, strength, on_progress)
                elif tool.mode == "inpaint":
                    out = run_inpaint(model, rgb, mask, device, on_progress)
                elif tool.mode == "global":
                    out = to_uint8_image(
                        run_global(
                            model, from_uint8_image(rgb, "cpu"), device, GLOBAL_MAX_SIDE * tile // 512, on_progress
                        )
                    )
                else:
                    out = to_uint8_image(
                        run_tiled(model, from_uint8_image(rgb, "cpu"), device, tile, on_progress=on_progress)
                    )
                break
            except (torch.OutOfMemoryError, RuntimeError) as e:
                if not is_out_of_memory(e):
                    raise
                last_error = e
            finally:
                if model is not None:
                    model.release()
                del model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        else:
            raise last_error  # type: ignore[misc]

        return Image.fromarray(out, "RGB")


def run_restoration_job(
    restorer: Restorer,
    working_images,
    source_path: Path,
    relative_path: str,
    tool_key: str,
    previous_steps: list[str],
    status: dict,
    mask: Image.Image | None = None,
    strength: float = 1.0,
    gpu_lock: threading.Lock | None = None,
) -> None:
    """Background job: runs one tool on source_path (the original or an earlier
    intermediate result) and stores the output as a new intermediate image. Progress,
    result and errors are reported via status; known user-facing problems additionally
    set status["error_key"] ("no_faces", "empty_mask")."""

    def on_progress(phase: str, done: int, total: int) -> None:
        status["phase"] = phase
        status["progress"] = {"done": done, "total": total}

    try:
        with Image.open(source_path) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
        mask_array = None
        if mask is not None:
            # The mask was painted on a (possibly downscaled) preview; scale it to the photo.
            mask_array = np.array(mask.convert("L").resize(image.size, Image.Resampling.BILINEAR)) > 64
        with exclusive_gpu(gpu_lock, status):
            result = restorer.run(tool_key, image, on_progress, mask=mask_array, strength=strength)
        status["phase"] = "storing"
        status.pop("progress", None)
        status["result"] = working_images.create(relative_path, [*previous_steps, tool_key], result)
        status["phase"] = "done"
    except NoFacesFoundError:
        status.update(error="no faces found", error_key="no_faces", phase="error")
    except EmptyMaskError:
        status.update(error="empty mask", error_key="empty_mask", phase="error")
    except Exception as e:
        status["error"] = str(e)
        status["phase"] = "error"
    finally:
        status["running"] = False
