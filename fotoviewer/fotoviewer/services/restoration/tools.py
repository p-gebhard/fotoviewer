"""Catalog of the AI restoration tools and download of their weights.

Weights are downloaded on first use from the authors' releases (or Hugging Face) and
verified against pinned SHA256 checksums.
"""

import hashlib
import os
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

# Upscaling is refused when the result would exceed this size.
MAX_OUTPUT_MEGAPIXELS = 100

ProgressCallback = Callable[[str, int, int], None]


@dataclass(frozen=True)
class WeightFile:
    filename: str
    url: str
    sha256: str


@dataclass(frozen=True)
class RestorationTool:
    key: str
    filename: str
    url: str
    sha256: str
    size_mb: int
    license: str
    # "tiled": the model runs on overlapping tiles of the full-resolution photo.
    # "global": the model needs the whole image (global illumination estimate); it runs on a
    #   downscaled copy and the correction is transferred to full resolution via a guided filter.
    # "faces": restores detected faces (needs a face detector as extra weights).
    # "inpaint": fills a user-painted mask (object removal).
    mode: Literal["tiled", "global", "faces", "inpaint"] = "tiled"
    scale: int = 1
    # Additional files the tool needs (e.g. the face detector).
    extra_weights: tuple[WeightFile, ...] = ()


# Face detector (OpenCV model zoo, MIT) — used by face restoration and face recognition.
YUNET_WEIGHTS = WeightFile(
    filename="face_detection_yunet_2023mar.onnx",
    url="https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    sha256="8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
)
# Face recognition embeddings (OpenCV model zoo, Apache-2.0).
SFACE_WEIGHTS = WeightFile(
    filename="face_recognition_sface_2021dec.onnx",
    url="https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
    sha256="0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
)


TOOLS: dict[str, RestorationTool] = {
    tool.key: tool
    for tool in [
        RestorationTool(
            key="denoise",
            filename="scunet_color_real_psnr.pth",
            url="https://github.com/cszn/KAIR/releases/download/v1.0/scunet_color_real_psnr.pth",
            sha256="fa78899ba2caec9d235a900e91d96c689da71c42029230c2028b00f09f809c2e",
            size_mb=72,
            license="Apache-2.0 (SCUNet)",
        ),
        RestorationTool(
            key="deblur",
            filename="NAFNet-GoPro-width64.pth",
            url="https://huggingface.co/nyanko7/nafnet-models/resolve/main/NAFNet-GoPro-width64.pth",
            sha256="329d3ab4077b8d6b7ff61de376e483714667960bf85be027bf4335cda701196f",
            size_mb=272,
            license="MIT (NAFNet)",
        ),
        RestorationTool(
            key="jpeg_artifacts",
            filename="fbcnn_color.pth",
            url="https://github.com/jiaxi-jiang/FBCNN/releases/download/v1.0/fbcnn_color.pth",
            sha256="8b0e4ef23d59cf7ac934a342cb31a17619e4fa4a0b3374a9d78c5174312387e8",
            size_mb=288,
            license="Apache-2.0 (FBCNN)",
        ),
        RestorationTool(
            key="low_light",
            filename="Retinexformer_LOL_v2_real.pth",
            url="https://huggingface.co/CaiYuanhao/Retinexformer/resolve/main/LOL_v2_real.pth",
            sha256="539bd16c4da6179e45616329f249c4672951b1045193428e1d042c50d4b65a0b",
            size_mb=7,
            license="MIT (Retinexformer)",
            mode="global",
        ),
        RestorationTool(
            key="retouch",
            filename="Retinexformer_FiveK.pth",
            url="https://huggingface.co/CaiYuanhao/Retinexformer/resolve/main/FiveK.pth",
            sha256="800f6a9281fe8d95daca3108f2b826d5a2adead09031e0e998d30a615286d9c1",
            size_mb=7,
            license="MIT (Retinexformer)",
            mode="global",
        ),
        RestorationTool(
            key="upscale_2x",
            filename="RealESRGAN_x2plus.pth",
            url="https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth",
            sha256="49fafd45f8fd7aa8d31ab2a22d14d91b536c34494a5cfe31eb5d89c2fa266abb",
            size_mb=67,
            license="BSD-3-Clause (Real-ESRGAN)",
            scale=2,
        ),
        RestorationTool(
            key="upscale_4x",
            filename="RealESRGAN_x4plus.pth",
            url="https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
            sha256="4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1",
            size_mb=67,
            license="BSD-3-Clause (Real-ESRGAN)",
            scale=4,
        ),
        RestorationTool(
            key="faces",
            filename="GFPGANv1.4.pth",
            url="https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth",
            sha256="e2cd4703ab14f4d01fd1383a8a8b266f9a5833dacee8e6a79d3bf21a1b6be5ad",
            size_mb=349,
            license="Apache-2.0 (GFPGAN), MIT (YuNet)",
            mode="faces",
            extra_weights=(YUNET_WEIGHTS,),
        ),
        RestorationTool(
            key="inpaint",
            filename="big-lama.pt",
            url="https://github.com/Sanster/models/releases/download/add_big_lama/big-lama.pt",
            sha256="344c77bbcb158f17dd143070d1e789f38a66c04202311ae3a258ef66667a9ea9",
            size_mb=206,
            license="Apache-2.0 (LaMa)",
            mode="inpaint",
        ),
    ]
}


class OutputTooLargeError(ValueError):
    pass


def download_weights(
    tool: RestorationTool | WeightFile, target: Path, on_progress: ProgressCallback | None = None
) -> None:
    """Downloads a weights file to target, verifying the SHA256 checksum."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f".{target.name}.{os.getpid()}.part")
    digest = hashlib.sha256()
    try:
        request = urllib.request.Request(tool.url, headers={"User-Agent": "fotoviewer"})
        with urllib.request.urlopen(request, timeout=60) as response, open(tmp_path, "wb") as out:
            total = int(response.headers.get("Content-Length") or 0)
            done = 0
            while chunk := response.read(1 << 20):
                out.write(chunk)
                digest.update(chunk)
                done += len(chunk)
                if on_progress:
                    on_progress("downloading", done, total)
        if digest.hexdigest() != tool.sha256:
            raise ValueError(f"Checksum mismatch for {tool.filename}")
        os.replace(tmp_path, target)
    finally:
        tmp_path.unlink(missing_ok=True)
