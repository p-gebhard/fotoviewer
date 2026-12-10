import argparse

from fotoviewer.core.config import Settings
from fotoviewer.core.device import torch_device
from fotoviewer.services.face_check import FaceChecker
from fotoviewer.services.face_recognition import FaceAnalyzer
from fotoviewer.services.image_processor import ImageProcessor
from fotoviewer.services.indexing.face_indexer import FaceIndexer


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build the face index used to recognize people (only new/modified photos). Detection and "
        "recognition run on the CPU; the check whether a face is human uses SigLIP2 (GPU if available)."
    )
    parser.add_argument("--full", action="store_true", help="rebuild the index from scratch")
    args = parser.parse_args()

    settings = Settings()
    checker = FaceChecker(ImageProcessor(settings.embedding_model_name, torch_device(settings)))
    FaceIndexer(FaceAnalyzer(settings.model_dir, face_checker=checker)).index_folder(
        settings.images_path, settings.index_dir, full=args.full, include_hidden=settings.include_hidden
    )


if __name__ == "__main__":
    main()
