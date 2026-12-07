import argparse

from fotoviewer.core.config import Settings
from fotoviewer.services.face_recognition import FaceAnalyzer
from fotoviewer.services.indexing.face_indexer import FaceIndexer


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build the face index used to recognize people (only new/modified photos; runs on the CPU)."
    )
    parser.add_argument("--full", action="store_true", help="rebuild the index from scratch")
    args = parser.parse_args()

    settings = Settings()
    FaceIndexer(FaceAnalyzer(settings.model_dir)).index_folder(
        settings.images_path, settings.index_dir, full=args.full, include_hidden=settings.include_hidden
    )


if __name__ == "__main__":
    main()
