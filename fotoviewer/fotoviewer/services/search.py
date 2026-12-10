"""Text search over the search index, optionally restricted to a set of photos (used by
the combined search on /filter: filter first, then rank by the text)."""

from pathlib import Path

from fotoviewer.services.image_processor import ImageProcessor
from fotoviewer.services.indexing.index import Index
from fotoviewer.services.indexing.indexer import IMAGE_COLLECTION
from fotoviewer.services.similarity import cosine_scores

TEXT_SEARCH_RESULT_LIMIT = 100
# Added to the score of photos in a folder whose name contains a word of the query
# ("Urlaub" finds the photos in "2019 Urlaub Italien" even if they look like anything).
FOLDER_MATCH_BONUS = 0.1


def _folder_name_boost(query: str, file: str) -> float:
    tokens = [token.lower() for token in query.split() if len(token) >= 2]
    if not tokens:
        return 0.0
    folder_segments = [part.lower() for part in Path(file).parent.parts]
    if any(token in segment for token in tokens for segment in folder_segments):
        return FOLDER_MATCH_BONUS
    return 0.0


def rank_by_text(
    image_processor: ImageProcessor,
    image_index: Index,
    query: str,
    files: list[str] | None = None,
    limit: int | None = TEXT_SEARCH_RESULT_LIMIT,
) -> list[dict]:
    """[{"file", "score"}] of the indexed photos (or only those in files), best match to
    the query first, at most limit."""
    if not image_index.exists(IMAGE_COLLECTION) or image_index.num_features(IMAGE_COLLECTION) == 0:
        return []
    all_files = [str(f) for f in image_index.files(IMAGE_COLLECTION)]
    features = image_index.features(IMAGE_COLLECTION)
    if files is not None:
        wanted = set(files)
        rows = [i for i, f in enumerate(all_files) if f in wanted]
        if not rows:
            return []
        all_files = [all_files[i] for i in rows]
        features = features[rows]

    scores = cosine_scores(features, image_processor.compute_text_features(query))[:, 0].astype(float)
    results = [
        {"file": file, "score": min(1.0, score + _folder_name_boost(query, file))}
        for file, score in zip(all_files, scores, strict=True)
    ]
    results.sort(key=lambda result: result["score"], reverse=True)
    return results[:limit] if limit is not None else results
