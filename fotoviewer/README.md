# Foto Viewer

Local photo library app: semantic text/image search, object detection, recognizing individuals, duplicate cleanup, filtering, import and photo editing (classic adjustments plus AI tools such as denoising, upscaling, face restoration and object removal). All models run entirely locally — there is no cloud API; weights are downloaded once on first use and cached afterwards.

The code is licensed under GPL-3.0-or-later (see `LICENSE`). The pretrained models have their own licenses — all permissive (MIT, Apache-2.0, BSD-3-Clause), with one caveat: GFPGAN (face restoration) was trained on FFHQ, which only allows non-commercial use. Details in [Models](#models) and [AI tools](#ai-tools).

## Setup

Requires [uv](https://docs.astral.sh/uv/). The project requires Python 3.14, the only version it is tested with; `.python-version` pins it (there are no `torch` wheels for newer versions yet) and uv downloads it automatically if needed.

```
git clone <repository-url>
cd fotoviewer/fotoviewer
uv sync
cp .env.example .env   # set FOTOVIEWER_IMAGES_PATH to your photo folder
```

`.env` is loaded automatically on startup (see [fotoviewer/core/config.py](fotoviewer/core/config.py)) and is gitignored — `.env.example` serves as a template listing all available settings. Relative paths in the settings are resolved against the project directory (the one containing `pyproject.toml` and `.env`), not the current working directory.

## First run

1. **Build the search index** — this runs every photo through the embedding model once, which can take a while for large libraries (subsequent runs only process new or modified photos):

   ```
   uv run fotoviewer-create-index
   ```

   Optionally also build the face index used by `/people` (see [People](#people-people)) and the object index used to find individuals on `/search` (see [Search](#search-search)):

   ```
   uv run fotoviewer-index-faces
   uv run fotoviewer-index-detections
   ```

2. **Start the app:**

   ```
   uv run uvicorn fotoviewer.main:app --reload
   ```

   The app is then available at `http://127.0.0.1:8000`.

On the very first start, the model weights (several GB) are downloaded from Hugging Face. The app also starts without an index; the search page then shows a hint, and the index can be built from the app via `/sources` ("Reindex now") instead of the command line.

## Security

By default the app only binds to `127.0.0.1` and has **no authentication** — a deliberate choice for a local single-user tool. Before binding to `0.0.0.0` or exposing it on a network, put an auth layer in front of it (e.g. a reverse proxy with basic auth).

## Pages

Supported photo formats: JPEG, PNG, BMP and HEIC/HEIF (iPhone photos, read via [pillow-heif](https://github.com/bigcat88/pillow_heif)). HEIC photos are shown as JPEG, since most browsers cannot display HEIC; decoding them takes longer than JPEG, so indexing them is slower.

The navigation has four sections — Photos (timeline), Search, People & animals and Folders — plus a menu for managing the library (duplicates, import, indices). On phones the sections move into a tab bar at the bottom. The interface follows the system's light or dark mode; the photo viewer is always dark.

| Route | Content |
|---|---|
| `/` | Start page: redirects to the timeline |
| `/timeline` | Photos by year, month and day of capture, and photos taken on this day in earlier years (see below) |
| `/search` | Search: a text query, filters (person, individual, tag, folder, years, age) and search by an example photo (see below) |
| `/image?path=...` | Photo viewer: the photo on a dark background with a toolbar for faces, object detection (tagging individuals), editing and the original; an info panel (key `i`) with date, people, tags, camera and path. Step to the previous/next photo of the list it was opened from (or of its folder) with the arrows, arrow keys or swipes |
| `/folders` | File browser for the configured photo library, with a cover photo per folder |
| `/people` | People & animals: named people; `?tab=suggestions` the face groups still to be named; `/person?name=...` shows all photos of a person (see below) |
| `/sources` | Overview of indices, models and thresholds; manual reindexing of the library |
| `/individuals` | Tab "Animals & things" of People & animals: manage the gallery of individuals (rename, delete) |
| `/duplicates` | Review possible duplicate groups and delete selected files (see below) |
| `/filter` | Old address of the search with filters; redirects to `/search` with the same parameters |
| `/import` | Copy photos from any source folder into the library and reindex automatically |

## Models

All models run locally. Search and detection use [`transformers`](https://github.com/huggingface/transformers); the optional AI restoration tools on the detail page use separate models loaded via [spandrel](https://github.com/chaiNNer-org/spandrel) (see [Editing photos](#editing-photos)).

| Model | Hugging Face ID (default) | Purpose | Code |
|---|---|---|---|
| SigLIP2 | `google/siglip2-base-patch16-224` | Text/image embeddings for semantic search **and** the basis for recognizing individuals (embedding of the cropped detection) | [fotoviewer/services/image_processor.py](fotoviewer/services/image_processor.py) |
| YuNet + SFace | OpenCV model zoo (`face_detection_yunet_2023mar`, `face_recognition_sface_2021dec`) | Face detection and face recognition embeddings for `/people`; run on the CPU, downloaded on first use (MIT / Apache-2.0) | [fotoviewer/services/face_recognition.py](fotoviewer/services/face_recognition.py) |
| RT-DETR | `PekingU/rtdetr_r50vd` | Object detection (91 COCO classes) — both for detection on a stored photo's detail page and for the WebSocket upload flow | [fotoviewer/services/object_detector/object_detector.py](fotoviewer/services/object_detector/object_detector.py) |

Both model names can be swapped via `FOTOVIEWER_EMBEDDING_MODEL_NAME` / `FOTOVIEWER_DETECTION_MODEL_NAME` (see configuration below). Recognizing individuals does not use a dedicated model, only SigLIP2 on cropped detections (see [fotoviewer/services/identity.py](fotoviewer/services/identity.py) and the limitations below).

## Configuration

Via environment variables prefixed with `FOTOVIEWER_` (see [fotoviewer/core/config.py](fotoviewer/core/config.py)):

| Variable | Default | Meaning |
|---|---|---|
| `FOTOVIEWER_IMAGES_PATH` | – (required) | Path to the photo library |
| `FOTOVIEWER_INDEX_DIR` | `../indices` | Where the embedding indices are stored |
| `FOTOVIEWER_EMBEDDING_MODEL_NAME` | `google/siglip2-base-patch16-224` | Model for text/image search |
| `FOTOVIEWER_DETECTION_MODEL_NAME` | `PekingU/rtdetr_r50vd` | Model for object detection |
| `FOTOVIEWER_IDENTITY_MATCH_THRESHOLD` | `0.75` | Threshold for recognizing individuals (see limitations below) |
| `FOTOVIEWER_TAG_THRESHOLD` | `0.01` | Probability from which a photo gets an automatic tag (see [Library filter](#library-filter-filter)) |
| `FOTOVIEWER_FACE_HUMAN_THRESHOLD` | `0.05` | Faces whose crop looks less human than this (0–1) are treated as animals and ignored on `/people` |
| `FOTOVIEWER_FACE_MATCH_THRESHOLD` | `0.4` | Similarity from which an unnamed face is recognized as a named person on `/people` |
| `FOTOVIEWER_DUPLICATE_MATCH_THRESHOLD` | `0.95` | Threshold for duplicate detection on `/duplicates` |
| `FOTOVIEWER_DETECTION_THRESHOLD` | `0.7` | Minimum score for RT-DETR to report a detection |
| `FOTOVIEWER_DEVICE` | – (auto) | Force `cuda` or `cpu`; leave empty for automatic detection |
| `FOTOVIEWER_LANGUAGE` | `en` | UI language: `en` or `de` (see below) |
| `FOTOVIEWER_INCLUDE_HIDDEN` | `false` | Include hidden files and folders (name starting with `.`) in indexing and display (see below) |
| `FOTOVIEWER_MODEL_DIR` | `~/.cache/fotoviewer/models` | Weights of the AI restoration tools, downloaded on first use (see [Editing photos](#editing-photos)) |

Additionally `HF_HOME` to put the Hugging Face model cache on a drive with enough space (default is `~/.cache/huggingface`; the models add up to several GB).

## Hidden files and folders

By default, files and folders whose name starts with `.` (e.g. `.private/`, `.DS_Store`-style files) are ignored completely: they are not indexed, not listed anywhere (folders, timeline, search, filter, people, import source), and cannot be opened by URL either — every access goes through one check ([fotoviewer/services/image_files.py](fotoviewer/services/image_files.py)), which also covers paths like `album/../.private/x.jpg` and symlinks into hidden folders. Originals are served by `/images/...` only if they are image files of the library, never other files.

Set `FOTOVIEWER_INCLUDE_HIDDEN=true` to treat hidden files like any other. The duplicates trash `.duplicates/` stays excluded either way. After switching the setting off, entries of hidden files are hidden immediately and removed from the index files on the next indexing run; after switching it on, run the indexers (or "Reindex now") to add them.

## Language

The UI language is set via `FOTOVIEWER_LANGUAGE` (`en` or `de`) and applies to all pages, client-side messages, error messages shown in the UI and the `manifest.txt` written on duplicate cleanup. Texts live in [fotoviewer/locales/](fotoviewer/locales/) as one JSON file per language ([fotoviewer/core/i18n.py](fotoviewer/core/i18n.py)); missing keys fall back to English. Keys prefixed with `js.` are also made available to client-side JavaScript.

To add a language, copy `en.json` to `<code>.json`, translate the values and add the code to `SUPPORTED_LANGUAGES` in `i18n.py` and to the `language` field in [fotoviewer/core/config.py](fotoviewer/core/config.py). The tests check that all languages define the same keys and placeholders and that every key used in a template exists.

## Building the search index

```
uv run fotoviewer-create-index
uv run fotoviewer-search <image-path>
```

Indexing is **incremental**: next to each index (`image.npz`, `detections.npz`) a manifest (`*.npz.manifest.json`) stores the modification time and size of every processed photo. Subsequent runs only send new and modified photos through the models, entries of deleted photos are dropped, and everything else is kept. Unreadable photos are not recorded in the manifest and are retried on the next run.

A full rebuild happens automatically when no manifest exists yet (i.e. on the first run after upgrading) or when the model or detection threshold has changed. To force one manually, use `--full`:

```
uv run fotoviewer-create-index --full
uv run fotoviewer-index-detections --full
```

Alternatively, the library can be updated from within the app on `/sources` ("Reindex now"), optionally with "Full rebuild". The import on `/import` uses the same incremental process and therefore only processes the newly copied photos.

## Deleting duplicates (`/duplicates`)

Deleted duplicates are not removed permanently but moved to `.duplicates/<timestamp>/` inside the photo library, under their original relative path. Each run also writes a `manifest.txt` listing all moved files. To restore a file, simply move it back into the library under the same relative path. Files are only deleted for good once the `.duplicates` folder is emptied manually.

## People (`/people`)

Recognizes people by their faces. Every photo's faces are detected (YuNet) and described by face recognition embeddings (SFace) — unlike SigLIP2 (see [Known limitations](#recognizing-individuals-is-unreliable)), these are trained to tell people apart. Build the face index once (it is also updated by every reindex from the app, including after imports):

```
uv run fotoviewer-index-faces
```

It runs on the CPU (about 15 minutes per 10,000 photos, faster if the GPU is busy otherwise) and is incremental like the other indices; the models (40 MB) are downloaded on first use.

- **Who is this?** Faces nobody has named yet are grouped into suggestions of the same person. Entering a name names the whole group; giving two groups the same name merges them. Groups of strangers can be ignored.
- **Animals:** The face detector also finds dog and cat faces, whose recognition embeddings can happen to resemble a person. While indexing, SigLIP2 checks each face crop ("a human face" vs. a dog's/cat's face, an animal or a statue, [fotoviewer/services/face_check.py](fotoviewer/services/face_check.py)); faces scoring below `FOTOVIEWER_FACE_HUMAN_THRESHOLD` are not recognized, suggested or shown, unless you named them yourself. On a real library, dog and cat faces scored 0.00 and human faces — even with a pet cuddled into the crop — 0.09 or more. Face indices built before this check treat all faces as human until the next face indexing run (which rebuilds the face index once).
- **Recognition:** Every unnamed face is compared with all named faces; if the most similar one reaches `FOTOVIEWER_FACE_MATCH_THRESHOLD`, the face is recognized as that person. Naming a single face is often enough to find the person on many other photos.
- **Corrections:** On a person's page, automatically recognized faces have a dashed border; × marks a face as "not this person" so it is never recognized as them again. People can be renamed, or their name removed from all faces.
- **Detail page:** "Show people" draws the faces of a photo (also of photos not indexed yet); clicking a face names it.
- **Search:** `/search` can filter by person.
- **Ages:** A person's page has an optional birth date (year, month or day). It shows the person's age on the detail page (e.g. "1 y 4 mo", "approx." if a date is imprecise), groups their photos by age ("under 1 year", "2 years", …, "before birth") and enables the age range on `/filter` (e.g. person Lea, age 0–1 for her baby photos). Birth dates are stored only in `people.json` ([fotoviewer/services/ages.py](fotoviewer/services/ages.py)).

Names and corrections are stored in `people.json` in the index directory, keyed by photo and face position — they survive reindexing as long as the photo is unchanged ([fotoviewer/services/people.py](fotoviewer/services/people.py)).

## Capture dates

When a photo was taken is determined from, in this order: the EXIF capture date, a date in the file name (e.g. `IMG_20260630_142530.jpg`), or a date in the innermost folder name that has one (`2007.08.19 Canyoning`, `2022.05 Sizilien`, `2013 Peru` — day, month or year). Each date has a reliability: an EXIF date is *high* unless it contradicts the folder's year by more than a year (camera clock wrong, or filed in another year's folder) — it is then kept but marked *low*, and the detail page shows the conflict; dates from names are *medium* ([fotoviewer/services/capture_dates.py](fotoviewer/services/capture_dates.py)). The timeline, the year filter and ages use these dates; photos known only to the year or month appear under "unknown month"/"unknown day" in the timeline.

## Timeline (`/timeline`)

Shows the library grouped by year and month of the capture date (from the date cache, see below), with a cover photo per month; a month shows its photos by day, with links to the previous and next month. At the top, "On this day" shows the photos taken on today's day and month in earlier years, one scrolling strip per year. A bar of years (on phones a row under the header) jumps to a year; in a month, the day headings stay at the top while scrolling. The capture date on a photo's detail page links to its day in the timeline. Photos without a capture date are listed separately ([fotoviewer/services/timeline.py](fotoviewer/services/timeline.py)).

The capture date of a photo is read once and cached. Reading it the first time is limited by the disk (roughly 20 ms per photo, i.e. several minutes for 10,000 photos), so if many dates are still missing, the timeline — and `/search` with a year range — reads them in the background and shows a progress bar until done. To fill the cache ahead of time (every reindex does this as well):

```
uv run fotoviewer-index-dates
```

## Search (`/search`)

`/search` combines all ways of finding photos: a **search term**, **person**, **individual**, **tag**, folder, year range and age. The filters narrow the photos down; with a search term, the remaining photos are ranked by how well they match it (the best 100 are shown) — e.g. "dog in the snow" with person "Anna" and years 2020–2023. Filters apply as soon as they are chosen and appear as chips that remove them again. Without a search term or filter the page lists no photos (it would be the whole library). Every page has a search field in the header; the old address `/filter` redirects here.

**Search by an example photo:** the page can also find photos similar to an uploaded one. The photo is only analysed by the app on this computer.

**Automatic tags** such as beach, snow, dog, wedding or concert (39 in total, [fotoviewer/services/tags.py](fotoviewer/services/tags.py)) are derived from the search index: each photo's SigLIP2 embedding is compared with a short description per tag ("a photo of a beach"), giving the probability SigLIP2 was trained to predict. A photo gets every tag whose probability reaches `FOTOVIEWER_TAG_THRESHOLD`. This needs no extra model or indexing run — tags for 10,000 photos take well under a second and are recomputed when the index changes. The detail page shows a photo's tags as links to `/filter`. The probabilities are low in absolute terms (a clear beach photo may score 0.05), which is why the default threshold is 0.01; raise it for fewer but more certain tags.

To make the whole library filterable by folder, individual and year taken (rather than only finding individual photos via text/image search), there is an additional, optional indexing step:

```
uv run fotoviewer-index-detections
```

This runs RT-DETR once over every photo in the library and stores only the **embeddings of the detected object crops** (no names) in `detections.npz` — the actual identity matching happens live on every filter request against the current gallery of individuals ([fotoviewer/services/identity.py](fotoviewer/services/identity.py), [fotoviewer/services/library_filter.py](fotoviewer/services/library_filter.py)). As a result, a newly tagged individual takes effect in the filter immediately without rerunning `fotoviewer-index-detections` — the command only needs to run again when new photos are added to the library (thanks to incremental indexing, only the new photos are processed then).

The date range filter reads the capture date (EXIF `DateTimeOriginal`, falling back to `DateTime`) from the `dates.json` cache in the index directory. The cache is prefilled during indexing; missing or stale entries (changed modification time/size) are read on demand while filtering ([fotoviewer/services/date_cache.py](fotoviewer/services/date_cache.py)). Photos without a (reliable) EXIF date are excluded when a date range is active rather than guessed.

## Thumbnails

The grid views (search, timeline, folders, duplicates) load downscaled thumbnails via `/thumbnails?path=...` instead of the originals. They are generated on first access (JPEG, max. 400 px, EXIF orientation applied) and cached under `thumbnails/` in the index directory ([fotoviewer/services/thumbnails.py](fotoviewer/services/thumbnails.py)). When a photo changes, a new thumbnail is created automatically; old thumbnails are left behind, and the folder can be safely deleted at any time. The detail page still shows the original.

## Editing photos

The detail page has an **Edit photo** panel with classic adjustments: exposure, contrast, highlights, shadows, temperature, tint, saturation, vibrance and sharpening. **Auto** suggests values from the image statistics (gray-world white balance, brightening underexposed photos as far as the highlights allow, highlight/shadow recovery, contrast from the tonal range); they can be fine-tuned afterwards. Slider changes render a downscaled preview; "Hold to compare" shows the original.

**Save as copy** applies the adjustments at full resolution and writes `<name>_edited.<ext>` next to the original (numbered if it exists; BMP is saved as PNG, HEIC as JPEG). The original is never modified. EXIF data and the color profile are kept, the orientation is baked into the pixels. An incremental reindex is started afterwards so the copy shows up in search.

The sliders involve no models — the adjustments are plain tensor operations ([fotoviewer/services/enhance.py](fotoviewer/services/enhance.py)) that run on the GPU when available (same device as the models, see `FOTOVIEWER_DEVICE`) and otherwise on the CPU; very large photos that do not fit into GPU memory fall back to the CPU automatically. Highlights/shadows use an edge-aware base layer (fast guided filter), so there are no halos along edges.

### AI tools

Above the sliders, the panel offers AI restoration tools (hover a button for a short description). Each runs as a background job on the full-resolution photo; the result becomes the base for the sliders, and tools can be chained (e.g. denoise → upscale ×2). "Discard AI steps" returns to the original. Intermediate results are stored as PNG under `edits/` in the index directory and deleted automatically after a day.

| Tool | Model | Weights | License | Notes |
|---|---|---|---|---|
| Denoise | SCUNet (`scunet_color_real_psnr`) | 72 MB | Apache-2.0 | Trained on real camera noise |
| Reduce blur | NAFNet (GoPro, width64) | 272 MB | MIT | Motion blur only; cannot fix strong blur or missed focus |
| Remove JPEG artifacts | FBCNN (color) | 288 MB | Apache-2.0 | For heavily compressed photos |
| Brighten night shot | Retinexformer (LOL-v2 real) | 7 MB | MIT | Only for very dark photos — blows out normally exposed ones |
| AI retouch | Retinexformer (MIT-Adobe FiveK) | 7 MB | MIT | Light and color like an expert retoucher |
| Upscale ×2 / ×4 | Real-ESRGAN (x2plus / x4plus) | 67 MB each | BSD-3-Clause | Result limited to 100 megapixels |
| Enhance faces | GFPGAN v1.4 + YuNet face detector | 349 MB | Apache-2.0 / MIT | Adjustable strength; can slightly change facial features |
| Remove object | LaMa (big-lama) | 206 MB | Apache-2.0 | Paint over the object on the photo, then "Remove" |

**Enhance faces** detects faces with OpenCV's YuNet (five landmarks), aligns each to the 512×512 FFHQ layout, restores it with GFPGAN and pastes it back with a feathered mask ([fotoviewer/services/faces.py](fotoviewer/services/faces.py)). The strength slider blends between the original (0) and the restored face (1, default 0.7); full strength makes faces sharper but can make them look smoothed or slightly different from the real person. Very small faces are skipped. GFPGAN was trained on the FFHQ dataset, which is licensed for non-commercial use only — fine for a private photo library, but keep it in mind for anything else.

**Remove object** shows a canvas over the photo to paint the area to remove (brush size adjustable). Only a crop around the mask with surrounding context is sent to LaMa (downscaled to at most 1024 px if needed); in the photo, only the painted pixels — slightly grown and feathered — are replaced, so the rest keeps full sharpness ([fotoviewer/services/inpainting.py](fotoviewer/services/inpainting.py)). Works best for objects in front of structured or uniform backgrounds; large objects in front of complex scenes are filled with plausible but invented content.

Weights are downloaded on first use of a tool to `FOTOVIEWER_MODEL_DIR` from the authors' GitHub releases or Hugging Face (NAFNet: a mirror of the official weights; LaMa: the converted checkpoint from lama-cleaner) and verified against pinned SHA256 checksums ([fotoviewer/services/restoration/tools.py](fotoviewer/services/restoration/tools.py); inference in [inference.py](fotoviewer/services/restoration/inference.py), job control in [restorer.py](fotoviewer/services/restoration/restorer.py)). A model is loaded onto the GPU only for the duration of a job and released afterwards, so it does not permanently take GPU memory away from search and detection. AI jobs, reindexing and imports also never run at the same time: a job that finds the GPU busy shows "Waiting for the GPU …" and starts as soon as the other one is done ([fotoviewer/services/gpu.py](fotoviewer/services/gpu.py)); this applies to jobs started from the app, not to the command-line indexers. Photos are processed in 512 px tiles with overlap (no visible seams); on GPU out-of-memory the tile size is reduced, finally falling back to the CPU. The Retinexformer tools need the whole image to estimate the illumination, so they run on a downscaled copy (max. 1024 px) and the correction is transferred to full resolution with a guided filter, keeping all detail. All models run in float32 — half precision produces NaNs on GTX 16xx cards.

Typical durations on a GTX 1660 (6 GB): retouch/night shot, enhance faces and remove object ~1–2 s, denoise/reduce blur/JPEG artifacts 10–50 s for 12–18 MP photos, upscale ×2 of a 5 MP photo ~16 s. On the CPU, expect several minutes.

## Tests and code style

```
uv run pytest
uv run ruff check .
uv run ruff format --check .
```

The tests use no real models, network access or personal data (services are replaced by fakes in [tests/conftest.py](tests/conftest.py)). Linting and formatting rules are configured in `pyproject.toml`; `uv run ruff check --fix . && uv run ruff format .` fixes most findings automatically. Please run all three commands before committing.

## Known limitations

### Recognizing individuals is unreliable

*For people, use [People](#people-people) instead, which uses dedicated face recognition. Individuals remain useful for animals and objects, with the limitations below.*

On the image detail page, a detected box can be given a name (e.g. "Rex" instead of just "dog"). Future detections are then matched via cosine similarity against the resulting gallery of reference embeddings ([fotoviewer/services/identity.py](fotoviewer/services/identity.py)).

**This works mechanically, but is not reliable enough for real use in practice.** In a test with one reference image ("Rex") against a completely different photo with other people and animals, *all* eleven objects detected on it matched "Rex" with scores between 0.79 and 0.85 — only slightly below the score of the actual self-match (0.9999) and well above the default threshold of 0.75.

**Cause:** SigLIP2 (`FOTOVIEWER_EMBEDDING_MODEL_NAME`) is a general-purpose vision-language embedding trained on coarse semantic similarity ("this is a person", "this is a horse"), not on fine-grained identity discrimination between two different people or animals. Generic bounding-box crops end up closer together in embedding space than reliable recognition would require — pose, lighting and background affect the embedding more than identity itself.

**Implemented mitigation:** Instead of comparing only the single most similar reference crop, `identify_crop` ([fotoviewer/services/identity.py](fotoviewer/services/identity.py)) averages the score over *all* reference photos of a name and then compares the averages of the candidate individuals. A single, coincidentally very similar false match is thus diluted by the other, less similar reference photos of the same name — with only one reference, behavior is unchanged. This reduces the problem described above but does not solve it fundamentally: with consistently misclassified reference photos (e.g. when all references of a wrong name happen to look similar), the false recognition remains.

**Further possible steps** (not implemented yet):
- Raise the threshold significantly (e.g. 0.95+) — at the risk of false negatives for genuine matches in a different pose/lighting.
- Require a minimum number of reference photos per individual before a name is considered as a match at all.

### Object detection is limited to 91 COCO classes

RT-DETR only recognizes the fixed COCO categories (e.g. `person`, `dog`, `horse`). Objects outside this list (e.g. camels) are assigned to the closest known class instead of being named correctly.

## Development

Large parts of this project were written with the help of the AI coding assistant [Claude Code](https://www.anthropic.com/claude-code) (Anthropic). The author decided on the features and design, reviewed the changes and tested them; the code is covered by the test suite described in [Tests and code style](#tests-and-code-style). Individual commits are not marked as AI-assisted.
