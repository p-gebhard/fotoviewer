// Remembers the list a photo was opened from (search results, a timeline month, a person,
// ...), so the detail page can step to the previous/next photo of that list (see
// photo_navigation.js). Kept per browser tab in sessionStorage.

const PHOTO_SEQUENCE_KEY = "fotoviewer.photoSequence";
const PHOTO_LINKS = 'a[href^="/image?path="]';

function photo_path_of(link) {
  return new URL(link.href, location.href).searchParams.get("path");
}

document.addEventListener("click", (event) => {
  const link = event.target.closest?.(PHOTO_LINKS);
  // On the detail page itself the sequence stays as it is.
  if (!link || typeof DETAIL_PAGE !== "undefined") {
    return;
  }
  const paths = [];
  const seen = new Set();
  for (const candidate of document.querySelectorAll(PHOTO_LINKS)) {
    const path = photo_path_of(candidate);
    if (path !== null && !seen.has(path)) {
      seen.add(path);
      paths.push(path);
    }
  }
  try {
    sessionStorage.setItem(PHOTO_SEQUENCE_KEY, JSON.stringify({from: location.pathname + location.search, paths}));
  } catch (error) {
    // Storage disabled or full: the detail page falls back to browsing the folder.
  }
});
