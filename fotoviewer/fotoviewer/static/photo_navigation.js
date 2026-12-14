// Previous/next photo on the detail page: within the list the photo was opened from (see
// photo_sequence.js), otherwise within its folder. Works with the buttons, the arrow keys
// and by swiping left/right on the photo. Stepping replaces the history entry, so the
// browser's back button returns to the list instead of walking back photo by photo.
// Expects DETAIL_PAGE (image_detail.html) and t().

const SWIPE_MIN_DISTANCE = 60; // px
const SWIPE_MAX_DURATION = 800; // ms

function load_photo_sequence() {
  try {
    const sequence = JSON.parse(sessionStorage.getItem(PHOTO_SEQUENCE_KEY));
    if (sequence && Array.isArray(sequence.paths) && typeof sequence.from === "string") {
      return sequence;
    }
  } catch (error) {
    // Missing or unreadable: browse the folder.
  }
  return null;
}

// Encodes like Jinja's urlencode filter (keeps "/"), so the prefetched display image has
// exactly the URL the next page uses and comes from the browser cache.
function quote_path(path) {
  return path
    .split("/")
    .map((part) => encodeURIComponent(part).replace(/[!'()*]/g, (c) => "%" + c.charCodeAt(0).toString(16).toUpperCase()))
    .join("/");
}

function detail_url(path) {
  return "/image?path=" + encodeURIComponent(path);
}

// Keys and swipes are ignored while editing, so unsaved adjustments are not lost by accident.
function editing() {
  return !document.getElementById("edit_panel")?.hidden || !document.getElementById("mask_canvas")?.hidden;
}

(function setup_photo_navigation() {
  const sequence = load_photo_sequence();
  const index = sequence ? sequence.paths.indexOf(DETAIL_PAGE.path) : -1;
  let previous, next;
  const position = document.getElementById("photo_position");
  if (index >= 0) {
    previous = sequence.paths[index - 1] ?? null;
    next = sequence.paths[index + 1] ?? null;
    position.textContent = t("js.photo_nav.position", {current: index + 1, total: sequence.paths.length});
    if (sequence.from.startsWith("/") && !sequence.from.startsWith("//")) {
      document.getElementById("back_link").href = sequence.from;
    }
  } else {
    ({previous, next} = DETAIL_PAGE.folderNeighbours);
    if (previous || next) {
      position.textContent = t("js.photo_nav.folder");
    }
  }

  function go(path) {
    if (path) {
      location.replace(detail_url(path));
    }
  }

  for (const [id, path] of [["previous_photo", previous], ["next_photo", next]]) {
    const link = document.getElementById(id);
    if (!path) {
      continue;
    }
    link.href = detail_url(path);
    link.hidden = false;
    link.addEventListener("click", (event) => {
      if (event.button === 0 && !event.ctrlKey && !event.metaKey && !event.shiftKey) {
        event.preventDefault();
        go(path);
      }
    });
  }

  if (next) {
    new Image().src = "/display?path=" + quote_path(next);
  }

  document.addEventListener("keydown", (event) => {
    if (event.altKey || event.ctrlKey || event.metaKey || editing()) {
      return;
    }
    if (event.target.closest?.("input, textarea, select, [contenteditable]")) {
      return;
    }
    if (event.key === "ArrowLeft") {
      go(previous);
    } else if (event.key === "ArrowRight") {
      go(next);
    }
  });

  const area = document.getElementById("detection_overlay");
  let start = null;
  area.addEventListener("touchstart", (event) => {
    const zoomed = (window.visualViewport?.scale ?? 1) > 1.01; // panning a zoomed page
    start = event.touches.length === 1 && !zoomed && !editing()
      ? {x: event.touches[0].clientX, y: event.touches[0].clientY, time: Date.now()}
      : null;
  }, {passive: true});
  area.addEventListener("touchmove", (event) => {
    if (event.touches.length > 1) {
      start = null; // pinch zoom
    }
  }, {passive: true});
  area.addEventListener("touchend", (event) => {
    if (!start) {
      return;
    }
    const touch = event.changedTouches[0];
    const dx = touch.clientX - start.x;
    const dy = touch.clientY - start.y;
    const quick = Date.now() - start.time < SWIPE_MAX_DURATION;
    start = null;
    if (quick && Math.abs(dx) >= SWIPE_MIN_DISTANCE && Math.abs(dx) > 1.5 * Math.abs(dy)) {
      go(dx < 0 ? next : previous);
    }
  });
})();
