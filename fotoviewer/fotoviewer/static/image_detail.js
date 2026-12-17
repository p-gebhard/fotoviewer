// Detail page: object detection overlay, tagging individuals and naming faces.
// Expects DETAIL_PAGE (path, width, height, uprightWidth, uprightHeight, ...) and t() from base.html.

// Boxes come in pixels of the original photo; the page shows a smaller display version
// (see /display), so they are placed relative to the original's size as shown upright.
function to_percent(element, x, y, w, h) {
  element.style.left = (x / DETAIL_PAGE.uprightWidth * 100) + "%";
  element.style.top = (y / DETAIL_PAGE.uprightHeight * 100) + "%";
  element.style.width = (w / DETAIL_PAGE.uprightWidth * 100) + "%";
  element.style.height = (h / DETAIL_PAGE.uprightHeight * 100) + "%";
}

// The toolbar buttons switch their boxes on and off; refresh redraws them (after tagging).
function boxes_shown(btn, refresh) {
  if (!refresh && btn.getAttribute("aria-pressed") === "true") {
    btn.setAttribute("aria-pressed", "false");
    return true;
  }
  return false;
}

function set_busy(btn, busy) {
  btn.disabled = busy;
  btn.setAttribute("aria-busy", busy ? "true" : "false");
}

function detect_objects(refresh = false) {
  const path = DETAIL_PAGE.path;
  const btn = document.getElementById("detect_btn");
  if (boxes_shown(btn, refresh)) {
    document.querySelectorAll("#detection_overlay .bbox:not(.face-box)").forEach(el => el.remove());
    return;
  }
  set_busy(btn, true);
  fetch("/api/images/detections?path=" + encodeURIComponent(path))
    .then(response => {
      if (!response.ok) {
        throw new Error(response.status);
      }
      return response.json();
    })
    .then(data => {
      const img = document.getElementById("detail_image");
      const overlay = document.getElementById("detection_overlay");
      overlay.querySelectorAll(".bbox:not(.face-box)").forEach(el => el.remove());
      btn.setAttribute("aria-pressed", "true");
      data.detections.forEach(detection => {
        const [x1, y1, x2, y2] = detection.bbox;
        const box = document.createElement("div");
        box.className = "bbox";
        to_percent(box, x1, y1, x2 - x1, y2 - y1);
        const labelEl = document.createElement("span");
        labelEl.className = "bbox-label";
        labelEl.textContent = detection.identity
          ? `${detection.identity} (${Math.round(detection.identity_score * 100)}%)`
          : `${detection.label} (${Math.round(detection.score * 100)}%)`;
        box.appendChild(labelEl);
        box.addEventListener("click", () => {
          if (detection.identity) {
            const percent = Math.round(detection.identity_score * 100);
            if (!confirm(t("js.detail.confirm_retag", {name: detection.identity, percent: percent}))) {
              return;
            }
          }
          tag_individual(detection.bbox, detection.label);
        });
        overlay.appendChild(box);
      });
    })
    .catch(() => alert(t("js.detail.detect_failed")))
    .finally(() => set_busy(btn, false));
}

async function tag_individual(bbox, objectClass) {
  const name = await ask_name(t("js.detail.prompt_name"), DETAIL_PAGE.individualNames);
  if (!name) {
    return;
  }
  DETAIL_PAGE.individualNames.push(name);
  fetch("/api/individuals", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({path: DETAIL_PAGE.path, bbox: bbox, name: name, object_class: objectClass}),
  })
    .then(response => {
      if (!response.ok) {
        throw new Error(response.status);
      }
      detect_objects(true);
    })
    .catch(() => alert(t("js.detail.tag_failed")));
}

// --- Faces: show recognized people, click a face to name it. ---

function place_box(element, box, img) {
  // box: [x, y, width, height] in pixels of the upright photo.
  const [x, y, w, h] = box;
  to_percent(element, x, y, w, h);
}

async function show_faces(refresh = false) {
  const btn = document.getElementById("faces_btn");
  if (boxes_shown(btn, refresh)) {
    document.querySelectorAll("#detection_overlay .face-box").forEach(el => el.remove());
    return;
  }
  set_busy(btn, true);
  try {
    const response = await fetch("/api/images/faces?path=" + encodeURIComponent(DETAIL_PAGE.path));
    if (!response.ok) {
      throw new Error(response.status);
    }
    const data = await response.json();
    const img = document.getElementById("detail_image");
    const overlay = document.getElementById("detection_overlay");
    overlay.querySelectorAll(".face-box").forEach(el => el.remove());
    btn.setAttribute("aria-pressed", "true");
    if (!data.faces.length) {
      alert(t("js.faces.none"));
    }
    data.faces.forEach(face => {
      const box = document.createElement("div");
      box.className = "bbox face-box" + (face.name ? "" : " unknown");
      place_box(box, face.box, img);
      const label = document.createElement("span");
      label.className = "bbox-label";
      let text = face.name
        ? (face.source === "recognized" ? `${face.name} (${Math.round(face.score * 100)}%)` : face.name)
        : "?";
      if (face.age) {
        text += " · " + format_age(face.age);
      }
      label.textContent = text;
      box.appendChild(label);
      box.addEventListener("click", () => name_face(face));
      overlay.appendChild(box);
    });
  } catch (e) {
    alert(t("js.faces.failed"));
  } finally {
    set_busy(btn, false);
  }
}

// Age like "1 y 4 m" / "ca. 6 y"; months are shown up to the age of 3.
function format_age(age) {
  if (age.before_birth) {
    return t("js.age.before_birth");
  }
  let text;
  if (age.years === 0) {
    text = t("js.age.months", {months: age.months});
  } else if (age.years < 3) {
    text = t("js.age.years_months", {years: age.years, months: age.months});
  } else {
    text = t("js.age.years", {years: age.years});
  }
  return age.approx ? t("js.age.approx", {age: text}) : text;
}

async function name_face(face) {
  const name = await ask_name(t("js.faces.prompt_name"), DETAIL_PAGE.personNames, face.name || "");
  if (!name || (name === face.name && face.source === "named")) {
    return;
  }
  DETAIL_PAGE.personNames.push(name);
  const response = await fetch("/api/faces/assign", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({face_ids: [face.id], name: name}),
  });
  if (!response.ok) {
    alert(t("js.faces.failed"));
    return;
  }
  show_faces(true);
}

// --- Path in the file system ---

async function copy_full_path() {
  const btn = document.getElementById("copy_path_btn");
  const text = document.getElementById("full_path").textContent;
  try {
    await navigator.clipboard.writeText(text);
    btn.textContent = t("js.detail.path_copied");
  } catch (e) {
    // Clipboard API unavailable (e.g. plain http on another host): select the text instead.
    const range = document.createRange();
    range.selectNodeContents(document.getElementById("full_path"));
    window.getSelection().removeAllRanges();
    window.getSelection().addRange(range);
  }
}

// --- Info panel: beside the photo on wide screens (open unless closed there before),
// a sheet over the photo on narrow ones (always starts closed). Key "i" toggles it. ---

const INFO_PANEL_KEY = "fotoviewer.infoPanel";
const WIDE_VIEWER = window.matchMedia("(min-width: 1100px)");

function toggle_info(open) {
  const viewer = document.getElementById("viewer");
  const show = open ?? !viewer.classList.contains("panel-open");
  viewer.classList.toggle("panel-open", show);
  document.getElementById("info_btn").setAttribute("aria-pressed", show ? "true" : "false");
  if (WIDE_VIEWER.matches) {
    try {
      localStorage.setItem(INFO_PANEL_KEY, show ? "open" : "closed");
    } catch (e) {
      // Storage disabled: the panel just starts open next time.
    }
  }
}

(function setup_info_panel() {
  let stored = null;
  try {
    stored = localStorage.getItem(INFO_PANEL_KEY);
  } catch (e) {
    // Storage disabled.
  }
  if (WIDE_VIEWER.matches && stored !== "closed") {
    document.getElementById("viewer").classList.add("panel-open");
    document.getElementById("info_btn").setAttribute("aria-pressed", "true");
  }
  document.addEventListener("keydown", (event) => {
    if (event.key !== "i" || event.altKey || event.ctrlKey || event.metaKey) {
      return;
    }
    if (event.target.closest?.("input, textarea, select, [contenteditable], dialog")) {
      return;
    }
    toggle_info();
  });
})();
