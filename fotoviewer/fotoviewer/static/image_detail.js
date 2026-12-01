// Detail page: object detection overlay and tagging individuals.
// Expects DETAIL_PAGE (path, width, height, maxOutputMegapixels) and t() from base.html.

function detect_objects() {
  const path = DETAIL_PAGE.path;
  const btn = document.getElementById("detect_btn");
  btn.disabled = true;
  btn.textContent = t("js.detail.detecting");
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
      overlay.querySelectorAll(".bbox").forEach(el => el.remove());
      data.detections.forEach(detection => {
        const [x1, y1, x2, y2] = detection.bbox;
        const box = document.createElement("div");
        box.className = "bbox";
        box.style.left = (x1 / img.naturalWidth * 100) + "%";
        box.style.top = (y1 / img.naturalHeight * 100) + "%";
        box.style.width = ((x2 - x1) / img.naturalWidth * 100) + "%";
        box.style.height = ((y2 - y1) / img.naturalHeight * 100) + "%";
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
          tag_individual(detection.bbox);
        });
        overlay.appendChild(box);
      });
    })
    .catch(() => alert(t("js.detail.detect_failed")))
    .finally(() => {
      btn.disabled = false;
      btn.textContent = t("js.detail.detect_button");
    });
}

function tag_individual(bbox) {
  const name = window.prompt(t("js.detail.prompt_name"));
  if (!name) {
    return;
  }
  fetch("/api/individuals", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({path: DETAIL_PAGE.path, bbox: bbox, name: name}),
  })
    .then(response => {
      if (!response.ok) {
        throw new Error(response.status);
      }
      detect_objects();
    })
    .catch(() => alert(t("js.detail.tag_failed")));
}
