// People pages: naming suggested face clusters (/people) and managing a person (/person).
// Expects t() from base.html.

async function post_json(url, body, method = "POST") {
  const response = await fetch(url, {
    method: method,
    headers: {"Content-Type": "application/json"},
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  if (!response.ok) {
    throw new Error(response.status);
  }
  return response;
}

async function run_and_reload(button, action) {
  button.disabled = true;
  try {
    await action();
    location.reload();
  } catch (e) {
    alert(t("js.people.action_failed"));
    button.disabled = false;
  }
}

// --- /people: suggestions ("who is this?") ---

document.querySelectorAll(".suggestion").forEach(card => {
  const faceIds = JSON.parse(card.dataset.faceIds);
  const input = card.querySelector(".suggestion-name");
  const save = card.querySelector(".suggestion-save");

  const assign = () => {
    const name = input.value.trim();
    if (!name) {
      input.focus();
      return;
    }
    run_and_reload(save, () => post_json("/api/faces/assign", {face_ids: faceIds, name: name}));
  };
  save.addEventListener("click", assign);
  input.addEventListener("keydown", event => {
    if (event.key === "Enter") {
      assign();
    }
  });
  card.querySelector(".suggestion-ignore").addEventListener("click", event => {
    run_and_reload(event.currentTarget, () => post_json("/api/faces/ignore", {face_ids: faceIds}));
  });
});

// --- /person: rename, delete, "not this person" ---

const personActions = document.getElementById("person_actions");
if (personActions) {
  const name = personActions.dataset.name;
  const personUrl = "/api/people/" + encodeURIComponent(name);

  document.getElementById("person_rename").addEventListener("click", event => {
    const newName = personActions.querySelector(".rename-input").value.trim();
    if (!newName || newName === name) {
      return;
    }
    const button = event.currentTarget;
    button.disabled = true;
    post_json(personUrl, {name: newName}, "PATCH")
      .then(() => location.assign("/person?name=" + encodeURIComponent(newName)))
      .catch(() => {
        alert(t("js.people.action_failed"));
        button.disabled = false;
      });
  });

  document.getElementById("person_delete").addEventListener("click", event => {
    if (!confirm(t("js.people.confirm_delete", {name: name}))) {
      return;
    }
    const button = event.currentTarget;
    button.disabled = true;
    post_json(personUrl, undefined, "DELETE")
      .then(() => location.assign("/people"))
      .catch(() => {
        alert(t("js.people.action_failed"));
        button.disabled = false;
      });
  });

  const birthInput = document.getElementById("birth_date");
  document.getElementById("birth_date_save").addEventListener("click", event => {
    const value = birthInput.value.trim();
    if (value && !/^\d{4}(-\d{1,2}(-\d{1,2})?)?$/.test(value)) {
      alert(t("js.people.invalid_birth_date"));
      birthInput.focus();
      return;
    }
    run_and_reload(event.currentTarget, () =>
      post_json(personUrl + "/birth-date", {birth_date: value || null}, "PUT")
    );
  });

  document.querySelectorAll(".face-tile").forEach(tile => {
    tile.querySelector(".face-reject").addEventListener("click", event => {
      const button = event.currentTarget;
      button.disabled = true;
      post_json("/api/faces/reject", {face_ids: [tile.dataset.faceId], name: name})
        .then(() => tile.remove())
        .catch(() => {
          alert(t("js.people.action_failed"));
          button.disabled = false;
        });
    });
  });
}
