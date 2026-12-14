// Asks for a name, offering the known names as a dropdown that narrows down while typing
// (a <datalist>, so it works with the phone keyboard as well) — instead of window.prompt,
// which offers no suggestions. Resolves to the trimmed name, or null if cancelled/empty.
// Expects t() from base.html.

function ask_name(title, names, initial = "") {
  return new Promise((resolve) => {
    const dialog = document.createElement("dialog");
    dialog.className = "name-dialog";
    const form = document.createElement("form");
    form.method = "dialog";

    const label = document.createElement("label");
    label.className = "name-dialog-title";
    label.textContent = title;
    label.htmlFor = "name_dialog_input";

    const input = document.createElement("input");
    input.type = "text";
    input.id = "name_dialog_input";
    input.value = initial;
    input.autocomplete = "off";
    input.setAttribute("list", "name_dialog_names");

    const datalist = document.createElement("datalist");
    datalist.id = "name_dialog_names";
    for (const name of [...new Set(names)].sort((a, b) => a.localeCompare(b))) {
      const option = document.createElement("option");
      option.value = name;
      datalist.appendChild(option);
    }

    const buttons = document.createElement("div");
    buttons.className = "name-dialog-buttons";
    // The OK button comes first in the DOM, so Enter in the input submits with "ok".
    const ok = document.createElement("button");
    ok.type = "submit";
    ok.value = "ok";
    ok.textContent = t("js.name_dialog.ok");
    const cancel = document.createElement("button");
    cancel.type = "button";
    cancel.className = "secondary";
    cancel.textContent = t("js.name_dialog.cancel");
    cancel.addEventListener("click", () => dialog.close("cancel"));
    buttons.append(ok, cancel);

    form.append(label, input, datalist, buttons);
    dialog.appendChild(form);
    dialog.addEventListener("close", () => {
      const name = dialog.returnValue === "ok" ? input.value.trim() : "";
      dialog.remove();
      resolve(name || null);
    });
    document.body.appendChild(dialog);
    dialog.showModal();
    input.focus();
    input.select();
  });
}
