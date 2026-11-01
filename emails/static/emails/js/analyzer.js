/*
 * MailSentra input page: optional email source (upload or paste), email
 * details edited in the preview panel, engine choice and client-side validation.
 *
 * "Extract details" posts the active source to the input page, which parses it
 * and fills in the details. "Analyze email" posts the details to the results
 * page. The server re-validates both.
 */
(function () {
  "use strict";

  const ACCEPTED_EXTENSIONS = [".eml", ".txt"];
  const CONSENT_HELP = "Confirm the External AI notice above to continue.";

  const form = document.getElementById("analyze-form");
  if (!form) return;

  const MAX_FILE_BYTES = Number(form.dataset.maxFileBytes);
  const MAX_FILE_LABEL = form.dataset.maxFileLabel;
  const MAX_TEXT_CHARS = Number(form.dataset.maxTextChars);

  const $ = (id) => document.getElementById(id);

  const modeInput = $("input-mode");
  const tabs = Array.from(form.querySelectorAll('[role="tab"]'));

  const dropzone = $("dropzone");
  const dropzoneEmpty = $("dropzone-empty");
  const fileInput = $("email-file");
  const browseBtn = $("browse-btn");
  const fileCard = $("file-card");
  const fileName = $("file-name");
  const fileSize = $("file-size");
  const replaceBtn = $("replace-btn");
  const removeBtn = $("remove-btn");
  const fileError = $("file-error");

  const sourceText = $("email-text");
  const charCount = $("char-count");
  const textError = $("text-error");
  const extractBtn = $("extract-btn");
  const extractLabel = $("extract-label");

  const senderInput = $("details-sender");
  const subjectInput = $("details-subject");
  const bodyInput = $("details-body");
  const bodyCount = $("body-count");
  const bodyError = $("body-error");

  const engineInputs = Array.from(form.querySelectorAll('input[name="engine"]'));
  const consent = $("external-consent");
  const consentCheck = $("external-consent-check");
  const consentError = $("consent-error");
  const analyzeBtn = $("analyze-btn");
  const analyzeLabel = $("analyze-label");
  const analyzeHelpText = $("analyze-help-text");
  const defaultHelp = analyzeHelpText.textContent;
  const formError = $("form-error");

  const preview = $("email-preview");
  const previewState = $("preview-state");

  const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
  const busyLabels = new Map([
    [extractBtn, [extractLabel, extractLabel.textContent, "Extracting…"]],
    [analyzeBtn, [analyzeLabel, analyzeLabel.textContent, "Analyzing…"]],
  ]);

  let selectedFile = null;

  /* Helpers ------------------------------------------------------------- */

  function formatBytes(bytes) {
    if (bytes < 1024) return bytes + " B";
    if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + " KB";
    return (bytes / (1024 * 1024)).toFixed(1) + " MB";
  }

  function formatCount(count) {
    return count.toLocaleString("en-US") + (count === 1 ? " character" : " characters");
  }

  function createIcon(name) {
    const svgNS = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(svgNS, "svg");
    svg.setAttribute("class", "icon");
    svg.setAttribute("aria-hidden", "true");
    const use = document.createElementNS(svgNS, "use");
    use.setAttribute("href", "#" + name);
    svg.appendChild(use);
    return svg;
  }

  function setError(target, message, control) {
    target.replaceChildren();
    if (message) {
      const text = document.createElement("span");
      text.textContent = message;
      target.append(createIcon("i-alert-circle"), text);
    }
    if (control) {
      if (message) control.setAttribute("aria-invalid", "true");
      else control.removeAttribute("aria-invalid");
    }
    if (target === fileError) dropzone.classList.toggle("is-invalid", Boolean(message));
  }

  function clearSourceErrors() {
    setError(fileError, "", browseBtn);
    setError(textError, "", sourceText);
    setError(formError, "");
  }

  /* Input mode tabs ----------------------------------------------------- */

  function setMode(mode, moveFocus) {
    tabs.forEach((tab) => {
      const active = tab.dataset.mode === mode;
      tab.setAttribute("aria-selected", String(active));
      tab.tabIndex = active ? 0 : -1;
      $(tab.getAttribute("aria-controls")).hidden = !active;
      if (active && moveFocus) tab.focus();
    });
    modeInput.value = mode;
  }

  function switchMode(mode, moveFocus) {
    if (modeInput.value === mode) return;
    setMode(mode, moveFocus);
    clearSourceErrors();
  }

  tabs.forEach((tab, index) => {
    tab.addEventListener("click", () => switchMode(tab.dataset.mode, false));

    tab.addEventListener("keydown", (event) => {
      let next = null;
      if (event.key === "ArrowRight") next = (index + 1) % tabs.length;
      else if (event.key === "ArrowLeft") next = (index - 1 + tabs.length) % tabs.length;
      else if (event.key === "Home") next = 0;
      else if (event.key === "End") next = tabs.length - 1;
      if (next === null) return;
      event.preventDefault();
      switchMode(tabs[next].dataset.mode, true);
    });
  });

  /* File upload --------------------------------------------------------- */

  function validateFile(file) {
    const name = file.name.toLowerCase();
    if (!ACCEPTED_EXTENSIONS.some((ext) => name.endsWith(ext))) {
      return "“" + file.name + "” isn’t supported. Choose an .eml or .txt file.";
    }
    if (file.size === 0) {
      return "“" + file.name + "” is empty. Choose a file that contains the email.";
    }
    if (file.size > MAX_FILE_BYTES) {
      return "“" + file.name + "” is larger than " + MAX_FILE_LABEL + ".";
    }
    return "";
  }

  // Keeps the real <input type="file"> in sync with the selection, so the
  // form submits exactly the file shown in the UI.
  function syncInput() {
    const transfer = new DataTransfer();
    if (selectedFile) transfer.items.add(selectedFile);
    fileInput.files = transfer.files;
  }

  function renderFile() {
    const filled = selectedFile !== null;
    dropzone.dataset.state = filled ? "filled" : "empty";
    dropzoneEmpty.hidden = filled;
    fileCard.hidden = !filled;
    fileName.textContent = filled ? selectedFile.name : "";
    fileSize.textContent = filled ? formatBytes(selectedFile.size) : "";
  }

  function handleFiles(files) {
    if (!files || files.length === 0) {
      syncInput(); // e.g. the browser cleared the input on a cancelled dialog
      return;
    }
    if (files.length > 1) {
      setError(fileError, "Choose one email file at a time.", browseBtn);
      syncInput();
      return;
    }

    const message = validateFile(files[0]);
    if (message) {
      setError(fileError, message, browseBtn);
      syncInput(); // keep the previously selected valid file, if any
      return;
    }

    selectedFile = files[0];
    syncInput();
    renderFile();
    setError(fileError, "", browseBtn);
    // A chosen file is extracted straight away to fill in the details.
    form.requestSubmit(extractBtn);
  }

  function openPicker() {
    fileInput.click();
  }

  browseBtn.addEventListener("click", openPicker);
  replaceBtn.addEventListener("click", openPicker);

  dropzone.addEventListener("click", (event) => {
    if (selectedFile || event.target === fileInput || event.target.closest("button")) return;
    openPicker();
  });

  fileInput.addEventListener("change", () => handleFiles(fileInput.files));

  removeBtn.addEventListener("click", () => {
    selectedFile = null;
    syncInput();
    renderFile();
    browseBtn.focus();
  });

  const hasFiles = (event) => Array.from(event.dataTransfer?.types || []).includes("Files");

  ["dragenter", "dragover"].forEach((type) => {
    dropzone.addEventListener(type, (event) => {
      if (!hasFiles(event)) return;
      event.preventDefault();
      event.dataTransfer.dropEffect = "copy";
      dropzone.classList.add("is-dragover");
    });
  });

  dropzone.addEventListener("dragleave", (event) => {
    if (!dropzone.contains(event.relatedTarget)) dropzone.classList.remove("is-dragover");
  });

  dropzone.addEventListener("drop", (event) => {
    event.preventDefault();
    dropzone.classList.remove("is-dragover");
    handleFiles(event.dataTransfer.files);
  });

  // Stop a file dropped outside the dropzone from replacing the page.
  ["dragover", "drop"].forEach((type) => {
    window.addEventListener(type, (event) => {
      if (hasFiles(event) && !dropzone.contains(event.target)) event.preventDefault();
    });
  });

  /* Pasted source ------------------------------------------------------- */

  sourceText.addEventListener("input", () => {
    charCount.textContent = formatCount(sourceText.value.length);
    if (sourceText.value.trim()) setError(textError, "", sourceText);
  });

  /* Email details (edited in the preview panel) ------------------------- */

  function updatePreviewState() {
    const ready = Boolean(bodyInput.value.trim());
    preview.dataset.state = ready ? "ready" : "empty";
    previewState.textContent = ready ? "Ready to analyze" : "Awaiting details";
    bodyCount.textContent = formatCount(bodyInput.value.length);
  }

  [senderInput, subjectInput, bodyInput].forEach((input) => {
    input.addEventListener("input", () => {
      if (input.value.trim()) setError($(input.getAttribute("aria-describedby").split(" ").pop()), "", input);
      updatePreviewState();
    });
  });

  // Enter in a single-line field must not trigger "Extract details", the
  // form's first submit button.
  [senderInput, subjectInput].forEach((input) => {
    input.addEventListener("keydown", (event) => {
      if (event.key === "Enter") event.preventDefault();
    });
  });

  /* Engine selection ---------------------------------------------------- */

  function selectedEngine() {
    const checked = engineInputs.find((input) => input.checked);
    return checked ? checked.value : "local";
  }

  function syncEngine() {
    const external = selectedEngine() === "external";
    consent.hidden = !external;
    // Consent is a per-choice decision: leaving External AI withdraws it.
    if (!external) consentCheck.checked = false;
    if (!external || consentCheck.checked) setError(consentError, "", consentCheck);

    const blocked = external && !consentCheck.checked;
    analyzeBtn.disabled = blocked;
    analyzeHelpText.textContent = blocked ? CONSENT_HELP : defaultHelp;
  }

  engineInputs.forEach((input) => input.addEventListener("change", syncEngine));
  consentCheck.addEventListener("change", syncEngine);

  /* Submit -------------------------------------------------------------- */

  function validateSource() {
    if (modeInput.value === "paste") {
      const length = sourceText.value.length;
      if (!sourceText.value.trim()) {
        setError(textError, "Paste the email content before extracting its details.", sourceText);
        return sourceText;
      }
      if (length > MAX_TEXT_CHARS) {
        setError(
          textError,
          "The pasted content is " + length.toLocaleString("en-US") + " characters. The limit is " +
            MAX_TEXT_CHARS.toLocaleString("en-US") + ".",
          sourceText
        );
        return sourceText;
      }
    } else if (!selectedFile) {
      setError(fileError, "Choose an .eml or .txt file, or switch to Paste email.", browseBtn);
      return browseBtn;
    }
    return null;
  }

  function validateDetails() {
    const length = bodyInput.value.trim().length;
    if (!length) {
      setError(bodyError, "Add the email body, or upload or paste an email to fill it in.", bodyInput);
      return bodyInput;
    }
    if (length > MAX_TEXT_CHARS) {
      setError(
        bodyError,
        "The body is " + length.toLocaleString("en-US") + " characters. The limit is " +
          MAX_TEXT_CHARS.toLocaleString("en-US") + ".",
        bodyInput
      );
      return bodyInput;
    }
    if (selectedEngine() === "external" && !consentCheck.checked) return consentCheck;
    return null;
  }

  function setBusy(button, busy) {
    const [label, idle, working] = busyLabels.get(button);
    if (busy) button.setAttribute("aria-busy", "true");
    else button.removeAttribute("aria-busy");
    const analyzingExternally = button === analyzeBtn && selectedEngine() === "external";
    label.textContent = busy ? (analyzingExternally ? "Analyzing with External AI…" : working) : idle;
  }

  form.addEventListener("submit", (event) => {
    const extracting = event.submitter === extractBtn;
    const invalidControl = extracting ? validateSource() : validateDetails();
    if (invalidControl) {
      event.preventDefault();
      invalidControl.focus();
      return;
    }
    if (form.querySelector('[aria-busy="true"]')) {
      event.preventDefault(); // already submitting
      return;
    }

    // Extracting sends only the active source; analyzing sends no source at all.
    fileInput.disabled = !extracting || modeInput.value !== "upload";
    sourceText.disabled = !extracting || modeInput.value !== "paste";
    setBusy(extracting ? extractBtn : analyzeBtn, true);
  });

  // Restored from the back/forward cache: undo the submitting state.
  window.addEventListener("pageshow", (event) => {
    if (!event.persisted) return;
    fileInput.disabled = false;
    sourceText.disabled = false;
    setBusy(extractBtn, false);
    setBusy(analyzeBtn, false);
  });

  /* Init ---------------------------------------------------------------- */

  // Server-rendered state (mode, details, errors) is kept as-is.
  setMode(modeInput.value === "paste" ? "paste" : "upload", false);
  charCount.textContent = formatCount(sourceText.value.length);
  updatePreviewState();
  syncEngine();

  const serverInvalid = form.querySelector('[aria-invalid="true"]');
  const detailsStatus = form.querySelector(".details-status");
  if (serverInvalid) {
    serverInvalid.focus();
  } else if (formError.hasChildNodes()) {
    // e.g. the external analysis failed: show why, next to the Analyze button.
    formError.scrollIntoView({ behavior: reducedMotion.matches ? "auto" : "smooth", block: "center" });
  } else if (detailsStatus) {
    // Details were just extracted: bring them into view.
    const rect = detailsStatus.getBoundingClientRect();
    if (rect.top > window.innerHeight - 160) {
      detailsStatus.scrollIntoView({ behavior: reducedMotion.matches ? "auto" : "smooth", block: "center" });
    }
  }
})();
