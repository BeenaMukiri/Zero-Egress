// Zero-Egress KYC capture page. No libraries: everything here is served by
// this computer's own server, and the page's Content-Security-Policy stops it
// from talking to anything else.
"use strict";

const $ = (id) => document.getElementById(id);
const els = {
  video: $("video"), still: $("still"), viewport: $("viewport"),
  title: $("capture-title"), hint: $("capture-hint"), instruction: $("instruction"),
  noCamera: $("no-camera"), shoot: $("shoot"), use: $("use"), retry: $("retry"),
  upload: $("upload"), uploadLabel: $("upload-label"), captureActions: $("capture-actions"),
  livenessActions: $("liveness-actions"), livenessNote: $("liveness-note"),
  startLiveness: $("start-liveness"), skipLiveness: $("skip-liveness"),
  frames: $("frames"), error: $("error"),
  capture: $("capture"), working: $("working"), result: $("result"),
};

const STEPS = {
  id: {
    title: "Photograph your passport",
    hint: "Open it at the photo page. Fit the page inside the frame with the two lines of <<< text along the bottom.",
    guide: "card", facing: "environment", mirror: false,
  },
  selfie: {
    title: "Take a selfie",
    hint: "Look straight at the camera with your face inside the oval. Use good light and keep your face uncovered.",
    guide: "face", facing: "user", mirror: true,
  },
  liveness: {
    title: "Turn your head when asked",
    hint: "This shows a live person is taking the photos.",
    guide: "face", facing: "user", mirror: true,
  },
};

const DECISIONS = {
  approved: { stamp: "Verified", title: "Identity verified",
    summary: "The passport is valid, the selfie matches it and a live person took the photos." },
  review: { stamp: "Review", title: "A person needs to review this",
    summary: "Nothing is clearly wrong, but some checks weren’t conclusive." },
  retake: { stamp: "Retake", title: "Some photos need to be retaken",
    summary: "The photos weren’t clear enough to check. The list below says what to fix." },
  rejected: { stamp: "Not verified", title: "Identity not verified",
    summary: "One or more checks failed. The list below says which." },
};

const state = { step: "id", photos: { id: null, selfie: null }, pending: null,
                stream: null, facing: null, cameraOk: false };

// ------------------------------------------------------------------ camera

async function startCamera(facing) {
  if (state.stream && state.facing === facing) return true;
  stopCamera();
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) return false;
  try {
    state.stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: facing, width: { ideal: 1920 }, height: { ideal: 1440 } },
      audio: false,
    });
    state.facing = facing;
    els.video.srcObject = state.stream;
    await els.video.play();
    return true;
  } catch {
    return false;
  }
}

function stopCamera() {
  if (state.stream) state.stream.getTracks().forEach((t) => t.stop());
  state.stream = null;
  state.facing = null;
  els.video.srcObject = null;
}

// The preview may be mirrored for comfort, but the photo is the camera's
// real, unmirrored image (the server is told mirrored=false).
function grabFrame() {
  const v = els.video;
  if (!v.videoWidth) return Promise.reject(new Error("The camera isn’t ready yet. Wait a moment and try again."));
  const canvas = document.createElement("canvas");
  canvas.width = v.videoWidth;
  canvas.height = v.videoHeight;
  canvas.getContext("2d").drawImage(v, 0, 0);
  return new Promise((resolve, reject) =>
    canvas.toBlob((b) => (b ? resolve(b) : reject(new Error("Could not capture photo"))), "image/jpeg", 0.92));
}

// ------------------------------------------------------------------ steps

async function showStep(step, { focus = true } = {}) {
  state.step = step;
  state.pending = null;
  const cfg = STEPS[step];
  setProgress(step);
  hideError();
  els.capture.hidden = false;
  els.working.hidden = true;
  els.result.hidden = true;

  els.title.textContent = cfg.title;
  els.hint.textContent = cfg.hint;
  els.viewport.dataset.guide = cfg.guide;
  els.viewport.classList.toggle("mirror", cfg.mirror);
  clearStill();

  const liveness = step === "liveness";
  els.captureActions.hidden = liveness;
  els.livenessActions.hidden = !liveness;
  els.livenessNote.hidden = !liveness;
  els.frames.hidden = true;
  els.frames.replaceChildren();
  els.instruction.hidden = true;

  state.cameraOk = await startCamera(cfg.facing);
  els.noCamera.hidden = state.cameraOk;
  els.video.hidden = !state.cameraOk;
  els.shoot.hidden = !state.cameraOk;
  if (liveness && !state.cameraOk) {
    els.noCamera.textContent = "Head turns need a camera. You can skip this step, but the result will then need a person’s review.";
    els.startLiveness.hidden = true;
  } else {
    els.noCamera.textContent = "No camera available. Upload a photo instead.";
    els.startLiveness.hidden = false;
  }
  if (focus) {
    const target = state.cameraOk ? (liveness ? els.startLiveness : els.shoot)
      : liveness ? els.skipLiveness : els.upload;
    target.focus();
  }
}

function setProgress(current) {
  const order = ["id", "selfie", "liveness", "result"];
  const idx = order.indexOf(current);
  document.querySelectorAll(".progress li").forEach((li) => {
    const i = order.indexOf(li.dataset.step);
    li.classList.toggle("done", i < idx);
    if (i === idx) li.setAttribute("aria-current", "step");
    else li.removeAttribute("aria-current");
  });
}

function showStill(blob) {
  state.pending = blob;
  els.still.src = URL.createObjectURL(blob);
  els.still.hidden = false;
  els.viewport.classList.add("has-still");
  els.shoot.hidden = true;
  els.use.hidden = false;
  els.retry.hidden = !state.cameraOk;
  els.use.focus();
}

function clearStill() {
  if (els.still.src) URL.revokeObjectURL(els.still.src);
  els.still.removeAttribute("src");
  els.still.hidden = true;
  els.viewport.classList.remove("has-still");
  els.use.hidden = true;
  els.retry.hidden = true;
  els.shoot.hidden = !state.cameraOk;
}

els.shoot.addEventListener("click", async () => {
  try {
    showStill(await grabFrame());
  } catch (e) {
    showError(e.message);
  }
});

els.retry.addEventListener("click", () => { clearStill(); els.shoot.focus(); });

els.upload.addEventListener("change", () => {
  const file = els.upload.files[0];
  els.upload.value = "";
  if (!file) return;
  if (!/^image\/(jpeg|png|webp)$/.test(file.type)) {
    showError("Choose a JPEG, PNG or WebP photo. PDF scans aren’t supported yet: take a photo of the page instead.");
    return;
  }
  hideError();
  showStill(file);
});

els.use.addEventListener("click", () => {
  if (!state.pending) return;  // nothing captured yet
  state.photos[state.step] = state.pending;
  showStep(state.step === "id" ? "selfie" : "liveness");
});

// ------------------------------------------------------------------ liveness

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

els.startLiveness.addEventListener("click", async () => {
  hideError();
  els.startLiveness.disabled = els.skipLiveness.disabled = true;
  try {
    const res = await fetch("/liveness/challenge", { method: "POST" });
    if (!res.ok) throw new Error(await errorText(res));
    const challenge = await res.json();

    els.frames.hidden = false;
    const slots = challenge.instructions.map((text) => {
      const li = document.createElement("li");
      const box = document.createElement("div");
      box.className = "pending";
      li.append(box, document.createTextNode(text));
      els.frames.append(li);
      return li;
    });

    const frames = [];
    for (let i = 0; i < challenge.steps.length; i++) {
      for (let n = 3; n >= 1; n--) {
        showInstruction(challenge.instructions[i], n);
        await sleep(1000);
      }
      const frame = await grabFrame();
      frames.push(frame);
      const img = document.createElement("img");
      img.src = URL.createObjectURL(frame);
      img.alt = `Photo ${i + 1}: ${challenge.instructions[i]}`;
      slots[i].firstChild.replaceWith(img);
    }
    els.instruction.hidden = true;
    await submit({ challengeId: challenge.challenge_id, frames });
  } catch (e) {
    els.instruction.hidden = true;
    showError(e.message || "The head-turn step failed. Try again.");
  } finally {
    els.startLiveness.disabled = els.skipLiveness.disabled = false;
  }
});

els.skipLiveness.addEventListener("click", () => submit(null));

function showInstruction(text, count) {
  els.instruction.hidden = false;
  const label = document.createElement("span");
  label.textContent = text;
  const num = document.createElement("span");
  num.className = "count";
  num.textContent = String(count);
  els.instruction.replaceChildren(label, num);
}

// ------------------------------------------------------------------ submit

async function submit(liveness) {
  const form = new FormData();
  form.append("id_image", state.photos.id, "id.jpg");
  form.append("selfie", state.photos.selfie, "selfie.jpg");
  if (liveness) {
    form.append("challenge_id", liveness.challengeId);
    form.append("mirrored", "false");
    liveness.frames.forEach((f, i) => form.append("liveness_frames", f, `step${i + 1}.jpg`));
  }

  stopCamera();
  els.capture.hidden = true;
  els.working.hidden = false;
  try {
    const res = await fetch("/verify/kyc", { method: "POST", body: form });
    if (!res.ok) throw new Error(await errorText(res));
    showResult(await res.json());
  } catch (e) {
    els.working.hidden = true;
    els.capture.hidden = false;
    showError(e.message || "The check couldn’t be completed.");
  }
}

async function errorText(res) {
  try {
    const body = await res.json();
    if (typeof body.detail === "string") return body.detail;
  } catch { /* not JSON */ }
  return `The server answered ${res.status}.`;
}

// ------------------------------------------------------------------ result

function showResult(kyc) {
  setProgress("result");
  els.working.hidden = true;
  els.result.hidden = false;

  const d = DECISIONS[kyc.decision];
  const stamp = $("stamp");
  stamp.dataset.decision = kyc.decision;
  $("stamp-word").textContent = d.stamp;
  $("stamp-date").textContent = new Date().toISOString().slice(0, 10);
  $("result-title").textContent = d.title;
  $("result-summary").textContent = d.summary;
  // Lets a decision on screen be matched to its audit log entry.
  $("reference").hidden = !kyc.check_id;
  $("check-id").textContent = kyc.check_id || "";
  // Restart the stamp animation for a second check in the same session.
  stamp.style.animation = "none";
  void stamp.offsetWidth;
  stamp.style.animation = "";

  renderFields(kyc.document.ocr.mrz);
  renderChecks(kyc);
  renderReasons(kyc.reasons);
  $("result-title").focus({ preventScroll: true });
  els.result.scrollIntoView({ behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
}

function formatDate(iso) {
  if (!iso) return "Unreadable";
  return new Date(`${iso}T00:00:00`).toLocaleDateString(undefined, { day: "numeric", month: "short", year: "numeric" });
}

function renderFields(mrz) {
  const dl = $("fields");
  dl.replaceChildren();
  dl.hidden = !mrz;
  if (!mrz) return;
  const sex = { M: "Male", F: "Female" }[mrz.sex] || "Unspecified";
  const rows = [
    ["Name", [mrz.given_names, mrz.surname].filter(Boolean).join(" ")],
    ["Document number", mrz.document_number],
    ["Nationality", mrz.nationality],
    ["Date of birth", formatDate(mrz.date_of_birth)],
    ["Expires", formatDate(mrz.expiry_date)],
    ["Sex", sex],
  ];
  for (const [label, value] of rows) {
    const dt = document.createElement("dt");
    dt.textContent = label;
    const dd = document.createElement("dd");
    dd.textContent = value || "Unreadable";
    dl.append(dt, dd);
  }
}

function renderChecks(kyc) {
  const ocr = kyc.document.ocr;
  const checks = ocr.mrz ? Object.values(ocr.mrz.checks) : [];
  const passed = checks.filter(Boolean).length;
  const face = kyc.face;
  const live = kyc.liveness;

  const rows = [
    ["Passport text read", ocr.status === "ok" ? "ok" : "bad",
      ocr.mrz ? `${passed} of ${checks.length} check digits correct` : "Not found"],
    ["Passport valid", kyc.document.decision === "approved" ? "ok" : kyc.document.decision === "retake" ? "skip" : "bad",
      kyc.document.decision === "approved" ? "Not expired, holder is an adult" : "See below"],
    ["Selfie matches passport photo",
      { match: "ok", no_match: "bad", uncertain: "skip", not_compared: "skip" }[face.status],
      face.similarity === null ? "Not compared" : `Similarity ${face.similarity.toFixed(2)}`],
    ["Live person", !live ? "skip" : live.decision === "approved" ? "ok" : "bad",
      !live ? "Skipped" : `${live.steps.filter((s) => s.pose_ok).length} of ${live.steps.length || 4} steps`],
  ];
  const marks = { ok: "✓", bad: "✕", skip: "–" };
  const ul = $("checks");
  ul.replaceChildren();
  for (const [label, status, detail] of rows) {
    const li = document.createElement("li");
    li.className = status;
    const mark = document.createElement("span");
    mark.className = "mark";
    mark.textContent = marks[status];
    mark.setAttribute("aria-label", { ok: "Passed", bad: "Failed", skip: "Not checked" }[status]);
    const name = document.createElement("span");
    name.textContent = label;
    const det = document.createElement("span");
    det.className = "detail";
    det.textContent = detail;
    li.append(mark, name, det);
    ul.append(li);
  }
}

function renderReasons(reasons) {
  const ul = $("reasons");
  ul.replaceChildren();
  const shown = reasons.filter((r) => r.outcome !== "info");
  $("reasons-title").hidden = shown.length === 0;
  for (const r of shown) {
    const li = document.createElement("li");
    li.dataset.outcome = r.outcome;
    li.textContent = r.message;
    ul.append(li);
  }
}

$("restart").addEventListener("click", () => {
  state.photos = { id: null, selfie: null };
  showStep("id");
});

// ------------------------------------------------------------------ misc

function showError(message) {
  els.error.textContent = message;
  els.error.hidden = false;
}

function hideError() { els.error.hidden = true; }

// Hosted demo: the server isn't the visitor's own computer, so say so, and
// warn against using a real ID.
function showDemoNotice() {
  $("demo-banner").hidden = false;
  $("lede").textContent = "Your ID and photos are checked on this server, which has no internet access of its own. Nothing is sent to any outside service.";
  $("footer-note").replaceChildren(
    "Photos are sent only to this demo’s server (",
    Object.assign(document.createElement("span"), { textContent: location.origin }),
    "). Nothing is stored after the check.",
  );
}

async function checkEgress() {
  const box = $("egress-status");
  const text = $("egress-text");
  try {
    const res = await fetch("/health");
    const body = await res.json();
    if (body.demo) showDemoNotice();
    box.dataset.state = body.egress_guard ? "on" : "off";
    text.textContent = body.egress_guard
      ? "Internet block on: the server can’t send anything out"
      : "Internet block off: turn ZERO_EGRESS_ENFORCE back on";
  } catch {
    box.dataset.state = "off";
    text.textContent = "Can’t reach the local server";
  }
}

$("origin").textContent = location.origin;
checkEgress();
showStep("id", { focus: false });  // don't scroll past the introduction on load
