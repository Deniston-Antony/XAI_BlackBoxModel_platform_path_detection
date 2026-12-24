// Starts the page: photos, settings, the live model, and the workflow at the top.

import { html, lineChart, noChart } from "./charts.js";
import { runChecks } from "./checks.js";
import { CLASS_NAMES, colourOfClass } from "./classes.js";
import { DEFAULTS } from "./config.js";
import { cellOf, draw, heatmap, outline, patchBorders } from "./draw.js";
import { model, resizePhoto } from "./engine.js";
import { AREAS, creditByPlace, ringMasks } from "./evaluate.js";
import { maskedPhoto } from "./image.js";
import { readPng } from "./png.js";
import { cancel, change, fOfPhoto, on, result, runAll, setPhoto, settings, startLive, state, wanted } from "./project.js";
import * as step1 from "./step1.js";
import * as step2 from "./step2.js";
import * as step3 from "./step3.js";
import * as step4 from "./step4.js";
import * as step5 from "./step5.js";
import * as step6 from "./step6.js";
import { $, $$, number, percent, setText, targetName } from "./ui.js";

async function read(file) {
  const response = await fetch(file);
  if (!response.ok) throw new Error(`${file} could not be loaded (${response.status})`);
  return response;
}
const readJson = async (file) => (await read(file)).json();
const showError = (error) => setText("#live-text", `Something went wrong: ${error.message}. Please reload the page.`);

// ---------- photos ----------

// Red, green and blue of every pixel of the reader's own photo, in any format that the browser knows
async function readPixels(file) {
  const picture = await createImageBitmap(file, { colorSpaceConversion: "none", premultiplyAlpha: "none" });
  const scale = Math.min(1, Math.sqrt(16e6 / (picture.width * picture.height))); // some phones cannot handle more
  const canvas = html("canvas", { width: Math.round(picture.width * scale), height: Math.round(picture.height * scale) });
  const context = canvas.getContext("2d", { willReadFrequently: true });
  context.drawImage(picture, 0, 0, canvas.width, canvas.height);
  const { data } = context.getImageData(0, 0, canvas.width, canvas.height);
  const pixels = new Uint8Array(canvas.width * canvas.height * 3);
  for (let i = 0, k = 0; i < data.length; i += 4) for (let c = 0; c < 3; c++) pixels[k++] = data[i + c];
  return { pixels, width: canvas.width, height: canvas.height };
}

// An example photo with everything that Python prepared for it
async function loadExample(entry) {
  const picture = async (ending) => readPng(await (await read(`data/photos/${entry.id}${ending}`)).arrayBuffer());
  const [pixels, classes, probabilities, python] = await Promise.all([
    picture(".png"), picture("_classes.png"), picture("_probabilities.png"), readJson(`data/photos/${entry.id}.json`)]);
  return { ...entry, pixels, classes, probabilities, python };
}

function addPhotoButton({ id, title, picture }, load) {
  const input = html("input", { type: "radio", name: "photo", value: id });
  let photo;
  input.addEventListener("change", async () => {
    try {
      photo ??= await load();
      if (input.checked) await setPhoto(photo);
    } catch (error) { showError(error); }
  });
  $("#photos .own").before(html("label", {}, input, html("img", { src: picture, alt: "", width: 76, height: 76 }), title));
  return input;
}

let ownPhotos = 0;
$("#own-photo").addEventListener("change", async ({ target }) => {
  const [file] = target.files;
  target.value = "";
  if (!file) return;
  try {
    const { pixels, width, height } = await readPixels(file);
    if (state.live !== "on") await startLive();
    if (state.live !== "on") return;
    const photo = { id: `own${++ownPhotos}`, title: "Your photo", pixels: await resizePhoto(pixels, width, height) };
    const small = html("canvas");
    draw(small, photo.pixels);
    addPhotoButton({ ...photo, picture: small.toDataURL("image/jpeg", 0.8) }, async () => photo).click();
  } catch {
    setText("#live-text", "This file could not be read as a photo. Please try a JPEG or PNG file.");
  }
});

// ---------- settings ----------

const FORMAT = {
  BLUR_RADIUS: (value) => `${value} px`,
  SHAP_EVALUATIONS: number,
  HIDDEN_AREA: (value) => percent(value),
};
const control = (name) => document.getElementById(name);

function showSettings() {
  for (const [name, value] of Object.entries(wanted.settings)) {
    if (name === "TARGET") continue; // step 3 shows the classes of the photo
    if (control(name) !== document.activeElement || control(name).type !== "number") control(name).value = value;
    const output = $(`output[for="${name}"]`);
    if (output) output.textContent = (FORMAT[name] ?? String)(value);
  }
  control("BLUR_RADIUS").disabled = wanted.settings.HIDDEN_LOOK !== "blur";
}

for (const name of Object.keys(DEFAULTS))
  control(name).addEventListener("input", ({ target }) => {
    if (!target.checkValidity() || target.value === "") return;
    const value = name === "HIDDEN_LOOK" ? target.value : Number(target.value);
    change({ [name]: value }, name === "HIDDEN_AREA" ? 0 : 200).catch(showError); // HIDDEN_AREA needs no new calculation
    showSettings();
  });

// Keep photo and settings in the address, so that a link shows the same page
function remember() {
  const address = new URL(location);
  address.search = "";
  if (state.photo?.python) address.searchParams.set("photo", state.photo.id);
  for (const [name, value] of Object.entries(wanted.settings)) if (value !== DEFAULTS[name]) address.searchParams.set(name, value);
  history.replaceState(null, "", address);
}

function recall() {
  const values = new URLSearchParams(location.search);
  for (const name of Object.keys(DEFAULTS)) {
    if (!values.has(name)) continue;
    const value = name === "HIDDEN_LOOK" ? values.get(name) : Number(values.get(name));
    if (name === "TARGET") { if (CLASS_NAMES[value]) wanted.settings.TARGET = value; continue; }
    control(name).value = value;
    if (control(name).checkValidity() && control(name).value === String(value)) wanted.settings[name] = value;
  }
  return values.get("photo");
}

// The settings as lines of config.py
function showSettingsAsCode() {
  const python = (value) => (typeof value === "string" ? `"${value}"` : String(value));
  const lines = Object.entries(settings).filter(([name]) => name !== "TARGET").map(([name, value]) => {
    const line = `${name} = ${python(value)}`;
    return value === DEFAULTS[name] ? line : html("mark", { textContent: `${line}  # was ${python(DEFAULTS[name])}` });
  });
  $("#settings-code").replaceChildren(...lines.flatMap((line) => [line, "\n"]));
  setText("#settings-note", settings.TARGET === DEFAULTS.TARGET ? ""
    : `On this page you explain “${targetName()}”. The Python project always explains “sidewalk”, so TARGET has no line in config.py.`);
}
for (const id of ["#open-settings", "#open-settings-2"])
  $(id).addEventListener("click", () => { showSettingsAsCode(); setText("#copy-settings", "Copy"); $("#settings").showModal(); });
$("#copy-settings").addEventListener("click", async () => {
  const code = $("#settings-code");
  try {
    await navigator.clipboard.writeText(code.textContent);
    setText("#copy-settings", "Copied");
  } catch { // some browsers do not allow it: mark the text, so that the reader can copy it
    getSelection().selectAllChildren(code);
    setText("#copy-settings", "Marked, now copy it");
  }
});
$("#reset-settings").addEventListener("click", async () => {
  await change({ ...DEFAULTS });
  showSettingsAsCode();
});

// ---------- the live model ----------

function showLive() {
  const { live, running, problem } = state;
  const isBusy = Boolean(running);
  const steps = { places: "step 3", shap: "step 4: SHAP", curves: "step 5: the test", margins: "step 6: region R hidden" };
  const texts = {
    off: null, // the text that is already on the page
    loading: `Loading the live model: ${percent(state.loaded)}. The next time it starts within seconds.`,
    on: isBusy ? `Calculating ${steps[running.name]}, ${number(running.done)} of ${number(running.total)} masked copies.`
      : `The live model runs on your ${model.device === "webgpu" ? "graphics card" : "processor"}, about ${Math.round(model.msPerCopy ?? 0)} ms per masked copy. Now change any setting below, or hide patches in step 3.`,
    failed: `The live model could not start: ${problem}. The results prepared with Python still work.`,
  };
  if (texts[live]) setText("#live-text", texts[live]);
  $("#live-text").ariaBusy = String(live === "loading" || isBusy); // screen readers wait until the numbers rest
  $("#live-progress").hidden = live !== "loading" && !isBusy;
  $("#live-progress").value = live === "loading" ? state.loaded : isBusy ? running.done / running.total : 0;
  $("#live-button").disabled = live === "loading";
  setText("#live-button", live === "on" ? (isBusy ? "Stop" : "Calculate all steps here") : live === "failed" ? "Try again" : "Start the live model");
  if (live === "on" && problem) setText("#live-text", `The calculation stopped: ${problem}`);
}
$("#live-button").addEventListener("click", () => {
  if (state.live !== "on") startLive();
  else if (state.running) cancel();
  else runAll();
});
document.addEventListener("click", ({ target }) => { if (target.closest("[data-start-live]")) startLive(); });

// ---------- the workflow at the top ----------

function showWorkflow() {
  const { photo, scene, running } = state;
  const { pixels, classes } = photo;
  const lines = outline(scene.regionPixels);
  const places = result("places"), shap = result("shap"), curves = result("curves")?.curves, margins = result("margins");
  const all = fOfPhoto(), at = Math.round(settings.HIDDEN_AREA / AREAS[1]);
  const sum = (list) => list.reduce((total, value) => total + value, 0);
  const dropOf = (key) => (curves[key].deletion[0] - curves[key].deletion[at]).toFixed(2);

  draw($("#flow1"), pixels);
  draw($("#flow2"), pixels, { strength: 0.62, tint: (i) => colourOfClass(classes[cellOf(i) * 3]) });
  draw($("#flow3"), pixels, { lines: [patchBorders(scene.patches), ...lines] });
  draw($("#flow4"), pixels, shap ? { ...heatmap(scene.patches, shap.values), lines } : { grey: true });
  draw($("#flow6"), maskedPhoto(pixels, scene.hidden, scene.rings, ringMasks()[0]), { lines });
  if (curves) lineChart($("#flow5"), {
    label: "Curves of the test",
    small: true,
    height: Math.max($("#flow5").clientHeight, 60),
    series: step5.SERIES.map(({ key, name, colour }) => ({ name, colour: key === "shap" ? colour : "#93a3c4", points: AREAS.map((area, i) => [area, curves[key].deletion[i]]) })),
    x: { min: 0, max: 1, format: String },
    y: { min: 0, max: 1 },
  });
  else noChart($("#flow5"));

  const isMissing = "no result for these settings yet";
  setText("#flow1-out", `${photo.title}, 512 × 512 pixels`);
  setText("#flow2-out", `${percent(scene.regionShare)} of it is “${targetName()}”`);
  setText("#flow3-out", `Score ${all?.toFixed(2) ?? "not known yet"}, ${scene.nPatches} patches`);
  setText("#flow4-out", shap ? `${shap.orders.length} random orders, one value per patch` : isMissing);
  setText("#flow5-out", curves ? `Hide SHAP’s top ${percent(AREAS[at])}: the score falls by ${dropOf("shap")}. Random patches: ${dropOf("random")}` : isMissing);
  setText("#flow6-out", shap ? `${percent(creditByPlace(shap.values, scene.sizes, scene.places)[0].credit / sum(shap.values))} of the credit is on the “${targetName()}” itself.${margins ? ` Without it, the score is ${margins.f[0].toFixed(2)}` : ""}` : isMissing);

  const ready = { step3: places, step4: shap, step5: curves, step6: shap && margins };
  for (const link of $$(".bar nav a")) {
    const step = link.hash.slice(1), isReady = !(step in ready) || Boolean(ready[step]);
    link.classList.toggle("missing", !isReady);
    link.title = isReady ? "" : running ? "This step is being calculated" : "No result for these settings yet";
  }
}

// ---------- show everything ----------

// Every step with the things it depends on. It is drawn again only if one of them has changed.
const PARTS = [
  [step1.show, () => [state.photo]],
  [step2.show, () => [state.photo]],
  [step3.show, () => [state.scene, result("places"), state.live]],
  [step4.show, () => [state.scene, result("places"), result("shap")]],
  [step5.show, () => [state.scene, result("shap"), result("curves"), settings.N_RANDOM, settings.HIDDEN_AREA]],
  [step6.show, () => [state.scene, result("places"), result("shap"), result("margins")]],
  [showWorkflow, () => [state.scene, result("places"), result("shap"), result("curves"), result("margins"), settings.HIDDEN_AREA, state.running?.name]],
];
const drawn = new Map();

on("change", () => {
  showLive();
  if (!state.scene) return;
  showSettings();
  $$("[data-target]").forEach((node) => { node.textContent = targetName(); });
  for (const [show, dependsOn] of PARTS) {
    const now = dependsOn(), before = drawn.get(show);
    if (before && now.every((value, i) => value === before[i])) continue;
    drawn.set(show, now);
    show();
  }
  showProgress();
  runChecks();
  remember();
});
on("progress", () => { showLive(); if (state.scene) showProgress(); });

function showProgress() {
  step4.showProgress();
  step5.showProgress();
  step6.showProgress();
}

// Mark the step on the screen in the bar at the top
const visibleStep = new IntersectionObserver((entries) => {
  for (const { target, isIntersecting } of entries) {
    const link = $(`.bar nav a[href="#${target.id}"]`);
    if (isIntersecting) link.setAttribute("aria-current", "true");
    else link.removeAttribute("aria-current");
  }
}, { rootMargin: "-30% 0px -65% 0px" });
$$(".step").forEach((section) => visibleStep.observe(section));

// The Python code of every step
const REPOSITORY = "https://github.com/Deniston-Antony/XAI_BlackBoxModel_platform_path_detection/blob/main/";
function showCode(code) {
  for (const [step, parts] of Object.entries(code))
    $(`details.code[data-step="${step}"]`).append(html("summary", { textContent: "The Python code of this step" }),
      ...parts.flatMap(({ file, line, end, source }) => [
        html("p", {}, html("a", { href: `${REPOSITORY}${file}#L${line}-L${end}`, textContent: file }), `, line ${line}`),
        html("pre", { textContent: source, tabIndex: 0 })]));
}

// ---------- start ----------

try {
  const photo = recall();
  const [examples, study, code] = await Promise.all(["data/photos.json", "data/study.json", "data/code.json"].map(readJson));
  for (const step of [step1, step2, step4, step5, step6]) step.showStudy(study);
  showCode(code);
  const buttons = examples.map((entry) => addPhotoButton({ ...entry, picture: `data/photos/${entry.id}_small.webp` }, () => loadExample(entry)));
  (buttons.find((button) => button.value === photo) ?? buttons[0]).click();
} catch (error) { showError(error); }
