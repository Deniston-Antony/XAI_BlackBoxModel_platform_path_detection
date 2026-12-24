// Step 3: the score f and the patches. The reader hides patches and sees f change.

import { CLASS_NAMES, colourOfClass } from "./classes.js";
import { SIDEWALK } from "./config.js";
import { cellOf, draw, outline, patchBorders, patchOutline, pointAt } from "./draw.js";
import { segmentMasked } from "./engine.js";
import { placeMasks } from "./evaluate.js";
import { maskedPhoto } from "./image.js";
import { askModel, classShares, fOfPhoto, knownAnswer, result, settings, state } from "./project.js";
import { $, $$, chosen, onChoice, patchName, percent, setText } from "./ui.js";

const HINT = "Click or tap a patch to hide it. The white outline is region R.";
let visible, patchesOfMask; // which patches are visible, and the patches this belongs to
let pointed = null; // the patch under the pointer
let labels = null; // the model's labels of the half-hidden photo

const everything = () => new Uint8Array(state.scene.nPatches).fill(1);

function paint() {
  const { photo, scene } = state;
  const picture = maskedPhoto(photo.pixels, scene.hidden, scene.patches, visible);
  const lines = [patchBorders(scene.patches), ...outline(scene.regionPixels)];
  if (pointed !== null) lines.push(patchOutline(scene.patches, pointed));
  const showLabels = chosen("view3") === "labels" && labels;
  draw($("#patches"), picture, { lines, strength: 0.62, tint: showLabels ? (i) => colourOfClass(labels[cellOf(i) * 3]) : undefined });
}

// Shows f for the current mix of patches. If the page does not know it yet, it asks the live model.
let questions = 0;
async function showScore() {
  const question = ++questions, isUntouched = visible.every(Boolean), isLive = state.live === "on";
  labels = isUntouched ? state.photo.classes : null;
  paint();
  try {
    const answer = knownAnswer(visible) ?? (isLive ? await askModel(visible) : undefined);
    if (question !== questions) return; // the reader has gone on
    showAnswer(answer, isUntouched);
    if (isUntouched || chosen("view3") !== "labels") return;
    if (!isLive) return setText("#patches-read", "Start the live model to see its labels for a half-hidden photo.");
    const { classes } = await segmentMasked(state.scene.forModel, visible);
    if (question !== questions) return;
    labels = classes;
    paint();
  } catch (error) {
    if (question === questions) setText("#f-text", `The live model could not answer: ${error.message}`);
  }
}
onChoice("view3", showScore);

function showAnswer(answer, isUntouched) {
  const all = fOfPhoto(), nothing = result("places")?.list[0].f;
  $("#f-now").textContent = answer ? answer.f.toFixed(3) : "?";
  $("#meter span").style.width = percent(answer?.f ?? 0);
  $("#meter i").style.left = `calc(${percent(all ?? 0)} - 2px)`;
  if (!answer) return setText("#f-text", "Start the live model at the top of the page to get f for this mix.");
  const says = answer.says.slice(0, 3).map(([label, share]) => `${CLASS_NAMES[label]} ${percent(share)}`).join(", ");
  setText("#f-text", `In region R the model now says: ${says}.`
    + (isUntouched || nothing === undefined ? "" : ` With everything visible f is ${all.toFixed(3)}, with everything hidden ${nothing.toFixed(3)}.`));
}

pointAt($("#patches"), {
  onPoint(i) {
    const { patches, inRegion } = state.scene;
    if (patches[i] === pointed) return;
    pointed = patches[i];
    const share = inRegion[pointed];
    setText("#patches-read", `${patchName(pointed)}: ${visible[pointed] ? "visible" : "hidden"}, `
      + `${share === 0 ? "outside region R" : `${percent(share)} in region R`}. Click to ${visible[pointed] ? "hide" : "show"} it.`);
    paint();
  },
  onLeave() {
    pointed = null;
    setText("#patches-read", HINT);
    paint();
  },
  onPick(i) {
    const patch = state.scene.patches[i];
    visible[patch] = 1 - visible[patch];
    pointed = null;
    setText("#patches-read", `${patchName(patch)}, is now ${visible[patch] ? "visible" : "hidden"}. Click again to ${visible[patch] ? "hide" : "show"} it.`);
    showScore();
  },
});

const presets = {
  all: everything,
  none: () => everything().fill(0),
  without: () => placeMasks(state.scene.places)[6], // all but the patches on region R
  only: () => placeMasks(state.scene.places)[1],
  random: () => everything().map(() => (Math.random() < 0.5 ? 1 : 0)),
};
$$("[data-preset]").forEach((button) => button.addEventListener("click", () => {
  visible = presets[button.dataset.preset]();
  setText("#patches-read", HINT);
  showScore();
}));

export function show() {
  if (patchesOfMask !== state.scene.patches) { // new patches, so the old choice makes no sense any more
    patchesOfMask = state.scene.patches;
    visible = everything();
    pointed = null;
    setText("#patches-read", HINT);
  }
  // The classes the reader can explain: everything the model sees in at least 1% of the photo
  const choices = classShares(state.photo).filter(([, share]) => share >= 0.01).map(([label]) => label);
  $("#TARGET").replaceChildren(...choices.map((label) => new Option(`${CLASS_NAMES[label]} (${label})`, label, false, label === settings.TARGET)));
  $("#target-note").hidden = choices.includes(SIDEWALK);
  showScore();
}
