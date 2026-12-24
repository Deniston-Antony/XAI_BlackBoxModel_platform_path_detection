// Step 5: test the explanation by hiding (or revealing) the top patches

import { dotChart, html, legend, lineChart, noChart } from "./charts.js";
import { draw, outline } from "./draw.js";
import { AREAS, masksAlong, patchOrders } from "./evaluate.js";
import { maskedPhoto } from "./image.js";
import { numpyRandom } from "./numpy.js";
import { result, settings, state } from "./project.js";
import { $, chosen, mean, onChoice, percent, setText, showRun, signed } from "./ui.js";

export const SERIES = [
  { key: "shap", name: "SHAP", colour: "#f47230" },
  { key: "region", name: "Region R first", colour: "#4d4d4d" },
  { key: "random", name: "Random", colour: "#8a8a8a" },
];
const areaIndex = () => Math.round(settings.HIDDEN_AREA / AREAS[1]);
const isDeletion = () => chosen("test") === "deletion";
const Y = { min: 0, max: 1, ticks: [0, 0.5, 1], format: (value) => value.toFixed(1) };
let study;

export function show() {
  const { photo, scene } = state;
  const shap = result("shap"), curves = result("curves")?.curves;
  const test = chosen("test"), at = areaIndex();
  const values = shap?.values ?? new Float64Array(scene.nPatches);
  const orders = patchOrders(values, scene.inRegion, 1, settings.SEED);

  setText("#area-name", isDeletion() ? "Share of the photo to hide" : "Share of the photo to reveal");
  for (const { key } of SERIES) {
    const mask = masksAlong(orders[key][0], scene.sizes, isDeletion())[at];
    const known = key !== "shap" || shap;
    draw($(`#hide-${key}`), known ? maskedPhoto(photo.pixels, scene.hidden, scene.patches, mask) : photo.pixels,
      { grey: !known, lines: outline(scene.regionPixels) });
    const f = curves?.[key][test][at], start = curves?.[key].deletion[0];
    setText(`#f-${key}`, !known ? "Run SHAP in step 4 first."
      : f === undefined ? "f is not known yet."
        : `f = ${f.toFixed(2)}` + (isDeletion() ? `, a drop of ${(start - f).toFixed(2)}` : "") + (key === "random" ? ` (mean of ${settings.N_RANDOM})` : ""));
  }

  setText("#curves-title", isDeletion() ? "Hide the top patches first: the faster f falls, the better" : "Reveal the top patches first: the faster f rises, the better");
  legend($("#curves-legend"), SERIES);
  $("#curves-hint").hidden = !curves;
  if (curves) lineChart($("#curves"), {
    label: `The score f against the share of the photo that is ${isDeletion() ? "hidden" : "visible"}`,
    height: 300,
    series: SERIES.map(({ key, name, colour }) => ({ name, colour, points: AREAS.map((area, i) => [area, curves[key][test][i]]) })),
    x: { min: 0, max: 1, ticks: [0, 0.25, 0.5, 0.75, 1], format: (area) => percent(area), label: `share of the photo ${isDeletion() ? "hidden" : "visible"}` },
    y: Y,
    marker: AREAS[at],
    onPick: chooseArea,
    title: (area) => `${percent(area)} ${isDeletion() ? "hidden" : "visible"}`,
  });
  else noChart($("#curves"), "There are no curves for these settings yet.");
  showProgress();
  if (study) showStudyAtArea();
}
onChoice("test", show);
export const showProgress = () => showRun("curves");

function chooseArea(area) {
  const slider = $("#HIDDEN_AREA");
  if (Math.abs(slider.value - area) < 1e-9) return;
  slider.value = area;
  slider.dispatchEvent(new Event("input"));
}

// ---------- the 30 photos of the study ----------

// Paired difference with a 95% bootstrap interval, as compare() in step5_test_explanations.py
function compare(first, second) {
  const differences = first.map((value, i) => value - second[i]);
  const random = numpyRandom(0);
  const means = Array.from({ length: 4000 }, () => mean(differences.map(() => differences[random.upTo(differences.length - 1)]))).sort((a, b) => a - b);
  return { mean: mean(differences), low: means[100], high: means[3899], wins: differences.filter((d) => d > 0).length };
}

function showStudyAtArea() {
  const at = areaIndex(), test = chosen("test");
  // Deletion: how far f falls. Insertion: how high f is.
  const numbers = Object.fromEntries(SERIES.map(({ key }) =>
    [key, study.curves[key][test].map((curve) => (isDeletion() ? curve[0] - curve[at] : curve[at]))]));
  const area = percent(AREAS[at]), what = isDeletion() ? "Drop in f" : "Score f";
  const toRandom = compare(numbers.shap, numbers.random), toRegion = compare(numbers.shap, numbers.region);

  const isClear = toRandom.low > 0;
  setText("#study-title", at === 0 || at === AREAS.length - 1 ? "In the study: at this end all three orders are the same"
    : isClear ? `In the study: SHAP beats random patches on ${toRandom.wins} of 30 photos` : "In the study: no clear difference to random patches here");
  setText("#study-text", `The same test with ${area} of each photo ${isDeletion() ? "hidden" : "visible"}. “Region R first” is the harder opponent: it is the guess anyone would make without SHAP.`);
  const interval = ({ mean: value, low, high }) => html("b", { textContent: `${signed(value)} (${signed(low)} to ${signed(high)})` });
  $("#study-table").replaceChildren(
    html("thead", {}, html("tr", {}, ...["Patches chosen by", what, "SHAP is better by"].map((name) => html("th", { textContent: name })))),
    html("tbody", {}, ...SERIES.map(({ key, name }) => html("tr", {}, html("td", { textContent: name }), html("td", {}, html("b", { textContent: mean(numbers[key]).toFixed(2) })),
      html("td", {}, key === "shap" ? "" : interval(key === "random" ? toRandom : toRegion))))));
  setText("#study-note", "Mean of 30 photos, with 95% intervals. If an interval includes 0, the difference may be chance.");

  const byShap = study.photos.map((title, i) => ({ title, values: Object.fromEntries(SERIES.map(({ key, name }) => [name, numbers[key][i]])) }))
    .sort((a, b) => b.values.SHAP - a.values.SHAP);
  const lowest = Math.min(0, ...Object.values(numbers).flat()); // f can also rise when patches are hidden
  legend($("#study-legend"), SERIES);
  dotChart($("#study-dots"), {
    label: `${what} for each of the 30 photos`,
    rows: byShap,
    series: [...SERIES].reverse(), // SHAP on top
    x: { min: lowest - 0.03, max: 1, ticks: [0, 0.25, 0.5, 0.75, 1], format: (value) => value.toFixed(2), exact: (value) => value.toFixed(3), label: `${what}, one row per photo` },
  });
}

export function showStudy(data) {
  study = data;
}
