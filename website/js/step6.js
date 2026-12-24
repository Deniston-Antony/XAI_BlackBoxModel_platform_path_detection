// Step 6: surface or surroundings?

import { barRows, legend, lineChart, noChart } from "./charts.js";
import { colourOfObject } from "./classes.js";
import { draw, outline } from "./draw.js";
import { creditByObject, creditByPlace, MARGINS, ringMasks } from "./evaluate.js";
import { maskedPhoto } from "./image.js";
import { fOfPhoto, result, state } from "./project.js";
import { $, areaPercent, chosen, mean, onChoice, percent, rgb, setText, showRun, targetName } from "./ui.js";

const Y = { min: 0, max: 1, ticks: [0, 0.5, 1], format: (value) => value.toFixed(1) };

// ---------- hide region R and a margin around it ----------

function showMargin() {
  const { photo, scene } = state;
  const without = chosen("view6") === "without", step = Number($("#margin").value) / MARGINS[1];
  const mask = ringMasks()[without ? step : MARGINS.length];
  draw($("#margin-picture"), maskedPhoto(photo.pixels, scene.hidden, scene.rings, mask), { lines: without ? outline(scene.regionPixels) : [] });
  $("#margin-setting").hidden = !without;
  setText('output[for="margin"]', `${MARGINS[step]} px`);

  const margins = result("margins"), all = fOfPhoto();
  const hidden = scene.rings.reduce((sum, ring) => sum + (mask[ring] ? 0 : 1), 0) / scene.rings.length;
  const f = without ? margins?.f[step] : margins?.only;
  setText("#margin-read", f === undefined || all === undefined ? "f is not known for these settings yet."
    : `f = ${f.toFixed(2)}, with ${percent(hidden)} of the photo hidden. `
      + (without ? `So ${percent(f / all)} of the score is left without the “${targetName()}”${step ? ` and ${MARGINS[step]} pixels around it` : ""}.`
        : `The “${targetName()}” alone keeps ${percent(f / all)} of the score.`));
  const isKnown = Boolean(margins) && all !== undefined;
  $("#margin-legend").hidden = !isKnown;
  const series = [
    { name: "without region R and the margin", colour: "#f47230", points: isKnown && MARGINS.map((margin, i) => [margin, margins.f[i]]) },
    { name: "everything visible", colour: "#8a8a8a", points: MARGINS.map((margin) => [margin, all]) },
  ];
  legend($("#margin-legend"), series);
  if (isKnown) lineChart($("#margin-chart"), {
    label: "The score f against the margin around region R that is hidden too",
    height: 230,
    series,
    x: { min: 0, max: 96, ticks: [0, 32, 64, 96], format: (margin) => `${margin} px`, label: "hidden margin around region R" },
    y: Y,
    marker: without ? MARGINS[step] : null,
    onPick: without ? (margin) => { $("#margin").value = margin; showMargin(); } : null,
  });
  else noChart($("#margin-chart"));
  showProgress();
}
$("#margin").addEventListener("input", showMargin);
onChoice("view6", showMargin);
export const showProgress = () => showRun("margins");

// ---------- where the credit falls ----------

export function show() {
  showMargin();
  const values = result("shap")?.values, { scene } = state;
  if (!values) {
    noChart($("#objects"), "Run SHAP in step 4 first.");
    return noChart($("#places"));
  }
  const total = values.reduce((sum, value) => sum + value, 0);
  const row = ({ name, credit, area }, colour) =>
    ({ name, value: credit / total, note: `${areaPercent(area)} of the photo`, colour: "var(--orange)", swatch: colour && rgb(colour) });
  const objects = creditByObject(values, scene.patches, scene.classPerPixel)
    .filter(({ area }) => area > 0.001).sort((a, b) => b.credit - a.credit).map((part) => row(part, colourOfObject(part.name)));
  const places = creditByPlace(values, scene.sizes, scene.places)
    .map((part, k) => row({ ...part, name: ["Patches on region R", "Patches at its edge", "Patches away from it"][k] }));
  const all = [...objects, ...places].map(({ value }) => value);
  const scale = { max: Math.max(...all), min: Math.min(...all, 0), format: percent };
  barRows($("#objects"), objects, scale);
  barRows($("#places"), places, scale);
}

// ---------- the study ----------

// Bars for groups of patches: the mean credit of 30 photos with its 95% interval
function showCredit(host, groups, look) {
  const total = Object.values(groups).reduce((sum, { credit }) => sum + mean(credit), 0);
  const rows = Object.entries(groups).map(([name, { credit, area }]) => {
    const centre = mean(credit);
    const spread = Math.sqrt(credit.reduce((sum, value) => sum + (value - centre) ** 2, 0) / (credit.length - 1));
    const margin = (1.96 * spread) / Math.sqrt(credit.length);
    return { value: centre / total, low: (centre - margin) / total, high: (centre + margin) / total, note: `${areaPercent(mean(area))} of the photos`, colour: "var(--orange)", ...look(name) };
  });
  barRows(host, rows, { max: Math.max(...rows.map(({ high }) => high)), min: Math.min(...rows.map(({ low }) => low), 0), format: percent });
}

export function showStudy({ objects, places, margins, f_photo }) {
  const byCredit = Object.entries(objects).sort(([, a], [, b]) => mean(b.credit) - mean(a.credit));
  showCredit($("#study-objects"), Object.fromEntries(byCredit), (name) => ({ name, swatch: rgb(colourOfObject(name)) }));
  showCredit($("#study-places"), places, (name) => ({ name: `Patches ${name}` }));

  const all = mean(f_photo);
  const series = [["blur", "hidden with a blur", "#f47230"], ["mean colour", "hidden with the mean colour", "#4d4d4d"]].map(([look, name, colour]) => ({
    name, colour, dots: true,
    points: margins.filter((row) => row.look === look && row.shown.startsWith("without")).map((row) => [Number(row.shown.split(" ").at(-1)), row.f]),
  }));
  series.push({ name: "everything visible", colour: "#8a8a8a", points: series[0].points.map(([margin]) => [margin, all]) });
  legend($("#study-margins-legend"), series);
  lineChart($("#study-margins"), {
    label: "Mean score f of 30 photos against the hidden margin around the sidewalk",
    height: 280,
    series,
    x: { min: 0, max: 64, ticks: [0, 16, 32, 64], format: (margin) => `${margin} px`, label: "hidden margin around the sidewalk" },
    y: { min: 0, max: 0.8, ticks: [0, 0.4, 0.8], format: (value) => value.toFixed(1) },
  });
}
