// Step 4: SHAP. First by hand with three players, then one order step by step, then the heatmap.

import { barRows, html, legend, lineChart, noChart } from "./charts.js";
import { draw, heatmap, outline, patchBorders, patchOutline, pointAt } from "./draw.js";
import { placeMasks } from "./evaluate.js";
import { maskedPhoto } from "./image.js";
import { fromHighest } from "./numpy.js";
import { nOrders, result, settings, state } from "./project.js";
import { shapValues } from "./shap.js";
import { $, chosen, number, onChoice, patchName, percent, setText, showRun, signed } from "./ui.js";

const picture = (visible) => maskedPhoto(state.photo.pixels, state.scene.hidden, state.scene.patches, visible);

// ---------- by hand: three players, eight photos, six orders ----------

const PLAYERS = ["on", "at its edge", "away"];
const ORDERS = [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]];
let answers; // the model's f for the 8 ways to show or hide the players
let numbers; // the same, with the reader's changes

function showCoalitions() {
  const masks = placeMasks(state.scene.places);
  $("#coalitions").replaceChildren(...masks.map((mask, k) => {
    const canvas = html("canvas");
    draw(canvas, picture(mask), { lines: outline(state.scene.regionPixels) });
    const names = PLAYERS.filter((_, player) => (k >> player) & 1);
    const input = html("input", { type: "number", min: 0, max: 1, step: 0.01, disabled: !numbers });
    if (numbers) input.value = numbers[k].toFixed(3);
    input.addEventListener("input", () => {
      if (!(input.valueAsNumber >= 0 && input.valueAsNumber <= 1)) return;
      numbers[k] = input.valueAsNumber;
      input.classList.toggle("changed", input.value !== answers[k].toFixed(3));
      $("#orders-reset").hidden = false;
      showOrders();
    });
    const name = k === 0 ? "everything hidden" : k === 7 ? "everything visible" : names.join(" + ");
    return html("label", {}, canvas, html("span", { textContent: name }), input);
  }));
}

function showOrders() {
  if (!numbers) {
    $("#orders").replaceChildren();
    return setText("#orders-sum", "Start the live model to get the eight numbers for these settings.");
  }
  const rows = ORDERS.map((order) => { // what each player earns when it joins
    const earned = [0, 0, 0];
    let present = 0;
    for (const player of order) {
      earned[player] = numbers[present | (1 << player)] - numbers[present];
      present |= 1 << player;
    }
    return earned;
  });
  const values = [0, 1, 2].map((player) => rows.reduce((sum, row) => sum + row[player] / 6, 0));
  const cells = (row) => row.map((value) => html("td", { textContent: signed(value) }));
  $("#orders").replaceChildren(
    html("thead", {}, html("tr", {}, html("th", { textContent: "Who joins first, second, third" }), ...PLAYERS.map((name) => html("th", { textContent: `“${name}” earns` })))),
    html("tbody", {}, ...ORDERS.map((order, i) => html("tr", {}, html("td", { textContent: order.map((player) => PLAYERS[player]).join(", ") }), ...cells(rows[i])))),
    html("tfoot", {}, html("tr", {}, html("td", { textContent: "Mean = Shapley value" }), ...cells(values))));
  setText("#orders-sum", `Together: ${values.map((value) => value.toFixed(2)).join(" + ").replaceAll("+ -", "− ")} = ${(numbers[7] - numbers[0]).toFixed(2)}. `
    + "This is f with everything visible minus f with everything hidden. Nothing is lost, whatever numbers you enter.");
}

$("#orders-reset").addEventListener("click", () => {
  numbers = [...answers];
  $("#orders-reset").hidden = true;
  showCoalitions();
  showOrders();
});

// ---------- one random order, step by step ----------

let position = null, timer = null;
const shapSoFar = () => (state.running?.name === "shap" && state.running.partial) || result("shap");

function visibleAt(order, step) { // the first half reveals the patches, the second half hides them again
  const isHiding = step > order.length;
  const visible = new Uint8Array(order.length).fill(isHiding ? 1 : 0);
  for (const patch of order.slice(0, isHiding ? step - order.length : step)) visible[patch] = isHiding ? 0 : 1;
  return visible;
}

// The drop-down with the orders. The reader's choice stays while SHAP adds more orders.
function listOrders(count) {
  const select = $("#order"), chosenOrder = Math.max(select.selectedIndex, 0);
  if (select.options.length === count) return;
  select.replaceChildren(...Array.from({ length: count }, (_, k) => new Option(`${k + 1} of ${count}`, k)));
  select.selectedIndex = Math.min(chosenOrder, count - 1);
}

function showPlayer() {
  const shap = shapSoFar();
  for (const id of ["#play", "#step-on", "#step-back", "#position", "#order"]) $(id).disabled = !shap;
  listOrders(shap?.orders.length ?? nOrders());
  if (!shap) {
    stop();
    draw($("#player"), state.photo.pixels, { grey: true });
    setText("#player-text", "There is no result for these settings yet. Run SHAP below.");
    return noChart($("#player-chart"));
  }
  const chosenOrder = $("#order").selectedIndex;
  const order = shap.orders[chosenOrder], f = shap.scores[chosenOrder], n = order.length;
  position = Math.min(position ?? Math.round(n * 0.4), 2 * n);
  $("#position").max = 2 * n;
  $("#position").value = position;

  const patch = position > 0 ? order[(position - 1) % n] : null;
  const lines = [...outline(state.scene.regionPixels)];
  if (patch !== null) lines.push(patchOutline(state.scene.patches, patch));
  draw($("#player"), picture(visibleAt(order, position)), { lines });

  const before = f[position - 1], now = f[position], appears = position <= n;
  setText("#player-text", patch === null ? `Everything is hidden: f = ${now.toFixed(3)}. Press Play.`
    : `Step ${position} of ${2 * n}. ${patchName(patch)}, ${appears ? "appears" : "disappears"}: f goes from ${before.toFixed(3)} to ${now.toFixed(3)}. `
      + `The patch earns ${signed(appears ? now - before : before - now, 3)}.`);
  lineChart($("#player-chart"), {
    label: "The score f while the patches appear and disappear",
    height: 230,
    series: [{ name: "f", colour: "#f47230", points: f.map((value, i) => [i, value]) }],
    x: { min: 0, max: 2 * n, ticks: [0, n, 2 * n], format: (i) => (i === n ? "all visible" : i === 0 ? "all hidden" : i === 2 * n ? "hidden again" : `step ${i}`), label: "patches appear, then disappear in the same order" },
    y: { min: 0, max: 1, ticks: [0, 0.5, 1], format: (value) => value.toFixed(1) },
    marker: position,
    onPick: (at) => { stop(); position = at; showPlayer(); },
  });
}

function stop() {
  clearInterval(timer);
  timer = null;
  setText("#play", "Play");
}
$("#play").addEventListener("click", () => {
  if (timer) return stop();
  const last = Number($("#position").max);
  if (position >= last) position = 0;
  setText("#play", "Pause");
  timer = setInterval(() => {
    position++;
    showPlayer();
    if (position >= Number($("#position").max)) stop();
  }, 90);
});
const moveTo = (step) => { stop(); position = Math.min(Math.max(step, 0), Number($("#position").max)); showPlayer(); };
$("#step-on").addEventListener("click", () => moveTo(position + 1));
$("#step-back").addEventListener("click", () => moveTo(position - 1));
$("#position").addEventListener("input", (event) => moveTo(Number(event.target.value)));
$("#order").addEventListener("change", () => moveTo(0));

// ---------- the heatmap ----------

let pointed = null;
const valuesSoFar = () => {
  const shap = shapSoFar();
  return shap?.values ?? (shap && shapValues(shap.orders.slice(0, shap.scores.length), shap.scores));
};

function paintHeatmap() {
  const { photo, scene } = state;
  const values = valuesSoFar();
  const lines = [...outline(scene.regionPixels)];
  if (chosen("view4") === "heatmap") lines.unshift(patchBorders(scene.patches));
  if (pointed !== null) lines.push(patchOutline(scene.patches, pointed));
  const look = !values ? { grey: true } : chosen("view4") === "heatmap" ? heatmap(scene.patches, values) : {};
  draw($("#heatmap"), photo.pixels, { ...look, lines });
}
onChoice("view4", paintHeatmap);

function describe(patch) {
  const value = valuesSoFar()?.[patch];
  if (value === undefined) return `${patchName(patch)}. There is no heatmap for these settings yet.`;
  return `${patchName(patch)}: SHAP value ${signed(value, 3)}. It ${value >= 0 ? "supports" : "opposes"} the label, and ${percent(state.scene.inRegion[patch])} of it lies in region R.`;
}
pointAt($("#heatmap"), {
  onPoint(i) {
    if (state.scene.patches[i] === pointed) return;
    pointed = state.scene.patches[i];
    setText("#heatmap-read", describe(pointed));
    paintHeatmap();
  },
  onLeave() {
    pointed = null;
    showCaption();
    paintHeatmap();
  },
});

function showCaption() {
  const { running } = state;
  setText("#heatmap-read", running?.name === "shap"
    ? `After ${running.partial?.scores.length ?? 0} of ${nOrders()} random orders. The picture settles as more orders are added.`
    : result("shap") ? "Point at a patch to see its SHAP value." : "There is no heatmap for these settings yet.");
}

function showStrongest() {
  const values = valuesSoFar();
  if (!values) return noChart($("#strongest"), "There are no SHAP values for these settings yet.");
  const strongest = fromHighest(values).slice(0, 7);
  barRows($("#strongest"), strongest.map((patch) => ({
    name: patchName(patch),
    value: values[patch],
    colour: "var(--orange)",
    onHover: (isOver) => { pointed = isOver ? patch : null; paintHeatmap(); },
  })), { max: Math.max(values[strongest[0]], 0.001), format: (value) => signed(value) });
}

// ---------- everything together ----------

export function show() {
  const { nPatches } = state.scene;
  const list = result("places")?.list;
  const model = list?.map(({ f }) => Math.round(f * 1000) / 1000); // three digits, as shown
  if (JSON.stringify(model) !== JSON.stringify(answers) || !numbers || !$("#coalitions").children.length) {
    answers = model;
    numbers = model && [...model];
    $("#orders-reset").hidden = true;
  }
  const shown = [state.scene, numbers];
  if (shown.some((value, i) => value !== lastShown[i])) { // keeps the reader's changes otherwise
    lastShown = shown;
    showCoalitions();
    showOrders();
  }

  setText("[data-patches]", nPatches);
  setText("[data-orders]", nOrders());
  let digits = 0; // of 1 x 2 x 3 x ... x patches
  for (let i = 2; i <= nPatches; i++) digits += Math.log10(i);
  $("#possible-orders").replaceChildren("10", html("sup", { textContent: Math.round(digits) }));

  drawnOrders = null;
  showProgress();
}

let lastShown = [], drawnOrders = null;
export function showProgress() {
  showRun("shap");
  const orders = shapSoFar()?.scores.length ?? 0;
  if (orders === drawnOrders) return;
  drawnOrders = orders; // draw again after every random order while SHAP runs
  showPlayer();
  paintHeatmap();
  showCaption();
  showStrongest();
}

// The pilot of the study: do two runs agree?
export function showStudy({ budget }) {
  const series = [["Permutation SHAP", "#f47230"], ["Kernel SHAP", "#4d4d4d"]].map(([name, colour]) => {
    const points = budget.filter((row) => row.estimator === name).map((row) => [row.copies, row.agreement]);
    return { name, colour, points, dots: true, endLabel: points.at(-1)[1].toFixed(2) };
  });
  lineChart($("#budget"), {
    label: "Agreement of two SHAP runs for 250, 500 and 1000 masked copies",
    height: 270,
    series,
    x: { min: 200, max: 1000, ticks: [250, 500, 1000], format: number, label: "masked copies per photo" },
    y: { min: 0, max: 1, ticks: [0, 0.5, 1], format: (value) => value.toFixed(1) },
    title: (copies) => `${number(copies)} copies, agreement of two runs`,
  });
  legend($("#budget-legend"), series);
}
