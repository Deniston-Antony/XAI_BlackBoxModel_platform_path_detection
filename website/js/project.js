// The state of the page: one photo, the settings, and all results so far.
//
// Every result is stored under the settings it was made with. After a change, the page looks for
// results made with exactly the new settings, so it can never show an outdated one.

import { DEFAULTS, GRID, PATH, ROAD, SIDEWALK } from "./config.js";
import * as engine from "./engine.js";
import { AREAS, MARGINS, patchLabels, patchOrders, patchSizes, perPixel, placeMasks, placeOf, ringMasks, shareInRegion, testCurves } from "./evaluate.js";
import { explain } from "./shap.js";
import { countPatches } from "./superpixels.js";

// What the page shows now
export const settings = { ...DEFAULTS };
export const state = {
  photo: null, // { id, title, pixels, classes, probabilities, python }
  scene: null, // what follows from photo and settings without asking the model: patches, hidden version, region R
  running: null, // { name, done, total, partial } while the live model calculates
  live: "off", // the live model: off, loading, on, failed
  loaded: 0, // how much of the live model has arrived, 0 to 1
  problem: null, // the last error of the live model
};

// What the reader asked for last. The page switches to it as soon as patches and hidden version are ready,
// so photo, settings and patches always fit together.
export const wanted = { photo: null, settings: { ...DEFAULTS } };

// ---------- tell the page about changes ----------

const listeners = { change: [], progress: [] };
export const on = (event, listener) => listeners[event].push(listener);
const tell = (event) => listeners[event].forEach((listener) => listener());

// ---------- results, stored under their settings ----------

const SCORE = ["TARGET", "HIDDEN_LOOK", "BLUR_RADIUS"];
const SHAP = [...SCORE, "N_SUPERPIXELS", "SHAP_EVALUATIONS", "SEED"];
const DEPENDS_ON = {
  margins: SCORE, // step 6: f without region R and a margin around it
  places: [...SCORE, "N_SUPERPIXELS"], // steps 3 and 4: f for the 8 ways to show or hide three groups of patches
  shap: SHAP, // step 4
  curves: [...SHAP, "N_RANDOM"], // step 5
};
const results = new Map();

function keyOf(name, values = settings) {
  const used = DEPENDS_ON[name].map((setting) =>
    setting === "BLUR_RADIUS" && values.HIDDEN_LOOK !== "blur" ? "-" : values[setting]);
  return [name, state.photo.id, ...used].join("|");
}

// The result for the current settings, or undefined. result.source: "Python" or "this browser"
export const result = (name) => results.get(keyOf(name));

// Python's own result, if it has one for the current settings
export const pythonResult = (name) =>
  (keyOf(name) === keyOf(name, DEFAULTS) ? state.photo.python?.[name] : undefined);

function storePythonResults({ places, shap, curves, margins }) {
  const store = (name, data, values = DEFAULTS) => {
    const key = keyOf(name, values);
    if (!results.has(key)) results.set(key, { source: "Python", ...data });
  };
  store("places", { list: places });
  store("shap", { ...shap, copies: shap.scores.length * shap.scores[0].length });
  store("curves", { curves, copies: (2 + DEFAULTS.N_RANDOM) * AREAS.length * 2 });
  for (const [look, f] of Object.entries(margins))
    store("margins", { f: MARGINS.map((margin) => f[margin]), only: f.only }, { ...DEFAULTS, HIDDEN_LOOK: look });
}

// f of the untouched photo. It depends only on the photo and the class, not on patches or blur.
export const fOfPhoto = () =>
  result("places")?.list[7].f ?? (settings.TARGET === SIDEWALK ? state.photo.python?.f_photo : undefined);

// ---------- photo and settings ----------

export async function setPhoto(photo) {
  wanted.photo = photo;
  if (!photo.classes) Object.assign(photo, await engine.segmentPhoto(photo.pixels));
  if (wanted.photo === photo) await update();
}

// pause: a slider sends many changes, so wait until it rests
let timer;
export function change(changes, pause = 0) {
  Object.assign(wanted.settings, changes);
  clearTimeout(timer);
  return new Promise((resolve, reject) => { timer = setTimeout(() => update().then(resolve, reject), pause); });
}

let updates = 0;
async function update() {
  const { photo } = wanted, number = ++updates;
  if (!photo?.classes) return; // setPhoto() calls again when the labels are there
  const values = { ...wanted.settings, TARGET: classToExplain(photo, wanted.settings.TARGET) };
  const scene = await makeScene(photo, values.TARGET, values.N_SUPERPIXELS, values.HIDDEN_LOOK, values.HIDDEN_LOOK === "blur" ? values.BLUR_RADIUS : 0);
  if (number !== updates) return; // a newer change is on its way

  Object.assign(settings, values);
  Object.assign(state, { photo, scene });
  if (photo.python) storePythonResults(photo.python);
  if (state.running && state.running.key !== keyOf(state.running.name)) cancel();
  tell("change");
  if (state.live === "on") runQuickSteps();
}

// If the photo hardly shows the wanted class, take the sidewalk, the road, a path, or the largest class
function classToExplain(photo, target) {
  const visible = classShares(photo).filter(([, share]) => share >= 0.01).map(([label]) => label);
  return [target, SIDEWALK, ROAD, PATH, visible[0]].find((label) => visible.includes(label));
}

// How much of the photo each class covers: [class number, share], largest first
export function classShares({ classes }) {
  const shares = new Float64Array(256);
  for (let i = 0; i < classes.length; i += 3) shares[classes[i]] += 1 / (GRID * GRID);
  return [...shares.entries()].filter(([, share]) => share > 0).sort((a, b) => b[1] - a[1]);
}

// Remembers the last answer, because most changes leave patches, hidden version or region as they are
function remembering(calculate) {
  let last, answer;
  return (...input) => {
    if (!last || input.some((value, i) => value !== last[i])) [last, answer] = [input, calculate(...input)];
    return answer;
  };
}
const superpixels = remembering(engine.superpixels);
const hidePhoto = remembering(engine.hidePhoto);
const cellsOf = (classes, target) => Uint8Array.from({ length: GRID * GRID }, (_, cell) => classes[cell * 3] === target);
const findRegion = remembering(async (classes, target) => {
  const region = cellsOf(classes, target), regionPixels = perPixel(region);
  return { region, regionPixels, rings: await engine.findRings(regionPixels) };
});

const makeScene = remembering(async (photo, target, n, look, radius) => {
  const [patches, hidden, { region, regionPixels, rings }] = await Promise.all([
    superpixels(photo.pixels, n), hidePhoto(photo.pixels, look, radius), findRegion(photo.classes, target)]);
  const nPatches = countPatches(patches);
  const classPerPixel = perPixel(photo.classes.filter((_, i) => i % 3 === 0));
  const inRegion = shareInRegion(patches, nPatches, regionPixels);
  const forModel = { photo: photo.pixels, hidden, patches, region, target };
  return {
    patches, nPatches, hidden, regionPixels, rings, inRegion, classPerPixel,
    labels: patchLabels(patches, nPatches, classPerPixel),
    regionShare: region.reduce((sum, inside) => sum + inside, 0) / region.length,
    sizes: patchSizes(patches, nPatches),
    places: placeOf(inRegion),
    forModel,
    ringsForModel: { ...forModel, patches: rings },
  };
});

// ---------- calculate with the live model ----------

// How many masked copies a calculation needs
export function cost(name) {
  if (name === "places") return 8;
  if (name === "margins") return MARGINS.length + 1;
  if (name === "shap") return nOrders() * (2 * state.scene.nPatches + 1);
  const curves = (2 + settings.N_RANDOM) * AREAS.length * 2;
  return result("shap") ? curves : cost("shap") + curves; // the curves need SHAP values first
}
export const nOrders = () => Math.floor(settings.SHAP_EVALUATIONS / (2 * state.scene.nPatches + 1));

// score: masks -> { f, says } for each
const recipes = {
  places: async (score, scene) => ({ list: await score(placeMasks(scene.places)) }),
  margins: async (score, scene) => {
    const f = (await score(ringMasks(), scene.ringsForModel)).map((answer) => answer.f);
    return { f: f.slice(0, -1), only: f.at(-1) };
  },
  shap: (score, { nPatches }, job) => explain(onlyF(score), nPatches, settings.SHAP_EVALUATIONS, settings.SEED,
    (orders, scores) => { job.partial = { orders, scores }; tell("progress"); }),
  curves: async (score, { sizes, inRegion }) => {
    const orders = patchOrders(result("shap").values, inRegion, settings.N_RANDOM, settings.SEED);
    return { curves: await testCurves(onlyF(score), orders, sizes) };
  },
};
const onlyF = (score) => async (masks) => (await score(masks)).map((answer) => answer.f);

// Calculates one result for the current settings and says whether it was finished.
// again: also if there is a result already
let queue = Promise.resolve(); // one calculation at a time
export function run(name, again = false) {
  if (name === "curves" && !result("shap")) run("shap");
  const key = keyOf(name);
  const finished = queue.then(() => calculate(name, key, again));
  queue = finished.catch(() => {});
  return finished;
}

async function calculate(name, key, again) {
  if (key !== keyOf(name)) return false; // the settings have changed since
  if (result(name) && !again) return true;
  if (name === "shap" && !nOrders()) return false; // too few masked copies for a single order
  if (name === "curves" && !result("shap")) return false; // SHAP was stopped
  const controller = new AbortController(), { signal } = controller, { scene } = state;
  const job = { name, key, done: 0, total: cost(name), partial: null, controller };
  Object.assign(state, { running: job, problem: null });
  tell("change");
  let before = 0;
  const score = async (masks, wantedScene = scene.forModel) => {
    const answers = await engine.scoreMasks(wantedScene, masks, {
      signal,
      onEach: (done) => { if (!signal.aborted) { job.done = before + done; tell("progress"); } },
    });
    before += masks.length;
    return answers;
  };
  try {
    results.set(key, { source: "this browser", copies: job.total, ...(await recipes[name](score, scene, job)) });
    return true;
  } catch (error) {
    if (!signal.aborted) state.problem = error.message;
    return false;
  } finally {
    if (state.running === job) state.running = null;
    tell("change");
  }
}

export function cancel() {
  state.running?.controller.abort();
  state.running = null;
}

// Only 8 and 14 masked copies, so this browser calculates them itself, even if Python has results
function runQuickSteps() {
  for (const name of ["places", "margins"]) run(name, result(name)?.source === "Python");
}

export async function runAll() {
  for (const name of ["places", "margins", "shap", "curves"])
    if (!(await run(name, true))) return; // stopped, or something changed
}

// What the model says when some patches are hidden: { f, says }
const manual = new Map();
const manualKey = (visible) => keyOf("places") + "|" + visible.join("");

export function knownAnswer(visible) {
  if (visible.every(Boolean) && fOfPhoto() !== undefined) return { f: fOfPhoto(), says: [[settings.TARGET, 1]] };
  const list = result("places")?.list;
  const place = list ? placeMasks(state.scene.places).findIndex((mask) => mask.every((v, i) => v === visible[i])) : -1;
  return place >= 0 ? list[place] : manual.get(manualKey(visible));
}

export async function askModel(visible) {
  const key = manualKey(visible);
  const [answer] = await engine.scoreMasks(state.scene.forModel, [visible]);
  manual.set(key, answer);
  return answer;
}

// ---------- start the live model ----------

let starting = null;
export const startLive = () => (starting ??= start().finally(() => { starting = null; }));

async function start() {
  Object.assign(state, { live: "loading", loaded: 0, problem: null });
  tell("change");
  try {
    await engine.startModel((share) => { state.loaded = share; tell("progress"); }, compareWithPython);
    state.live = "on";
  } catch (error) {
    Object.assign(state, { live: "failed", problem: error.message });
  }
  tell("change");
  if (state.live === "on") runQuickSteps();
}

// Does this device give the same f as Python? If not, engine.js switches to the processor.
async function compareWithPython() {
  const { photo, scene } = state;
  const sidewalk = { ...scene.forModel, region: cellsOf(photo.classes, SIDEWALK), target: SIDEWALK };
  const everything = new Uint8Array(scene.nPatches).fill(1);
  await engine.scoreMasks(sidewalk, [everything]); // the first copy is slow, because the graphics card still prepares
  const answers = await engine.scoreMasks(sidewalk, Array(5).fill(everything)); // five, to measure the speed too
  return !photo.python || Math.abs(answers[0].f - photo.python.f_photo) < 0.005;
}
