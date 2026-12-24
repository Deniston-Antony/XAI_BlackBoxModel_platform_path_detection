// The checks under every step. Each one measures something in this browser and compares it with
// what Python found or with what must come out.
//
// subject: what the check looks at. Undefined means that it has to wait. It runs again when the subject changes.
// wait   : says why it has to wait
// run    : returns [passed?, what was measured]

import { madeUpPhoto, madeUpRegion } from "../tests/made_up.js";
import { html } from "./charts.js";
import { GRID, IMAGE_SIZE } from "./config.js";
import { hidePhoto, resizePhoto, segmentPhoto, superpixels } from "./engine.js";
import { creditByObject, creditByPlace, distanceToRegion, masksAlong, perPixel } from "./evaluate.js";
import { maskedPhoto } from "./image.js";
import { pythonResult, result, state } from "./project.js";
import { explain, randomOrders } from "./shap.js";
import { $, number } from "./ui.js";

const PIXELS = IMAGE_SIZE * IMAGE_SIZE, NUMBERS = number(PIXELS * 3);
const python = fetch("tests/reference.json").then((response) => response.json()); // see tests/make_reference.py
const always = () => "always";
const examplePhoto = () => (state.photo.python ? state.photo : undefined);
const calculatedHere = (name) => // a result of this browser for which Python has one too
  (result(name)?.source === "this browser" && pythonResult(name) ? result(name) : undefined);

// Why a comparison with Python has to wait. name: the result that it compares
const forPython = (name) => () =>
  (!state.photo.python ? "Only possible for the example photos, which Python has seen too."
    : name && !pythonResult(name) ? "Only possible with the settings of the study, which Python has used."
      : state.live !== "on" ? "Waits for the live model."
        : "Waits until you calculate this step here.");

async function sha256(array) { // a fingerprint: two lists with the same one are equal
  const digest = await crypto.subtle.digest("SHA-256", array);
  return [...new Uint8Array(digest)].map((byte) => byte.toString(16).padStart(2, "0")).join("");
}
const largestDifference = (a, b) => a.reduce((largest, value, i) => Math.max(largest, Math.abs(value - b[i])), 0);
const sum = (list) => list.reduce((total, value) => total + value, 0);
const exactly = (value) => (value < 1e-6 ? "less than 0.000001" : value.toFixed(6));

const CHECKS = [
  {
    step: 1, name: "Resizing gives the same pixels as Pillow", subject: always,
    async run() {
      const same = await sha256(await resizePhoto(madeUpPhoto(1080, 1920), 1080, 1920)) === (await python).resize["1080,1920"];
      return [same, `Test picture of 1080 × 1920 pixels: ${same ? `all ${NUMBERS} numbers are equal` : "the numbers differ"}.`];
    },
  },
  {
    step: 1, name: "The browser reads the photo as Python does", wait: forPython(), subject: examplePhoto,
    async run(photo) {
      const same = await sha256(photo.pixels) === photo.python.sha256.photo;
      return [same, same ? `All ${NUMBERS} numbers are equal.` : "The numbers differ."];
    },
  },
  {
    step: 2, name: "The live model gives the same labels as PyTorch", wait: forPython(),
    subject: () => (state.live === "on" ? examplePhoto() : undefined),
    async run(photo) {
      const { classes } = await segmentPhoto(photo.pixels);
      let same = 0;
      for (let cell = 0; cell < GRID * GRID; cell++) same += classes[cell * 3] === photo.classes[cell * 3];
      return [same > 0.999 * GRID * GRID, `${number(same)} of ${number(GRID * GRID)} cells have the same label.`];
    },
  },
  {
    step: 3, name: "The patches are those of scikit-image", wait: forPython(), subject: examplePhoto,
    async run(photo) {
      const same = await sha256(Uint8Array.from(await superpixels(photo.pixels, 75))) === photo.python.sha256.patches;
      return [same, same ? `With 75 patches asked for, all ${number(PIXELS)} pixels are in the same patch.` : "Some pixels are in another patch."];
    },
  },
  {
    step: 3, name: "The blur is that of Pillow", wait: forPython(), subject: examplePhoto,
    async run(photo) {
      const same = await sha256(await hidePhoto(photo.pixels, "blur", 30)) === photo.python.sha256.blur;
      return [same, same ? `With radius 30, all ${NUMBERS} numbers are equal.` : "The numbers differ."];
    },
  },
  {
    step: 3, name: "Hiding one patch changes nothing else", subject: () => state.scene,
    run({ nPatches, hidden, patches }) {
      const patch = Math.floor(nPatches / 2), visible = new Uint8Array(nPatches).fill(1);
      visible[patch] = 0;
      const { pixels } = state.photo, masked = maskedPhoto(pixels, hidden, patches, visible);
      let inside = 0, outside = 0;
      patches.forEach((p, i) => {
        const changed = [0, 1, 2].some((c) => masked[i * 3 + c] !== pixels[i * 3 + c]);
        if (changed && p === patch) inside++;
        else if (changed) outside++;
      });
      return [outside === 0, `Patch ${patch} hidden: ${number(inside)} pixels changed inside it, ${number(outside)} outside.`];
    },
  },
  {
    step: 3, name: "There are 50 to 100 patches, as planned", subject: () => state.scene,
    run: ({ nPatches }) => [nPatches >= 50 && nPatches <= 100, `There are ${nPatches}.`],
  },
  {
    step: 3, name: "The live model gives the same scores as Python", wait: forPython("places"), subject: () => calculatedHere("places"),
    run({ list }) {
      const expected = state.photo.python.places.map(({ f }) => f), found = list.map(({ f }) => f);
      const difference = largestDifference(found, expected);
      return [difference < 0.001, `f = ${found[7].toFixed(6)} here and ${expected[7].toFixed(6)} in Python. Over 8 mixes of patches, the largest difference is ${exactly(difference)}.`];
    },
  },
  {
    step: 4, name: "SHAP solves a game whose answer is known", subject: always,
    async run() {
      // Player 0 brings 3. Players 1 and 2 bring 2 only together. Player 3 costs 1.
      const game = async (masks) => masks.map((z) => 3 * z[0] + 2 * z[1] * z[2] - z[3]);
      const { values } = await explain(game, 4, 1000, 0);
      return [largestDifference([...values], [3, 1, 1, -1]) < 1e-9, `Expected 3, 1, 1, −1. Found ${[...values].map((v) => v.toFixed(2).replace("-", "−")).join(", ")}.`];
    },
  },
  {
    step: 4, name: "The random orders are those of numpy", wait: forPython(), subject: examplePhoto,
    run({ python: { shap, n_patches } }) {
      const orders = randomOrders(n_patches, 1000, 0);
      const same = orders.filter((order, i) => String(order) === String(shap.orders[i])).length;
      return [same === shap.orders.length, `With seed 0, ${same} of ${shap.orders.length} orders are equal.`];
    },
  },
  {
    step: 4, name: "The SHAP values add up to the whole score", wait: () => "Waits for the SHAP values.", subject: () => result("shap"),
    run({ values, scores }) {
      const expected = scores[0][values.length] - scores[0][0];
      return [Math.abs(sum(values) - expected) < 1e-4, `Their sum is ${sum(values).toFixed(4)}. f(everything visible) − f(everything hidden) is ${expected.toFixed(4)}.`];
    },
  },
  {
    step: 4, name: "SHAP here and SHAP in Python agree", wait: forPython("shap"), subject: () => calculatedHere("shap"),
    run({ values }) {
      const difference = largestDifference([...values], state.photo.python.shap.values);
      return [difference < 0.001, `The largest difference between two values is ${exactly(difference)}.`];
    },
  },
  {
    step: 5, name: "The right patches are hidden", subject: always,
    run() {
      const mask = masksAlong([1, 0, 2, 3], [0.1, 0.2, 0.3, 0.4], true)[6]; // 30% of the photo
      return [String(mask) === "0,0,1,1", "Four test patches, hidden in the order 1, 0, 2, 3 up to 30% of the area: patches 1 and 0 are hidden, 2 and 3 are not."];
    },
  },
  {
    step: 5, name: "All curves start and end at the right score", wait: () => "Waits for the curves.",
    subject: () => (result("places") && result("curves") ? result("curves") : undefined),
    run({ curves }) {
      const list = result("places").list, all = list[7].f, nothing = list[0].f;
      const wrong = Math.max(...Object.values(curves).flatMap(({ deletion, insertion }) =>
        [deletion[0] - all, deletion.at(-1) - nothing, insertion[0] - nothing, insertion.at(-1) - all].map(Math.abs)));
      return [wrong < 1e-4, `Nothing hidden: f = ${all.toFixed(3)}. Everything hidden: f = ${nothing.toFixed(3)}. The curves miss them by ${exactly(wrong)}.`];
    },
  },
  {
    step: 5, name: "The curves here and in Python agree", wait: forPython("curves"), subject: () => calculatedHere("curves"),
    run({ curves }) {
      const flat = (all) => ["shap", "region", "random"].flatMap((key) => [...all[key].deletion, ...all[key].insertion]);
      const found = flat(curves), expected = flat(state.photo.python.curves);
      const same = found.filter((value, i) => Math.abs(value - expected[i]) < 0.002).length;
      // A few points may differ, because two patches with almost equal SHAP values can swap places
      return [same >= found.length - 6, `${same} of ${found.length} points agree. The largest difference is ${exactly(largestDifference(found, expected))}.`];
    },
  },
  {
    step: 6, name: "Distances to a region are those of scipy", subject: always,
    async run() {
      const distance = distanceToRegion(perPixel(madeUpRegion())), expected = Object.entries((await python).distance);
      const same = expected.filter(([margin, count]) => distance.reduce((n, d) => n + (d <= margin), 0) === count).length;
      return [same === expected.length, `On a test region, ${same} of ${expected.length} margins hide exactly the same number of pixels.`];
    },
  },
  {
    step: 6, name: "The credit adds up, however it is split", wait: () => "Waits for the SHAP values.", subject: () => result("shap"),
    run({ values }) {
      const { patches, classPerPixel, sizes, places } = state.scene;
      const [byObject, byPlace] = [creditByObject(values, patches, classPerPixel), creditByPlace(values, sizes, places)].map((parts) => sum(parts.map(({ credit }) => credit)));
      const total = sum(values);
      return [Math.max(Math.abs(byObject - total), Math.abs(byPlace - total)) < 1e-6, `By object ${byObject.toFixed(4)}, by place ${byPlace.toFixed(4)}, in total ${total.toFixed(4)}.`];
    },
  },
  {
    step: 6, name: "The scores without region R agree with Python", wait: forPython("margins"),
    subject: () => (state.photo.python && result("margins")?.source === "this browser" && pythonResult("margins") ? result("margins") : undefined),
    run({ f }) {
      const expected = Object.entries(state.photo.python.margins.blur).filter(([margin]) => margin !== "only").map(([, value]) => value);
      const difference = largestDifference(f, expected);
      return [difference < 0.001, `Over ${f.length} margins, the largest difference is ${exactly(difference)}.`];
    },
  },
];

for (const check of CHECKS) {
  check.line = html("li", {}, check.name, html("small", { textContent: "Waiting" }));
  $(`.checks[data-step="${check.step}"]`).append(check.line);
}

function show(check, status, text) {
  check.status = status;
  check.line.className = status;
  check.line.querySelector("small").textContent = text;
  const count = (wanted) => CHECKS.filter((c) => c.status === wanted).length;
  const failed = count("failed");
  $("#live-checks").textContent = `Checks on this page: ${count("passed")} passed, ${failed ? `${failed} failed, ` : ""}${CHECKS.length - count("passed") - failed} waiting.`;
}

export function runChecks() {
  for (const check of CHECKS) {
    const subject = check.subject();
    if (subject === undefined) show(check, "waiting", check.wait());
    if (subject === check.last) continue;
    check.last = subject;
    if (subject === undefined) continue;
    show(check, "waiting", "Checking …");
    Promise.resolve().then(() => check.run(subject)).then(
      ([passed, text]) => { if (check.last === subject) show(check, passed ? "passed" : "failed", text); },
      (error) => { if (check.last === subject) show(check, "failed", error.message); });
  }
}
