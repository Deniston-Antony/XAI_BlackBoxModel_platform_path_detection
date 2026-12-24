// Does the browser code give the same answers as the Python libraries?
// Run: node --test website/tests/test.mjs     (needs nothing but Node.js)

import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { test } from "node:test";

import { AREAS, creditByObject, creditByPlace, distanceToRegion, masksAlong, patchSizes, perPixel, placeOf, shareInRegion } from "../js/evaluate.js";
import { gaussianBlur, hiddenVersion, maskedPhoto, resize, toInput } from "../js/image.js";
import { numpyRandom, roundHalfToEven } from "../js/numpy.js";
import { readPng } from "../js/png.js";
import { explain, randomOrders, shapValues } from "../js/shap.js";
import { countPatches, makeSuperpixels } from "../js/superpixels.js";
import { madeUpPhoto, madeUpRegion } from "./made_up.js";

const read = (name) => JSON.parse(readFileSync(new URL(name, import.meta.url), "utf8"));
const python = read("reference.json");
const sha256 = (array) => createHash("sha256").update(new Uint8Array(array.buffer)).digest("hex");
const close = (actual, expected, tolerance = 1e-9) => {
  assert.equal(actual.length, expected.length);
  actual.forEach((value, i) => assert.ok(Math.abs(value - expected[i]) <= tolerance, `position ${i}: ${value} instead of ${expected[i]}`));
};

const photo = madeUpPhoto(512, 512);

// ---------- the same pixels and numbers as Python ----------

test("random orders are those of numpy", () => {
  for (const [key, expected] of Object.entries(python.shuffle)) {
    const [seed, n] = key.split(",").map(Number);
    const random = numpyRandom(seed), order = Array.from({ length: n }, (_, i) => i);
    for (const result of expected) assert.deepEqual(random.shuffle(order), result);
  }
});

for (const [radius, expected] of Object.entries(python.blur))
  test(`blur with radius ${radius} is that of Pillow`, () => assert.equal(sha256(gaussianBlur(photo, Number(radius))), expected));

test("mean colour is that of numpy", () => {
  assert.equal(sha256(hiddenVersion(photo, "mean colour")), python["mean colour"]);
  assert.deepEqual([0.5, 1.5, 2.5, 2.4, 2.6].map(roundHalfToEven), [0, 2, 2, 2, 3]);
});

for (const [size, expected] of Object.entries(python.resize))
  test(`resizing ${size.replace(",", " x ")} to 512 x 512 is that of Pillow`, () => {
    const [width, height] = size.split(",").map(Number);
    assert.equal(sha256(resize(madeUpPhoto(width, height), width, height)), expected);
  });

for (const [n, expected] of Object.entries(python.superpixels))
  test(`${n} superpixels are those of scikit-image`, () => assert.equal(sha256(Uint8Array.from(makeSuperpixels(photo, Number(n)))), expected));

for (const { id } of read("../data/photos.json"))
  test(`the pictures of ${id} arrive as Python saved them`, async () => {
    const expected = read(`../data/photos/${id}.json`).sha256;
    for (const [name, file] of [["photo", id], ["classes", `${id}_classes`], ["probabilities", `${id}_probabilities`]]) {
      const bytes = readFileSync(new URL(`../data/photos/${file}.png`, import.meta.url));
      assert.equal(sha256(await readPng(new Uint8Array(bytes).buffer)), expected[name], name);
    }
  });

test("the model's input is that of PyTorch", () => assert.equal(sha256(toInput(photo)), python.input));

test("distances to a region are those of scipy", () => {
  const distance = distanceToRegion(perPixel(madeUpRegion()));
  for (const [margin, expected] of Object.entries(python.distance))
    assert.equal(distance.reduce((count, d) => count + (d <= Number(margin)), 0), expected, `margin ${margin}`);
});

// ---------- SHAP on games whose answer is known by hand ----------

const game = (formula) => async (masks) => masks.map((mask) => formula(mask));

test("SHAP shares teamwork equally", async () => {
  // Player 0 brings 3. Players 1 and 2 bring 2 only together, so each earns 1. Player 3 costs 1.
  const { values } = await explain(game((z) => 3 * z[0] + 2 * z[1] * z[2] - z[3]), 8, 1000, 0);
  close(values, [3, 1, 1, -1, 0, 0, 0, 0]);
});

test("SHAP keeps every patch", async () => {
  const worth = Array.from({ length: 60 }, (_, i) => (i + 1) / 60);
  const { values } = await explain(game((z) => z.reduce((sum, on, i) => sum + on * worth[i], 0)), 60, 1000, 0);
  close(values, worth);
});

for (const { id } of read("../data/photos.json"))
  test(`SHAP for ${id}: same orders, same values, and they add up`, () => {
    const { shap, f_photo, f_hidden, n_patches } = read(`../data/photos/${id}.json`);
    assert.deepEqual(randomOrders(n_patches, 1000, 0), shap.orders);
    const values = shapValues(shap.orders, shap.scores);
    close(values, shap.values, 2e-6);
    assert.ok(Math.abs(values.reduce((a, b) => a + b) - (f_photo - f_hidden)) < 1e-5);
  });

// ---------- helpers, with the same cases as tests/test_project.py ----------

test("the right patches are hidden", () => {
  const sizes = [0.1, 0.2, 0.3, 0.4], order = [1, 0, 2, 3]; // hide patch 1 first, then 0, ...
  const hidden = masksAlong(order, sizes, true), shown = masksAlong(order, sizes, false);
  assert.deepEqual([...hidden[6]], [0, 0, 1, 1]); // at 30%
  assert.deepEqual([...hidden[0]], [1, 1, 1, 1]);
  assert.deepEqual([...hidden.at(-1)], [0, 0, 0, 0]);
  shown.forEach((mask, i) => assert.deepEqual([...mask], [...hidden[i]].map((visible) => 1 - visible)));
});

test("hiding a patch changes only that patch", () => {
  const patches = makeSuperpixels(photo, 75), hidden = gaussianBlur(photo, 30);
  const visible = new Uint8Array(countPatches(patches)).fill(1);
  visible[7] = 0;
  const masked = maskedPhoto(photo, hidden, patches, visible);
  for (let i = 0; i < masked.length; i++) assert.equal(masked[i], (patches[Math.floor(i / 3)] === 7 ? hidden : photo)[i]);
});

test("credit is split by pixels and by place", () => {
  const patches = Int32Array.from({ length: 512 * 512 }, (_, i) => (i % 512 < 256 ? 0 : 1)); // left and right half
  const classes = Uint8Array.from({ length: 512 * 512 }, (_, i) => (i % 512 < 128 ? 11 : 6)); // sidewalk, then road
  const byObject = Object.fromEntries(creditByObject([0.4, 0.1], patches, classes).map((row) => [row.name, row]));
  close([byObject.Sidewalk.credit, byObject.Road.credit, byObject.Sky.credit, byObject.Road.area], [0.2, 0.3, 0, 0.75], 1e-6);

  const inRegion = shareInRegion(patches, 2, classes.map((c) => (c === 11 ? 1 : 0)));
  assert.deepEqual([...inRegion], [0.5, 0]);
  const byPlace = creditByPlace([0.4, 0.1], patchSizes(patches, 2), placeOf(inRegion));
  close(byPlace.map((row) => row.credit), [0.4, 0, 0.1]);
});

test("the study's numbers are those of the README", () => {
  const study = read("../data/study.json");
  const mean = (list) => list.reduce((a, b) => a + b, 0) / list.length;
  const dropAt10 = (order) => mean(study.curves[order].deletion.map((curve) => curve[0] - curve[2]));
  close([dropAt10("shap"), dropAt10("region"), dropAt10("random")], [0.426, 0.384, 0.061], 0.0006);
  const areaUnder = (curve) => AREAS.slice(1).reduce((sum, area, i) => sum + (area - AREAS[i]) * (curve[i] + curve[i + 1]) / 2, 0);
  const under = (order) => mean(study.curves[order].insertion.map(areaUnder));
  close([under("shap"), under("region"), under("random")], [0.597, 0.461, 0.297], 0.0006);
  assert.equal(AREAS.length, 21);
});
