// Steps 5 and 6: test the explanation, then use it to answer the question.

import { GRID, IMAGE_SIZE } from "./config.js";
import { fromHighest, numpyRandom } from "./numpy.js";

const PIXELS = IMAGE_SIZE * IMAGE_SIZE;
const CELL = IMAGE_SIZE / GRID; // the model's cells are 4 x 4 pixels

// ---------- patches and regions ----------

export function patchSizes(patches, nPatches) { // share of the photo
  const sizes = new Float64Array(nPatches);
  for (const patch of patches) sizes[patch] += 1 / PIXELS;
  return sizes;
}

// The model answers on a 128 x 128 grid. This gives every pixel of the 512 x 512 photo the value of its cell.
export function perPixel(cells) {
  return Uint8Array.from({ length: PIXELS }, (_, i) => {
    const x = i % IMAGE_SIZE, y = Math.floor(i / IMAGE_SIZE);
    return cells[Math.floor(y / CELL) * GRID + Math.floor(x / CELL)];
  });
}

export function shareInRegion(patches, nPatches, pixels) { // how much of each patch lies in region R
  const inside = new Float64Array(nPatches), all = new Float64Array(nPatches);
  patches.forEach((patch, i) => { inside[patch] += pixels[i]; all[patch]++; });
  return inside.map((count, patch) => count / all[patch]);
}

// The most common label in each patch. classes: one per pixel
export function patchLabels(patches, nPatches, classes) {
  const counts = new Uint32Array(nPatches * 256);
  patches.forEach((patch, i) => { counts[patch * 256 + classes[i]]++; });
  return Array.from({ length: nPatches }, (_, patch) => {
    const ofPatch = counts.subarray(patch * 256, (patch + 1) * 256);
    return ofPatch.indexOf(Math.max(...ofPatch));
  });
}

// ---------- step 5: hide patches in a given order ----------

export const AREAS = Array.from({ length: 21 }, (_, i) => i * 0.05); // 0%, 5%, ... 100% of the photo

// One mask per area: the first patches of the order are hidden (or shown), up to that area
export function masksAlong(order, sizes, hide) {
  const covered = [0];
  for (const patch of order) covered.push(covered.at(-1) + sizes[patch]);
  return AREAS.map((area) => {
    let nPatches = 0; // as close to the area as whole patches allow
    covered.forEach((c, n) => { if (Math.abs(c - area) < Math.abs(covered[nPatches] - area)) nPatches = n; });
    const mask = new Uint8Array(order.length).fill(hide ? 1 : 0);
    for (const patch of order.slice(0, nPatches)) mask[patch] = hide ? 0 : 1;
    return mask;
  });
}

// The three orders to compare. "Random" has many, and their scores are averaged.
export function patchOrders(values, inRegion, nRandom, seed) {
  const random = numpyRandom(seed);
  return {
    shap: [fromHighest(values)],
    region: [fromHighest(inRegion)],
    random: Array.from({ length: nRandom }, () => random.shuffle(Array.from(values, (_, i) => i))),
  };
}

const meanOfColumns = (rows) => rows[0].map((_, i) => rows.reduce((sum, row) => sum + row[i], 0) / rows.length);

export async function testCurves(score, orders, sizes) {
  const curves = {};
  for (const [name, list] of Object.entries(orders)) {
    curves[name] = {};
    for (const test of ["deletion", "insertion"]) {
      const scores = await score(list.flatMap((order) => masksAlong(order, sizes, test === "deletion")));
      curves[name][test] = meanOfColumns(list.map((_, k) => scores.slice(k * AREAS.length, (k + 1) * AREAS.length)));
    }
  }
  return curves;
}

// ---------- step 6: surface or context? ----------

const PLACES = ["on it", "at its edge", "away from it"];

// 0 = on region R, 1 = at its edge, 2 = away from it
export const placeOf = (inRegion) => Array.from(inRegion, (share) => (share >= 0.5 ? 0 : share > 0 ? 1 : 2));

// The 8 ways to show or hide the three places. Bit 0: on it, bit 1: at its edge, bit 2: away from it
export const placeMasks = (places) =>
  Array.from({ length: 8 }, (_, number) => Uint8Array.from(places, (place) => (number >> place) & 1));

export function creditByPlace(values, sizes, places) {
  return PLACES.map((name, place) => {
    const total = (list) => list.reduce((sum, value, patch) => sum + (places[patch] === place ? value : 0), 0);
    return { name, credit: total(Array.from(values)), area: total(Array.from(sizes)) };
  });
}

const OBJECTS = {
  Sidewalk: [11],
  Road: [6],
  Buildings: [0, 1, 8, 14, 25, 48, 84],
  Vehicles: [20, 80, 83, 102, 116, 127],
  People: [12],
  "Trees and plants": [4, 9, 17, 66, 72],
  Sky: [2],
};
const OTHER = "Everything else";
export const objectOf = (classNumber) => Object.keys(OBJECTS).find((name) => OBJECTS[name].includes(classNumber)) ?? OTHER;

// Spread each SHAP value evenly over its patch's pixels, then add up per object. classes: one per pixel
export function creditByObject(values, patches, classes) {
  const sizes = patchSizes(patches, values.length);
  const nameOf = Array.from({ length: 256 }, (_, c) => objectOf(c));
  const table = Object.fromEntries([...Object.keys(OBJECTS), OTHER].map((name) => [name, { name, credit: 0, area: 0 }]));
  patches.forEach((patch, i) => {
    const row = table[nameOf[classes[i]]];
    row.credit += values[patch] / (sizes[patch] * PIXELS);
    row.area += 1 / PIXELS;
  });
  return Object.values(table);
}

// Step 6 hides region R together with a margin around it. The margins cut the photo into rings:
// ring 0 is region R, ring 1 the first 8 pixels around it, and so on. The last ring is everything farther away.
export const MARGINS = Array.from({ length: 13 }, (_, i) => i * 8); // 0, 8, ... 96 pixels

export function ringsAround(regionPixels) {
  const step = MARGINS[1], last = MARGINS.length;
  return Int32Array.from(distanceToRegion(regionPixels), (distance) => Math.min(Math.ceil(distance / step), last));
}

// One mask per margin with region R and the margin hidden, and one with only region R visible
export const ringMasks = () => [
  ...MARGINS.map((_, hidden) => Uint8Array.from({ length: MARGINS.length + 1 }, (_, ring) => ring > hidden)),
  Uint8Array.from({ length: MARGINS.length + 1 }, (_, ring) => ring === 0),
];

// The distance of every pixel to region R, in pixels (exact up to `limit`, Infinity beyond it)
export function distanceToRegion(pixels, limit = 100) {
  const toColumn = new Float64Array(PIXELS).fill(Infinity); // straight up or down
  for (let x = 0; x < IMAGE_SIZE; x++)
    for (const rows of [[0, IMAGE_SIZE, 1], [IMAGE_SIZE - 1, -1, -1]]) {
      let distance = Infinity;
      for (let y = rows[0]; y !== rows[1]; y += rows[2]) {
        const i = y * IMAGE_SIZE + x;
        distance = pixels[i] ? 0 : distance + 1;
        toColumn[i] = Math.min(toColumn[i], distance);
      }
    }
  return toColumn.map((_, i) => {
    const x = i % IMAGE_SIZE, row = i - x;
    let best = Infinity;
    for (let other = Math.max(x - limit, 0); other <= Math.min(x + limit, IMAGE_SIZE - 1); other++)
      best = Math.min(best, (x - other) ** 2 + toColumn[row + other] ** 2);
    return best <= limit ** 2 ? Math.sqrt(best) : Infinity;
  });
}
