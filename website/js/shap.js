// Step 4: Permutation SHAP, as shap.PermutationExplainer does it.
// Patches join one by one in a random order. Each one earns the change in f that it causes.

import { numpyRandom } from "./numpy.js";

// As many random orders as the budget allows. One order needs 2 x patches + 1 masked copies.
export function randomOrders(nPatches, evaluations, seed) {
  const random = numpyRandom(seed);
  const order = Array.from({ length: nPatches }, (_, i) => i);
  const nOrders = Math.floor(evaluations / (2 * nPatches + 1));
  return Array.from({ length: nOrders }, () => [...random.shuffle(order)]);
}

// The masked copies of one order: reveal the patches one by one, then hide them again one by one.
// 1 = visible, 0 = hidden
function masksOfOrder(order) {
  const visible = new Uint8Array(order.length);
  const masks = [visible.slice()];
  for (const state of [1, 0])
    for (const patch of order) {
      visible[patch] = state;
      masks.push(visible.slice());
    }
  return masks;
}

// What each patch earned in one order: the mean of its change when it appears and when it disappears
function creditsOfOrder(order, f) {
  const n = order.length;
  const credits = new Float64Array(n);
  order.forEach((patch, i) => {
    const appears = f[i + 1] - f[i];
    const disappears = f[n + i] - f[n + i + 1];
    credits[patch] = (appears + disappears) / 2;
  });
  return credits;
}

// SHAP values: the mean over all orders
export function shapValues(orders, scores) {
  const values = new Float64Array(orders[0].length);
  orders.forEach((order, k) => creditsOfOrder(order, scores[k]).forEach((credit, i) => { values[i] += credit / orders.length; }));
  return values;
}

// score: masks -> scores. afterEachOrder receives the orders and scores so far.
export async function explain(score, nPatches, evaluations, seed, afterEachOrder = () => {}) {
  const orders = randomOrders(nPatches, evaluations, seed);
  const scores = [];
  for (const order of orders) {
    scores.push(await score(masksOfOrder(order)));
    afterEachOrder(orders.slice(0, scores.length), scores);
  }
  return { orders, scores, values: shapValues(orders, scores) };
}
