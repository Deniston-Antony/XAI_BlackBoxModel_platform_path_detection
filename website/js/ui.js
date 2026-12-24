// Small helpers for the page

import { html } from "./charts.js";
import { CLASS_NAMES } from "./classes.js";
import { cancel, cost, nOrders, result, run, settings, state } from "./project.js";
import { model } from "./engine.js";

export const $ = (selector) => document.querySelector(selector);
export const $$ = (selector) => [...document.querySelectorAll(selector)];
export const setText = (selector, text) => { $(selector).textContent = text; };
export const chosen = (name) => $(`input[name="${name}"]:checked`).value;
export const onChoice = (name, listener) => $$(`input[name="${name}"]`).forEach((input) => input.addEventListener("change", listener));

export const percent = (share, digits = 0) => `${(share * 100).toFixed(digits)}%`;
export const areaPercent = (share) => (share > 0 && share < 0.005 ? "<1%" : percent(share));
export const number = (value) => value.toLocaleString("en-GB");
export const rgb = (colour) => `rgb(${colour.map(Math.round).join(" ")})`;
export const mean = (list) => list.reduce((sum, value) => sum + value, 0) / list.length;
export function signed(value, digits = 2) {
  const text = Math.abs(value).toFixed(digits);
  if (Number(text) === 0) return text;
  return (value < 0 ? "−" : "+") + text;
}

export const targetName = () => CLASS_NAMES[settings.TARGET];
export const patchName = (patch) => `Patch ${patch}, ${CLASS_NAMES[state.scene.labels[patch]]}`;
export const swatch = (colour) => {
  const node = html("i", { className: "swatch" });
  node.style.background = rgb(colour);
  return node;
};

function duration(copies) {
  const seconds = (copies * model.msPerCopy) / 1000;
  return seconds < 90 ? `about ${Math.max(Math.round(seconds), 1)} s` : `about ${Math.round(seconds / 60)} min`;
}

// Where a result comes from, the button that calculates it, or the progress while it runs
export function showRun(name) {
  const host = $(`[data-run="${name}"]`);
  const have = result(name), { running, live } = state;
  if (running?.name === name) {
    if (!host.querySelector("progress")) {
      const stop = html("button", { type: "button", textContent: "Stop", onclick: cancel });
      host.replaceChildren(html("p"), html("progress", { max: 1 }), html("div", { className: "buttons" }, stop));
    }
    host.querySelector("p").textContent = `${number(running.done)} of ${number(running.total)} masked copies`;
    host.querySelector("progress").value = running.done / running.total;
    return;
  }
  const perOrder = 2 * state.scene.nPatches + 1, isTooSmall = name !== "margins" && !result("shap") && !nOrders();
  if (isTooSmall) return host.replaceChildren(html("p", { textContent: `One random order of ${state.scene.nPatches} patches needs ${perOrder} masked copies. Please raise SHAP_EVALUATIONS.` }));
  const text = !have ? "There is no result for these settings yet."
    : `This result was calculated ${have.source === "Python" ? "with Python" : "in this browser"}`
      + (have.copies ? `, from ${number(have.copies)} masked copies.` : ".");
  const buttons = html("div", { className: "buttons" });
  if (have?.source !== "this browser") {
    if (live === "on") {
      const label = `${have ? "Calculate it here" : "Calculate"} (${number(cost(name))} copies, ${duration(cost(name))})`;
      buttons.append(html("button", { type: "button", className: have ? "" : "primary", textContent: label, onclick: () => run(name, true) }));
    } else {
      const button = html("button", { type: "button", className: have ? "" : "primary", textContent: "Start the live model" });
      button.dataset.startLive = "";
      button.disabled = live === "loading";
      buttons.append(button);
    }
  }
  host.replaceChildren(html("p", { textContent: text }), buttons);
}
