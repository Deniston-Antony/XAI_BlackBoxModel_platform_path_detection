// Step 2: the labels of the model

import { barRows, html } from "./charts.js";
import { CLASS_NAMES, colourOfClass } from "./classes.js";
import { cellOf, draw, pointAt } from "./draw.js";
import { classShares, state } from "./project.js";
import { $, areaPercent, chosen, number, onChoice, percent, rgb, setText, swatch } from "./ui.js";

let only = null; // the class to show alone

function paint() {
  const { pixels, classes, probabilities } = state.photo;
  const looks = {
    photo: {},
    labels: {
      strength: only === null ? 0.62 : 0.78,
      tint: (i) => {
        const label = classes[cellOf(i) * 3];
        return only === null || only === label ? colourOfClass(label) : [255, 255, 255];
      },
    },
    certainty: { strength: 0.9, tint: (i) => Array(3).fill(probabilities[cellOf(i) * 3]) }, // black = unsure, white = sure
  };
  draw($("#labels"), pixels, looks[chosen("view2")]);
}
onChoice("view2", paint);

pointAt($("#labels"), {
  onPoint(i) {
    const { classes, probabilities } = state.photo;
    const cell = cellOf(i) * 3;
    const parts = [0, 1, 2].map((k) => `${CLASS_NAMES[classes[cell + k]]} ${percent(probabilities[cell + k] / 255)}`);
    $("#labels-read").replaceChildren(swatch(colourOfClass(classes[cell])), html("b", { textContent: parts[0] }), `, then ${parts[1]}, ${parts[2]}`);
  },
  onLeave: () => setText("#labels-read", "Point at the picture to see what the model thinks there."),
});

export function show() {
  const shares = classShares(state.photo);
  if (!shares.some(([label]) => label === only)) only = null;
  paint();
  const rows = shares.slice(0, 8).map(([label, share]) => ({
    name: CLASS_NAMES[label],
    value: share,
    colour: rgb(colourOfClass(label)),
    selected: only === label,
    onClick: () => {
      only = only === label ? null : label;
      $('input[name="view2"][value="labels"]').checked = true;
      show();
    },
  }));
  const focused = [...$("#classes").children].indexOf(document.activeElement);
  barRows($("#classes"), rows, { max: Math.max(...shares.map(([, share]) => share)), format: areaPercent });
  $("#classes").children[focused]?.focus();
}

// The confusion matrix of the study
export function showStudy({ confusion }) {
  const answers = ["road", "sidewalk", "path", "other"];
  const table = $("#confusion");
  table.replaceChildren(html("caption", { textContent: "The model says" }),
    html("thead", {}, html("tr", {}, html("th", { textContent: "People say" }), ...answers.map((name) => html("th", { textContent: name })))),
    html("tbody", {}, ...Object.entries(confusion).map(([truth, pixels]) => {
      const total = answers.reduce((sum, answer) => sum + pixels[answer], 0);
      return html("tr", {}, html("th", { textContent: truth }), ...answers.map((answer) => {
        const share = pixels[answer] / total;
        const cell = html("td", { textContent: percent(share), tabIndex: 0 });
        cell.style.background = `color-mix(in srgb, var(--navy) ${percent(share * 0.92 + 0.05)}, white)`;
        if (share > 0.45) cell.style.color = "#fff";
        const says = answer === "other" ? "something else" : `“${answer}”`;
        for (const event of ["pointerenter", "focus"])
          cell.addEventListener(event, () => setText("#confusion-read",
            `The model calls ${number(pixels[answer])} of ${number(total)} true ${truth} pixels ${says} (${percent(share, 1)}).`));
        return cell;
      }));
    })));
}
