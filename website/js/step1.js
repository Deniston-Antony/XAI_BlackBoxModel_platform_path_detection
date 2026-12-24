// Step 1: the photo

import { barRows, html } from "./charts.js";
import { IMAGE_SIZE, MEAN, STD } from "./config.js";
import { draw, pointAt } from "./draw.js";
import { state } from "./project.js";
import { $, number, setText, swatch } from "./ui.js";

pointAt($("#photo"), {
  onPoint(i) {
    const colour = [...state.photo.pixels.subarray(i * 3, i * 3 + 3)];
    const input = colour.map((level, c) => ((level / 255 - MEAN[c]) / STD[c]).toFixed(2));
    $("#photo-read").replaceChildren(swatch(colour),
      `Column ${i % IMAGE_SIZE}, row ${Math.floor(i / IMAGE_SIZE)}: red ${colour[0]}, green ${colour[1]}, blue ${colour[2]}. `
      + `Normalised, the model gets ${input.join(", ")}.`);
  },
  onLeave: () => setText("#photo-read", "Point at the photo to see the numbers behind a pixel."),
});

export function show() {
  const { photo } = state;
  draw($("#photo"), photo.pixels);
  if (photo.source) {
    const link = html("a", { href: photo.source, textContent: "Wikimedia Commons" });
    $("#credit").replaceChildren(`Photo: ${photo.author}, ${photo.licence}, `, link, ", squeezed to a square");
  } else setText("#credit", "Your own photo. It stays on this device.");
}

export function showStudy({ funnel }) {
  const rows = funnel.map(([name, count]) => ({ name, value: count, colour: "var(--navy)" }));
  barRows($("#funnel"), rows, { max: funnel[0][1], format: number });
}
