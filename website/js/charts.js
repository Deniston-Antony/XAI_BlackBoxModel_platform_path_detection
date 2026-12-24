// Small charts. They follow the width of the page and show the exact numbers on hover, touch or focus.

const INK = "#14213d", SOFT = "#5a6272", GRID_LINE = "#e3e4e1", AXIS = "#b9bcc2";

// ---------- helpers ----------

function svg(parent, tag, attributes = {}, text) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, value);
  if (text !== undefined) node.textContent = text;
  parent.append(node);
  return node;
}

export function html(tag, properties = {}, ...children) {
  const node = Object.assign(document.createElement(tag), properties);
  node.append(...children.filter((child) => child !== null && child !== undefined));
  return node;
}

// Text centred at x, but never outside the chart
function centredText(root, width, x, y, text) {
  const node = svg(root, "text", { y, "text-anchor": "middle" }, text), half = node.getComputedTextLength() / 2;
  node.setAttribute("x", Math.max(Math.min(x, width - half), half));
}

const redraw = new WeakMap(); // host element -> function that draws its chart again
const resized = new ResizeObserver((entries) => entries.forEach(({ target }) => redraw.get(target)?.()));

function drawIn(host, height, label, paint) {
  const repaint = () => {
    const width = host.clientWidth;
    if (!width) return;
    host.replaceChildren();
    const root = svg(host, "svg", { width, height, viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": label });
    paint(root, width);
  };
  if (!redraw.has(host)) resized.observe(host);
  redraw.set(host, repaint);
  repaint();
}

// Takes a chart away for good and shows a short text instead, or nothing
export function noChart(host, text = "") {
  redraw.delete(host);
  host.replaceChildren(html("p", { className: "note", textContent: text }));
}

// One tooltip for all charts. rows: [colour or null, value, name]
// onHide: takes back what the chart has highlighted together with the tooltip
const tooltip = html("div", { className: "tooltip", hidden: true });
let takeBack = null;
document.body.append(tooltip);

function showTooltip(event, title, rows, onHide) {
  takeBack?.();
  takeBack = onHide;
  tooltip.replaceChildren(html("p", { textContent: title }), ...rows.map(([colour, value, name]) => {
    const key = html("i");
    if (colour) key.style.background = colour;
    return html("div", {}, key, html("b", { textContent: value }), html("span", { textContent: name }));
  }));
  tooltip.hidden = false;
  const { width, height } = tooltip.getBoundingClientRect();
  const left = event.clientX + 16 + width > innerWidth ? event.clientX - width - 16 : event.clientX + 16;
  tooltip.style.left = `${Math.max(left, 8)}px`;
  tooltip.style.top = `${Math.max(event.clientY - height - 12, 8)}px`;
}
function hideTooltip() {
  tooltip.hidden = true;
  takeBack?.();
  takeBack = null;
}
document.addEventListener("pointerdown", hideTooltip, true);
document.addEventListener("scroll", hideTooltip, { passive: true });

// Calls show for the place under the mouse or the finger, and hide when the mouse leaves.
// After a touch the information stays, because a finger always leaves at once.
export function onPointing(node, show, hide) {
  node.addEventListener("pointermove", show);
  node.addEventListener("pointerdown", show);
  node.addEventListener("pointerleave", (event) => { if (event.pointerType === "mouse") hide(); });
}

// ---------- lines ----------

// series: { name, colour, points: [[x, y], ...], band: [[x, low, high], ...], dots, endLabel, thin }
// x, y  : { min, max, ticks, format, label }
// marker: an x value to mark; onPick is called with the x value that the reader clicks or drags to
export function lineChart(host, { label, series, x, y, height = 260, marker = null, onPick = null, small = false, title = x.format }) {
  drawIn(host, height, label, (root, width) => {
    const ends = series.some((line) => line.endLabel);
    const box = small ? { left: 4, right: width - 4, top: 6, bottom: height - 6 }
      : { left: 40, right: width - (ends ? 46 : 14), top: 12, bottom: height - 46 };
    const toX = (value) => box.left + ((value - x.min) / (x.max - x.min)) * (box.right - box.left);
    const toY = (value) => box.bottom - ((value - y.min) / (y.max - y.min)) * (box.bottom - box.top);
    const path = (points) => points.map(([a, b], i) => `${i ? "L" : "M"}${toX(a).toFixed(1)} ${toY(b).toFixed(1)}`).join("");

    if (!small) {
      for (const tick of y.ticks) {
        svg(root, "line", { x1: box.left, x2: box.right, y1: toY(tick), y2: toY(tick), stroke: tick === y.min ? AXIS : GRID_LINE });
        svg(root, "text", { x: box.left - 8, y: toY(tick) + 4, "text-anchor": "end" }, y.format(tick));
      }
      for (const tick of x.ticks) centredText(root, width, toX(tick), box.bottom + 18, x.format(tick));
      centredText(root, width, (box.left + box.right) / 2, height - 6, x.label);
    } else svg(root, "line", { x1: box.left, x2: box.right, y1: box.bottom, y2: box.bottom, stroke: "currentColor", opacity: 0.4 });

    for (const { colour, band } of series)
      if (band) svg(root, "path", { d: path(band.map(([a, low]) => [a, low])) + path(band.map(([a, , high]) => [a, high]).reverse()).replace("M", "L") + "Z", fill: colour, opacity: 0.12 });
    if (marker !== null) svg(root, "line", { x1: toX(marker), x2: toX(marker), y1: box.top, y2: box.bottom, stroke: INK, "stroke-width": 1.5, "stroke-dasharray": "6 4" });
    for (const { colour, points, dots, thin } of series) {
      svg(root, "path", { d: path(points), fill: "none", stroke: colour, "stroke-width": thin ? 1.5 : small ? 2.5 : 2, "stroke-linejoin": "round", "stroke-linecap": "round" });
      if (dots) for (const [a, b] of points) svg(root, "circle", { cx: toX(a), cy: toY(b), r: 4.5, fill: colour, stroke: "#fff", "stroke-width": 2 });
    }
    if (small) return;
    if (marker !== null)
      for (const { colour, points } of series) {
        const point = points.find(([a]) => Math.abs(a - marker) < 1e-9);
        if (point) svg(root, "circle", { cx: toX(point[0]), cy: toY(point[1]), r: 5, fill: colour, stroke: "#fff", "stroke-width": 2 });
      }
    for (const { points, endLabel } of series)
      if (endLabel) svg(root, "text", { x: toX(points.at(-1)[0]) + 8, y: toY(points.at(-1)[1]) + 4, class: "strong" }, endLabel);

    // The reader points at the chart: a line jumps to the nearest x value, and the tooltip lists every series there
    const cross = svg(root, "line", { y1: box.top, y2: box.bottom, stroke: SOFT, visibility: "hidden" });
    const area = svg(root, "rect", { x: box.left - 10, y: box.top, width: box.right - box.left + 20, height: box.bottom - box.top + 24, fill: "transparent" });
    const values = [...new Set(series.flatMap((line) => line.points.map(([a]) => a)))];
    const nearest = (event) => {
      const at = x.min + ((event.clientX - root.getBoundingClientRect().left - box.left) / (box.right - box.left)) * (x.max - x.min);
      return values.reduce((best, value) => (Math.abs(value - at) < Math.abs(best - at) ? value : best));
    };
    onPointing(area, (event) => {
      const at = nearest(event);
      const rows = series.map((line) => [line, line.points.find(([a]) => a === at)]).filter(([, point]) => point);
      showTooltip(event, title(at), rows.map(([line, point]) => [line.colour, point[1].toFixed(3), line.name]),
        () => cross.setAttribute("visibility", "hidden"));
      for (const name of ["x1", "x2"]) cross.setAttribute(name, toX(at));
      cross.setAttribute("visibility", "visible");
      if (onPick && event.buttons) onPick(at);
    }, hideTooltip);
    if (onPick) Object.assign(area.style, { cursor: "pointer", touchAction: "pan-y" }); // a finger can drag sideways
  });
}

// ---------- one row of dots per item ----------

// rows: { title, values: { name: value } }; series: { name, colour }
export function dotChart(host, { label, rows, series, x, rowHeight = 13 }) {
  const height = rows.length * rowHeight + 50;
  drawIn(host, height, label, (root, width) => {
    const box = { left: 14, right: width - 14, top: 6, bottom: height - 44 };
    const toX = (value) => box.left + ((value - x.min) / (x.max - x.min)) * (box.right - box.left);
    for (const tick of x.ticks) {
      svg(root, "line", { x1: toX(tick), x2: toX(tick), y1: box.top, y2: box.bottom, stroke: tick === 0 ? AXIS : GRID_LINE });
      centredText(root, width, toX(tick), box.bottom + 18, x.format(tick));
    }
    centredText(root, width, (box.left + box.right) / 2, height - 4, x.label);
    rows.forEach(({ title, values }, k) => {
      const centre = box.top + (k + 0.5) * rowHeight;
      const group = svg(root, "g");
      const all = Object.values(values);
      const hover = svg(group, "rect", { x: 0, y: centre - rowHeight / 2, width, height: rowHeight, fill: "transparent" });
      svg(group, "line", { x1: toX(Math.min(...all)), x2: toX(Math.max(...all)), y1: centre, y2: centre, stroke: AXIS, "stroke-width": 1.5 });
      for (const { name, colour } of series)
        svg(group, "circle", { cx: toX(values[name]), cy: centre, r: 4.5, fill: colour, stroke: "#fff", "stroke-width": 1.5 });
      onPointing(group, (event) => {
        showTooltip(event, title, series.map(({ name, colour }) => [colour, x.exact(values[name]), name]),
          () => hover.setAttribute("fill", "transparent"));
        hover.setAttribute("fill", "rgb(20 33 61 / 0.07)");
      }, hideTooltip);
    });
  });
}

// ---------- horizontal bars, built from ordinary page elements ----------

// rows: { name, value, note, colour, low, high, swatch, onClick, onHover, selected }
export function barRows(host, rows, { max, min = 0, format, hint = null }) {
  const place = (value) => `${((Math.min(Math.max(value, min), max) - min) / (max - min)) * 100}%`;
  host.replaceChildren(...rows.map((row) => {
    const bar = html("span", { className: "bar-fill" });
    bar.style.left = place(Math.min(row.value, 0));
    bar.style.width = `${(Math.abs(row.value) / (max - min)) * 100}%`;
    bar.style.background = row.colour;
    const track = html("span", { className: "bar-track" }, bar);
    if (row.low !== undefined) {
      const interval = html("span", { className: "bar-interval" });
      interval.style.left = place(row.low);
      interval.style.right = `calc(100% - ${place(row.high)})`;
      track.append(interval);
    }
    const name = html("span", { className: "bar-name" });
    if (row.swatch) {
      const swatch = html("i", { className: "swatch" });
      swatch.style.background = row.swatch;
      name.append(swatch);
    }
    name.append(html("span", { textContent: row.name }));
    if (row.note) name.append(html("small", { textContent: row.note }));
    const line = html(row.onClick ? "button" : "div", { className: "bar-row" }, name, track, html("b", { textContent: format(row.value) }));
    if (row.onClick) {
      line.type = "button";
      line.setAttribute("aria-pressed", Boolean(row.selected));
      line.addEventListener("click", row.onClick);
      if (hint) line.title = hint;
    }
    if (row.onHover) {
      for (const event of ["pointerenter", "focus"]) line.addEventListener(event, () => row.onHover(true));
      for (const event of ["pointerleave", "blur"]) line.addEventListener(event, () => row.onHover(false));
    }
    return line;
  }));
}

export function legend(host, series) {
  host.replaceChildren(...series.map(({ name, colour }) => {
    const key = html("i");
    key.style.background = colour;
    return html("span", {}, key, name);
  }));
}
