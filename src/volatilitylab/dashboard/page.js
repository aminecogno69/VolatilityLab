"use strict";

// This file only draws. Every score, gap and probability was computed by the Python library, which
// also chose the words and the colour of each comparison: nothing here may judge a p-value.

const data = JSON.parse(document.getElementById("data").textContent);
const page = document.getElementById("page");
const { study, regimes, benchmark } = data;

// The rows of a table are sent as lists, to keep the file small. Give a name to each value.
for (const table of [study?.scores, benchmark].filter(Boolean)) {
  const { settings, models } = table;
  table.rows = table.rows.map((row) => {
    const [model, score, gap, p, confidence, forecasts, first, last, verdict, reasons] = row.slice(settings.length);
    const at = Object.fromEntries(settings.map(({ name, values }, k) => [name, values[row[k]]]));
    const [tone, text] = table.verdicts[verdict] ?? [];
    return { at, model: models[model], score, gap, p, confidence, forecasts, first, last, tone, text, reasons };
  });
}

// Elements. Names and titles come from the user, so they are always added as text.

function fill(node, attributes, children) {
  for (const [name, value] of Object.entries(attributes ?? {})) {
    if (typeof value === "function") node.addEventListener(name, value);
    else if (value !== null && value !== undefined && value !== false) {
      node.setAttribute(name, value === true ? "" : value);
    }
  }
  node.append(...children.flat().filter((child) => child !== null && child !== undefined));
  return node;
}

function el(tag, attributes, ...children) {
  return fill(document.createElement(tag), attributes, children);
}

function shape(tag, attributes, ...children) {
  return fill(document.createElementNS("http://www.w3.org/2000/svg", tag), attributes, children);
}

// Numbers and dates

function fixed(value, digits) {
  return value.toFixed(digits).replace("-", "\u2212");
}

function signed(value, digits) {
  return (value > 0 ? "+" : "") + fixed(value, digits);
}

function probability(value) {
  return value < 0.001 ? "p < 0.001" : `p = ${value.toFixed(3)}`;
}

/** "in_sample" gives "In sample". */
function label(name) {
  const text = name.replaceAll("_", " ");
  return text.charAt(0).toUpperCase() + text.slice(1);
}

const LOSSES = { qlike: "QLIKE", mse: "MSE" };

/** Write the value of a setting. */
function named(setting, value) {
  if (setting === "horizon") return periods(value);
  return (setting === "loss" && LOSSES[value]) || String(value);
}

function periods(count) {
  return `${count} period${count === 1 ? "" : "s"}`;
}

function written(value, unit) {
  if (unit === "period") return `Period ${value.toLocaleString("en")}`;
  const text = new Date(value * 1000).toISOString();
  return unit === "day" ? text.slice(0, 10) : `${text.slice(0, 10)} ${text.slice(11, 19)} UTC`;
}

/** Round values that cut an interval in about `count` parts. */
function ticks(low, high, count) {
  const rough = (high - low) / count || 1;
  const power = 10 ** Math.floor(Math.log10(rough));
  const step = [1, 2, 5, 10].map((size) => size * power).find((size) => size >= rough);
  const found = [];
  for (let k = Math.ceil(low / step - 1e-9); k * step <= high + step * 1e-9; k += 1) {
    found.push(k * step);
  }
  return { values: found, digits: Math.max(0, -Math.floor(Math.log10(step) + 1e-9)) };
}

function timeTicks([from, to], unit, count) {
  const days = (to - from) / 86400;
  if (unit === "period") {
    return ticks(from, to, count).values.map((value) => [value, value.toLocaleString("en")]);
  }
  if (days < 80) {
    return ticks(from / 86400, to / 86400, count).values
      .map((day) => Math.round(day) * 86400)
      .filter((value, k, all) => value >= from && value <= to && value !== all[k - 1])
      .map((value) => [value, written(value, "day")]);
  }
  const months = days > 365 * 2.5 ? 12 * Math.ceil(days / 365 / count) : Math.ceil(days / 30 / count);
  const step = months >= 12 ? months : [1, 2, 3, 6].find((size) => size >= months) ?? 12;
  const found = [];
  const start = new Date(from * 1000);
  for (let month = step >= 12 ? 0 : start.getUTCMonth(); ; month += 1) {
    const value = Date.UTC(start.getUTCFullYear(), month, 1) / 1000;
    if (value > to) return found;
    const date = new Date(value * 1000);
    const rank = date.getUTCFullYear() * 12 + date.getUTCMonth();
    if (value >= from && rank % step === 0) {
      found.push([value, date.toISOString().slice(0, step >= 12 ? 4 : 7)]);
    }
  }
}

/** Position of the date that is nearest to a value. */
function nearest(dates, value) {
  let low = 0;
  let high = dates.length - 1;
  while (high - low > 1) {
    const middle = (low + high) >> 1;
    if (dates[middle] < value) low = middle;
    else high = middle;
  }
  return value - dates[low] < dates[high] - value ? low : high;
}

// State of the page, shared by every chart

const whole = study ? [study.dates.values[0], study.dates.values.at(-1)] : null;
const state = { range: whole, hidden: new Set(), hindsight: false };
const charts = [];
const others = []; // what else to draw again when the state changes

function setting(name) {
  return study.scores.settings.find((one) => one.name === name).values;
}

if (study) {
  Object.assign(state, {
    horizon: setting("horizon")[0],
    measure: setting("measure")[0],
    loss: setting("loss")[0],
  });
}

function current() {
  return study.series.find(
    ({ horizon, measure }) => horizon === state.horizon && measure === state.measure,
  );
}

function colour(model) {
  return `var(--model-${study.models.indexOf(model) + 1})`;
}

function change(values) {
  Object.assign(state, values);
  others.forEach((redraw) => redraw());
  charts.forEach((chart) => chart.draw());
}

// Charts over time

/**
 * A chart over time. `read` gives what to draw for the current state:
 * `layers` (from the back to the front), `low`, `high`, `write` and maybe `clipped`.
 * Drag to zoom, press the arrow keys to read each date.
 */
class TimeChart {
  constructor(host, { height, name, read }) {
    Object.assign(this, { host, height, read });
    this.tip = el("div", { class: "tip", hidden: true, "aria-live": "polite" });
    this.svg = shape("svg", {
      tabindex: 0,
      role: "img",
      "aria-label": `${name}. Use the arrow keys to read the values.`,
      height,
      pointermove: (event) => this.moved(event),
      pointerleave: () => this.start === undefined && point(null),
      pointerdown: (event) => this.pressed(event),
      pointerup: (event) => this.released(event),
      dblclick: () => change({ range: whole }),
      keydown: (event) => this.typed(event),
      blur: () => point(null),
    });
    host.append(this.svg, this.tip);
    new ResizeObserver(() => this.draw()).observe(host);
    charts.push(this);
  }

  draw() {
    const width = this.host.clientWidth;
    if (!width) return;
    const [left, right, top, bottom] = [52, 8, 8, 24];
    const [from, to] = state.range;
    const { layers, low, high, write } = this.read();
    this.layers = layers;
    this.left = left;
    this.x = (value) => left + ((value - from) / (to - from || 1)) * (width - left - right);
    this.inverse = (pixel) => from + ((pixel - left) / (width - left - right)) * (to - from);
    const y = (value) => top + ((high - value) / (high - low || 1)) * (this.height - top - bottom);

    const axis = ticks(low, high, 4);
    const grid = axis.values.flatMap((value) => [
      shape("line", { class: value === 0 ? "baseline" : "gridline", x1: left, x2: width - right, y1: y(value), y2: y(value) }),
      shape("text", { x: left - 8, y: y(value) + 4, "text-anchor": "end" }, write(value, axis.digits)),
    ]);
    const count = Math.max(2, Math.floor(width / 110));
    const labels = timeTicks(state.range, study.dates.unit, count).map(([value, text]) =>
      shape("text", { x: this.x(value), y: this.height - 6, "text-anchor": "middle" }, text),
    );

    const { values: dates } = study.dates;
    const first = Math.max(0, nearest(dates, from) - 1);
    const last = Math.min(dates.length - 1, nearest(dates, to) + 1);
    const marks = layers.map((layer) => {
      const path = [];
      let pen = "M";
      for (let k = first; k <= last; k += 1) {
        if (layer.values[k] === null) pen = "M";
        else {
          const spot = `${this.x(dates[k]).toFixed(1)},${y(layer.values[k]).toFixed(1)}`;
          if (layer.kind === "stems") path.push(`M${this.x(dates[k]).toFixed(1)},${y(0)}L${spot}`);
          else path.push(pen + spot);
          pen = "L";
        }
      }
      if (layer.kind === "area") {
        for (let k = last; k >= first; k -= 1) {
          path.push(`L${this.x(dates[k]).toFixed(1)},${y(layer.base[k]).toFixed(1)}`);
        }
        return shape("path", { d: path.join(""), fill: layer.colour });
      }
      const thick = Math.min(3, Math.max(0.75, (0.6 * (width - left)) / (last - first + 1)));
      return shape("path", {
        d: path.join(""),
        class: layer.kind,
        stroke: layer.kind === "line" ? layer.colour : null,
        "stroke-width": layer.kind === "stems" ? thick : null,
      });
    });

    const clip = `clip-${charts.indexOf(this)}`;
    this.cross = shape("line", { class: "cross", y1: top, y2: this.height - bottom, style: "display: none" });
    this.selection = shape("rect", { class: "selection", y: top, height: this.height - top - bottom, width: 0 });
    this.svg.replaceChildren(
      shape("clipPath", { id: clip }, shape("rect", { x: left, y: top, width: width - left - right, height: this.height - top - bottom })),
      // This rectangle makes the whole chart react to the pointer, not only its lines.
      shape("rect", { x: left, y: top, width: width - left - right, height: this.height - top - bottom, fill: "transparent" }),
      ...grid,
      ...labels,
      shape("g", { "clip-path": `url(#${clip})` }, ...marks),
      this.selection,
      this.cross,
    );
    this.write = write;
  }

  /** Show the values of a date in the crosshair, and in the tooltip of the chart in use. */
  show(value, active) {
    this.cross.style.display = value === null ? "none" : "";
    this.tip.hidden = value === null || !active;
    if (value === null) return;
    const { values: dates, unit } = study.dates;
    const found = nearest(dates, value);
    const x = this.x(dates[found]);
    this.cross.setAttribute("x1", x);
    this.cross.setAttribute("x2", x);
    if (!active) return;
    const rows = this.layers
      .filter((layer) => layer.name && (layer.shown ?? layer.values)[found] !== null)
      .map((layer) =>
        el(
          "div",
          null,
          el("span", { class: "key", style: `border-color: ${layer.colour}` }),
          el("strong", null, this.write((layer.shown ?? layer.values)[found], layer.digits ?? 1)),
          el("span", { class: "soft" }, layer.name),
        ),
      );
    this.tip.replaceChildren(
      el("div", { class: "soft" }, written(dates[found], unit)),
      ...rows,
    );
    const right = x > this.host.clientWidth / 2;
    this.tip.style.left = right ? "" : `${x + 12}px`;
    this.tip.style.right = right ? `${this.host.clientWidth - x + 12}px` : "";
  }

  at(event) {
    return event.clientX - this.svg.getBoundingClientRect().left;
  }

  moved(event) {
    const x = this.at(event);
    if (this.start !== undefined) {
      this.selection.setAttribute("x", Math.max(this.left, Math.min(x, this.start)));
      this.selection.setAttribute("width", Math.abs(x - this.start));
    }
    point(x < this.left ? null : this.inverse(x), this);
  }

  pressed(event) {
    if (event.pointerType === "touch" || event.button !== 0) return;
    this.start = this.at(event);
    this.svg.setPointerCapture(event.pointerId);
  }

  released(event) {
    if (this.start === undefined) return;
    const ends = [this.start, this.at(event)].sort((a, b) => a - b);
    this.start = undefined;
    this.selection.setAttribute("width", 0);
    if (ends[1] - ends[0] < 8) return;
    const range = ends.map((x) => Math.min(whole[1], Math.max(whole[0], this.inverse(x))));
    if (range[1] > range[0]) change({ range });
  }

  typed(event) {
    const move = { ArrowLeft: -1, ArrowRight: 1 }[event.key];
    if (event.key === "Escape") change({ range: whole });
    if (!move) return;
    event.preventDefault();
    const { values } = study.dates;
    const here = this.reading === undefined ? nearest(values, state.range[0]) - move : this.reading;
    this.reading = Math.min(values.length - 1, Math.max(0, here + move * (event.shiftKey ? 20 : 1)));
    point(values[this.reading], this);
  }
}

function point(value, active) {
  for (const chart of charts) {
    if (value === null) chart.reading = undefined;
    chart.show(value, chart === active);
  }
}

/** Give the visible part of a chart as a CSV file. */
function download(chart, name) {
  const layers = chart.layers.filter((layer) => layer.name);
  const { values, unit } = study.dates;
  const quoted = (text) => `"${String(text).replaceAll('"', '""')}"`;
  const lines = [["date", ...layers.map((layer) => layer.name)].map(quoted).join(",")];
  values.forEach((value, k) => {
    if (value < state.range[0] || value > state.range[1]) return;
    const date = unit === "period" ? value : written(value, unit);
    lines.push([date, ...layers.map((layer) => (layer.shown ?? layer.values)[k] ?? "")].join(","));
  });
  const url = URL.createObjectURL(new Blob([`${lines.join("\n")}\n`], { type: "text/csv" }));
  el("a", { href: url, download: `${name}.csv` }).click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

// Tables of scores

/** What every row has in common, or null. */
function shared(rows, read) {
  const [first, ...others] = new Set(rows.map(read));
  return others.length ? null : first;
}

/**
 * One row per model, and one column per value of the setting `across`.
 * `chosen` gives the value of every other setting, and `raw` shows scores instead of gaps.
 */
function scoreTable(table, across, chosen, raw) {
  const rows = table.rows.filter(({ at }) =>
    table.settings.every(({ name }) => name === across || at[name] === chosen[name]),
  );
  if (!rows.length) return el("p", { class: "soft" }, "The benchmark has no score for these settings.");
  const heads = table.settings
    .find(({ name }) => name === across)
    .values.map((value) => [value, rows.filter(({ at }) => at[across] === value)])
    .filter(([, found]) => found.length);
  const models = table.models.filter((name) => rows.some(({ model }) => model === name));
  const dates = ({ first, last }) => first && `from ${first} to ${last}`;
  const span = shared(rows, dates);
  const about = (found) => {
    const size = shared(found, ({ forecasts }) => forecasts);
    const [from, to] = span ? [] : (shared(found, dates)?.split(" to ") ?? []);
    return [size && `${size.toLocaleString("en")} forecasts`, from, to && `to ${to}`]
      .filter(Boolean)
      .map((text) => el("small", null, text));
  };

  const cell = (row) => {
    if (!row) return el("td", { class: "soft" }, "no score");
    const { at, score, gap, p, confidence, tone, text: verdict } = row;
    const mse = at.loss === "mse";
    const mark = confidence !== null && confidence >= 1 - data.level ? "\u25cf " : "";
    if (raw || gap === null) {
      const text = mse ? score.toExponential(3).replace("-", "\u2212") : fixed(score, 4);
      return el("td", null, mark + (raw ? text : "reference"), raw && gap === null ? el("small", null, "reference") : null);
    }
    return el(
      "td",
      { class: tone || null },
      mark + (mse ? `${signed(gap, 1)}%` : signed(gap, 4)),
      p === null ? null : el("small", null, probability(p)),
      el("small", { class: "verdict" }, verdict),
    );
  };

  const compared = (all) => all.filter(({ gap }) => gap !== null).length;
  const here = compared(rows);
  const tones = new Set(rows.map(({ tone }) => tone));
  const doubts = heads.flatMap(([value, found]) =>
    found.filter(({ reasons }) => reasons.length).map(({ model, reasons }) => `${model}, ${label(across).toLowerCase()} ${value}: ${reasons.join("; ")}.`),
  );
  const kept = rows.some(({ confidence }) => confidence !== null);
  return el(
    "div",
    null,
    el(
      "div",
      { class: "table" },
      el(
        "table",
        null,
        el(
          "thead",
          null,
          el(
            "tr",
            null,
            el("th", { scope: "col" }, "Model"),
            heads.map(([value, found]) =>
              el("th", { scope: "col" }, named(across, value), about(found)),
            ),
          ),
        ),
        el(
          "tbody",
          null,
          models.map((model) =>
            el(
              "tr",
              null,
              el("th", { scope: "row" }, model),
              heads.map(([, found]) => cell(found.find((row) => row.model === model))),
            ),
          ),
        ),
      ),
    ),
    el(
      "div",
      { class: "meaning" },
      raw || !here ? null : [
        tones.has("gain") && el("span", null, el("i", { class: "swatch", style: "background: var(--gain)" }), "Gap found, lower loss than the reference over this period"),
        tones.has("loss") && el("span", null, el("i", { class: "swatch", style: "background: var(--loss)" }), "Gap found, higher loss than the reference over this period"),
        el("span", null, "No colour: no gap found, not reliable, not tested or not checked. None of these says that the models are equal, and a small p alone does not settle it."),
        rows.some(({ at }) => at.loss === "mse") && el("span", null, "With the MSE, only the usual test is made. No gap is checked, so none has a colour."),
      ].filter(Boolean),
      kept ? el("span", null, `\u25cf In the ${100 * data.level}% confidence set: not ruled out as the best model. This other method marks no winner, and can disagree with the words of a cell.`) : null,
      el("span", { class: "narrow" }, "Slide the table sideways to see every column."),
    ),
    el(
      "p",
      { class: "meaning" },
      [
        span ? `Forecasts made ${span}.` : null,
        raw || !here
          ? null
          : `This view shows ${here.toLocaleString("en")} of the ${compared(table.rows).toLocaleString("en")} comparisons with a reference in these results. Nothing corrects for their number: the more of them you read, the more likely one shows a small p or a gap by luck.${tones.has("gain") || tones.has("loss") ? " A coloured cell can still be wrong: see the assumptions." : ""}`,
      ].filter(Boolean).join(" "),
    ),
    raw || !doubts.length
      ? null
      : el(
          "details",
          { class: "meaning" },
          el("summary", null, `Why ${doubts.length} of these comparisons ${doubts.length === 1 ? "has" : "have"} no reliable answer`),
          el("ul", null, doubts.map((text) => el("li", null, text))),
        ),
  );
}

// Controls

function control(name, ...children) {
  return el("label", { class: "control" }, name, ...children);
}

function menu(name, values, selected, act, write) {
  if (values.length === 1) {
    return el("div", { class: "control" }, name, el("strong", null, write(values[0])));
  }
  const node = el(
    "select",
    { change: (event) => act(values[event.target.selectedIndex]) },
    values.map((value) => el("option", { selected: value === selected }, write(value))),
  );
  return control(name, node);
}

function choices(name, values, get, act, write) {
  const buttons = values.map((value) =>
    el("button", { type: "button", click: () => { act(value); mark(); } }, write(value)),
  );
  const mark = () => buttons.forEach((button, k) => button.setAttribute("aria-pressed", values[k] === get()));
  mark();
  return el("div", { class: "control", role: "group", "aria-label": name }, name, el("div", { class: "choices" }, buttons));
}

/** Two dates and a button, for readers who do not drag on a chart. */
function period() {
  const back = el("button", { type: "button", click: () => change({ range: whole }) }, "Whole period");
  if (study.dates.unit === "period") return back;
  const day = (value) => written(value, "day");
  const inputs = [0, 1].map((side) =>
    el("input", {
      type: "date",
      min: day(whole[0]),
      max: day(whole[1]),
      change: (event) => {
        const range = [...state.range];
        const chosen = Date.parse(event.target.value) / 1000;
        // The last day counts until its end.
        range[side] = Number.isNaN(chosen) ? whole[side] : chosen + side * 86399;
        if (range[0] < range[1]) change({ range });
        else follow();
      },
    }),
  );
  const follow = () => inputs.forEach((input, side) => { input.value = day(state.range[side]); });
  follow();
  others.push(follow);
  return el("div", { class: "period" }, control("From", inputs[0]), control("To", inputs[1]), back);
}

// Sections

function heading() {
  return el(
    "header",
    null,
    el("div", null, el("h1", null, data.title), el("p", { class: "soft" }, data.source)),
    el("div", { class: "limits" }, el("h2", null, "Limits"), el("ul", null, data.limits.map((text) => el("li", null, text)))),
  );
}

function wholeControls() {
  return el(
    "div",
    { class: "controls whole" },
    choices("Horizon", setting("horizon"), () => state.horizon, (horizon) => change({ horizon }), periods),
    menu("Measured with", setting("measure"), state.measure, (measure) => change({ measure }), String),
    choices("Loss", setting("loss"), () => state.loss, (loss) => change({ loss }), (loss) => LOSSES[loss]),
    period(),
  );
}

function scores() {
  const host = el("div");
  let raw = false;
  const show = () =>
    host.replaceChildren(scoreTable(study.scores, "horizon", { measure: state.measure, loss: state.loss }, raw));
  others.push(show);
  show();
  return el(
    "section",
    { id: "scores" },
    el("h2", null, `How do the models compare with ${study.reference}?`),
    el("p", { class: "soft" }, "The loss measures the error of the forecasts: lower is better. Below zero, the model has the lower loss on these forecasts. The sign alone does not say whether the gap can be luck. The table uses every forecast, whatever the period of the charts."),
    el("div", { class: "controls", style: "margin-top: 12px" }, choices("Show", [false, true], () => raw, (value) => { raw = value; show(); }, (value) => (value ? "Score" : "Gap"))),
    host,
  );
}

/** Name each line, and show or hide it in every chart. */
function legend(models) {
  const buttons = models.map((model) =>
    el(
      "button",
      {
        type: "button",
        click: () => {
          if (!state.hidden.delete(model)) state.hidden.add(model);
          change({});
        },
      },
      el("span", { class: "key", style: `border-color: ${colour(model)}` }),
      model,
    ),
  );
  const show = () => buttons.forEach((button, k) => button.setAttribute("aria-pressed", !state.hidden.has(models[k])));
  others.push(show);
  show();
  return el("div", { class: "legend", role: "group", "aria-label": "Models shown" }, buttons);
}

const visible = () => study.models.filter((model) => !state.hidden.has(model));

function largest(values, dates) {
  return values.reduce(
    (best, value, k) => (value !== null && dates[k] >= state.range[0] && dates[k] <= state.range[1] && value > best ? value : best),
    0,
  );
}

function volatility() {
  const host = el("div", { class: "chart" });
  const note = el("span");
  const unit = study.periods ? `annualised with ${study.periods} periods` : "per period";
  const chart = new TimeChart(host, {
    height: 280,
    name: "Forecast and measured volatility over time",
    read: () => {
      const { measured, forecasts, horizon } = current();
      const dates = study.dates.values;
      const lines = visible().map((name) => ({ kind: "line", name, colour: colour(name), values: forecasts[name] }));
      const top = largest(measured, dates);
      const reach = lines.length ? Math.max(...lines.map(({ values }) => largest(values, dates))) : top;
      const high = Math.min(top, 2.5 * reach) * 1.03;
      const above = measured.filter((value, k) => value > high && dates[k] >= state.range[0] && dates[k] <= state.range[1]).length;
      note.textContent = above
        ? `${above} measured value${above === 1 ? " goes" : "s go"} above the scale, up to ${fixed(top, 0)}%.`
        : "";
      const name = `measured over the next ${horizon === 1 ? "period" : periods(horizon)}`;
      return {
        layers: [{ kind: "stems", name, colour: "var(--stem)", values: measured }, ...lines],
        low: 0,
        high,
        write: (value, digits) => `${fixed(value, digits)}%`,
      };
    },
  });
  return el(
    "section",
    { id: "volatility" },
    el("h2", null, "Forecast and measured volatility"),
    el("p", { class: "soft" }, `In percent, ${unit}. Each date only uses the returns known on that date. Grey bars show what happened next. Drag on a chart to zoom, and double-click to come back.`),
    legend(study.models),
    host,
    el("div", { class: "under" }, note, el("button", { type: "button", click: () => download(chart, "volatility") }, "Download these values")),
  );
}

function gaps() {
  const host = el("div", { class: "chart" });
  const unit = el("p", { class: "soft" });
  const chart = new TimeChart(host, {
    height: 220,
    name: "How the gap with the reference builds up",
    read: () => {
      const all = current().gaps[state.loss];
      const share = state.loss === "mse";
      unit.textContent = `Sum of the ${LOSSES[state.loss]} gaps from the first forecast to each date, divided by the total number of forecasts${share ? ", in percent of the MSE of the reference" : ""}. The last value of the whole period is the gap of the table. Between two dates, a line goes down when the model has the lower total loss over that stretch, and up when it has the higher one. A jump comes from a few dates. A line that goes down does not say that the model was better on most dates, nor that the gap is more than luck.`;
      const dates = study.dates.values;
      const lines = visible()
        .filter((name) => name !== study.reference)
        .map((name) => ({ kind: "line", name, colour: colour(name), values: all[name], digits: share ? 1 : 4 }));
      const shown = lines.flatMap(({ values }) => values.filter((value, k) => value !== null && dates[k] >= state.range[0] && dates[k] <= state.range[1]));
      const low = shown.reduce((a, b) => Math.min(a, b), 0);
      const high = shown.reduce((a, b) => Math.max(a, b), 0);
      const room = 0.06 * (high - low) || 1;
      return {
        layers: lines,
        low: low - room,
        high: high + room,
        write: (value, digits) => (share ? `${fixed(value, digits)}%` : fixed(value, digits)),
      };
    },
  });
  return el(
    "section",
    { id: "gaps" },
    el("h2", null, `When does the gap with ${study.reference} build up?`),
    unit,
    legend(study.models.filter((name) => name !== study.reference)),
    host,
    el("div", { class: "under" }, el("span"), el("button", { type: "button", click: () => download(chart, "gaps") }, "Download these values")),
  );
}

function regimeSection() {
  const host = el("div", { class: "chart" });
  const { names, known, hindsight } = regimes;
  const inks = { 1: [2], 2: [1, 2], 3: [1, 2, 3] }[names.length - 1];
  const ink = (k) => `var(--regime-${inks[k - 1]})`;
  const top = names.length - 1;
  const chart = new TimeChart(host, {
    height: 170,
    name: "Probability of each regime over time",
    read: () => {
      // The most volatile regime is at the bottom, and the calmest one is what remains.
      let base = known[0].map(() => 0);
      const layers = [];
      for (let k = top; k > 0; k -= 1) {
        const values = base.map((value, day) => value + 100 * known[k][day]);
        layers.push({ kind: "area", name: names[k], colour: ink(k), base, values, shown: known[k].map((value) => 100 * value) });
        base = values;
      }
      if (state.hindsight) {
        const values = hindsight[top].map((value) => 100 * value);
        layers.push({ kind: "hindsight", name: `${names[top]}, with hindsight`, colour: "var(--model-2)", values });
      }
      return { layers, low: 0, high: 100, write: (value, digits) => `${fixed(value, digits)}%` };
    },
  });
  const toggle = hindsight
    ? el(
        "label",
        { class: "check" },
        el("input", { type: "checkbox", change: (event) => change({ hindsight: event.target.checked }) }),
        `Show the probability of "${names[top]}" with hindsight. It uses later returns, so nobody could know it.`,
      )
    : null;
  return el(
    "section",
    { id: "regimes" },
    el("h2", null, "Volatility regimes"),
    el("p", { class: "soft" }, "Probability of each regime, as it could be known on each date. The regimes are a model of the market, not a fact."),
    el(
      "div",
      { class: "legend" },
      names.map((name, k) => el("span", { class: "entry" }, el("i", { class: k ? "swatch" : "swatch blank", style: k ? `background: ${ink(k)}` : null }), name)),
    ),
    host,
    el("div", { class: "under" }, toggle ?? el("span"), el("button", { type: "button", click: () => download(chart, "regimes") }, "Download these values")),
  );
}

function benchmarkSection() {
  const { settings } = benchmark;
  const chosen = Object.fromEntries(settings.map(({ name, values }) => [name, values.includes("all") ? "all" : values[0]]));
  let across = (settings.find(({ values }) => values.length > 1) ?? settings[0]).name;
  let raw = false;
  const controls = el("div", { class: "controls", style: "margin-top: 12px" });
  const host = el("div");
  const show = () => {
    controls.replaceChildren(
      ...[
        menu("Compare across", settings.map(({ name }) => name), across, (name) => { across = name; show(); }, label),
        settings
          .filter(({ name }) => name !== across)
          .map(({ name, values }) => menu(label(name), values, chosen[name], (value) => { chosen[name] = value; show(); }, (value) => named(name, value))),
        choices("Show", [false, true], () => raw, (value) => { raw = value; show(); }, (value) => (value ? "Score" : "Gap")),
      ].flat(),
    );
    host.replaceChildren(scoreTable(benchmark, across, chosen, raw));
  };
  show();
  return el(
    "section",
    { id: "benchmark" },
    el("h2", null, "Benchmark results"),
    el("p", { class: "soft" }, "Choose what to compare. The loss measures the error of the forecasts: lower is better. Below zero, the model has a lower loss than the reference of the benchmark on these forecasts. The sign alone does not say whether the gap can be luck."),
    controls,
    host,
  );
}

function assumptions() {
  return el(
    "section",
    { id: "assumptions" },
    el("h2", null, "Assumptions"),
    el("ul", null, data.assumptions.map((text) => el("li", null, text))),
  );
}

page.append(
  heading(),
  ...[
    study ? [wholeControls(), scores(), volatility()] : null,
    study?.models.length > 1 ? gaps() : null,
    regimes ? regimeSection() : null,
    benchmark ? benchmarkSection() : null,
    assumptions(),
    el("footer", null, `Made with volatilitylab ${data.version}. This page works offline: it loads nothing and sends nothing.`),
  ].flat().filter(Boolean),
);
charts.forEach((chart) => chart.draw()); // the observer only draws at the first frame
document.documentElement.dataset.state = "drawn";
