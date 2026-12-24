"use strict";

const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const app = fs.readFileSync("app.js", "utf8");
const html = fs.readFileSync("index.html", "utf8");

function dashboard() {
  const elements = {};
  function element() {
    return { style: {}, addEventListener() {}, setAttribute() {}, appendChild(node) { this.lastChild = node; } };
  }
  for (const [, id] of html.matchAll(/\bid="([^"]+)"/g)) elements[id] = element();
  const data = structuredClone(require("../data/gapminder.json"));
  const results = structuredClone(require("../data/findings.json"));
  const ctx = {
    document: { addEventListener() {}, getElementById: id => elements[id], createElement: element, createElementNS: element },
    getComputedStyle: () => ({ getPropertyValue: () => "" }),
    fetch: async path => ({ ok: true, json: async () => path.endsWith("findings.json") ? results : data }),
  };
  vm.runInNewContext(app + "\nthis.filters = state;", ctx);
  return { ctx, data, results, elements };
}

test("filtered fit", async () => {
  const { ctx, elements: el } = dashboard();
  await ctx.init();
  assert.equal(el["live-n"].textContent, "1,704");
  assert.equal(el["live-ci"].textContent, "[17.73, 20.98]");
  assert.equal(el["anova-f"].textContent, "67.38");
  assert.equal(el["stat-slope"].textContent, "+19.35 yrs");
  assert.equal(el["stat-p"].textContent, "p < 1e-15");
  assert.equal(el["stat-r2"].textContent, "0.652");
  // Reference: statsmodels cluster covariance and scipy f_oneway on country means.
  Object.assign(ctx.filters, { continents: new Set(["Asia", "Europe"]), yearMin: 1992, yearMax: 2002 });
  ctx.update();
  assert.equal(el["live-n"].textContent, "189");
  assert.equal(el["stat-n"].textContent, "1,704");
  assert.equal(el["live-slope"].textContent, "+12.14");
  assert.equal(el["live-ci"].textContent, "[9.52, 14.77]");
  assert.equal(el["live-r2"].textContent, "0.741");
  assert.equal(el["anova-f"].textContent, "23.31");
});

test("two countries", async () => {
  const { ctx, elements: el } = dashboard();
  await ctx.init();
  ctx.filters.continents = new Set(["Oceania"]);
  ctx.update();
  assert.equal(el["live-n"].textContent, "24");
  assert.match(el["live-ci"].textContent, /n\/a/);
  assert.match(el["live-p"].textContent, /n\/a/);
  assert.match(el["anova-p"].textContent, /n\/a/);
  ctx.filters.yearMin = 2007;
  ctx.update();
  assert.equal(el["live-n"].textContent, "2");
  assert.match(el["live-slope"].textContent, /n\/a/);
});

test("reject bad data", async () => {
  for (const corrupt of [
    d => delete d.results.dataset,
    d => d.results.headline.slope++,
    d => d.results.headline.p_value = null,
    d => d.data.pop(),
    d => d.data[0] = d.data[1],
    d => d.data[0].lifeExp = null,
    d => d.data[0].continent = "unknown",
    d => d.ctx.fetch = async () => ({ ok: false }),
    d => d.ctx.fetch = async () => ({ ok: true, json() { throw new SyntaxError(); } }),
  ]) {
    const d = dashboard();
    corrupt(d);
    await d.ctx.init();
    assert.equal(d.elements.answer.hidden, true);
    assert.match(d.elements["hero-summary"].textContent, /unavailable/i);
  }
});

test("undefined statistics", () => {
  const { ctx } = dashboard();
  assert.ok(Number.isNaN(ctx.fPValue(NaN, 1, 20)));
  assert.equal(ctx.fPValue(Infinity, 1, 20), 0);
  assert.equal(ctx.fPValue(0, 1, 20), 1);
  assert.ok(Number.isNaN(ctx.meanCI95([10]).ci95Low));
  assert.ok(Math.abs(ctx.meanCI95([10, 12]).ci95High - 23.70620474) < 1e-7);
  assert.ok(Math.abs(ctx.fPValue(1, 1, 20) - 0.32925658) < 1e-7);
});
