import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { test } from "node:test";
import { fuzzyScore } from "../fuzzy.js";
import { measure, reasonsToBlock } from "../measure.js";
import { cleanText, decide } from "../review.js";

const cases = JSON.parse(await readFile(new URL("cases.json", import.meta.url)));
const near = (a, b, gap) => assert.ok(Math.abs(a - b) <= gap, `${a} is not ${b}`);

test("text is cleaned like in training", () => {
  for (const [text, cleaned] of cases.clean) assert.equal(cleanText(text), cleaned);
});

test("fuzzy scores match", () => {
  const { rules, rows } = cases.fuzzy;
  for (const [positive, helpfulness, score] of rows) near(fuzzyScore(positive, helpfulness, rules), score, 1e-5);
});

test("answers and metrics match", () => {
  const { offsets, probabilities, answers } = cases.decide;
  const found = probabilities.map((p) => ({ probabilities: p, label: decide(p, offsets) }));
  assert.deepEqual(found.map((answer) => answer.label), answers);
  const metrics = measure(cases.measure.labels, found);
  for (const name of ["accuracy", "macro_f1", "auc"]) near(metrics[name], cases.measure[name], 1e-4);
});

test("a worse model is blocked and a good one is not", () => {
  const limits = { metrics: { macro_f1: { tfidf: 0.65, released: 0.72, allowed_drop: 0.01 } } };
  assert.equal(reasonsToBlock({ macro_f1: 0.715 }, limits).length, 0);
  assert.equal(reasonsToBlock({ macro_f1: 0.7 }, limits).length, 1);
  assert.equal(reasonsToBlock({ macro_f1: 0.6 }, limits).length, 2);
  assert.equal(reasonsToBlock({ macro_f1: NaN }, limits).length, 2);
});
