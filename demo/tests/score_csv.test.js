import assert from "node:assert/strict";
import { execFile } from "node:child_process";
import { existsSync } from "node:fs";
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import { promisify } from "node:util";
import { addPredictions, readRows } from "../csv.js";

const run = promisify(execFile);
const path = (name) => fileURLToPath(new URL(name, import.meta.url));
const REVIEWS = '\uFEFFid,review\r\n1,"Great, it ""just"" works.\r\nStill good."\r\n2,\r\n03,Broken on arrival\r\n';
const byLength = async (texts) => texts.map((text) => ({ label: text.length > 20 ? 2 : 0, helpfulness: 0.25 }));

// CI packs a tiny model before these tests. On a computer with the released model that one is used.
const model = ["../../dist/ci/dist/model", "../../dist/model"].map(path).find((folder) => existsSync(join(folder, "classifier.onnx")));

test("quoted commas, quotation marks and line breaks stay inside a value", () => {
  assert.deepEqual(readRows(REVIEWS)[1].values, ["1", 'Great, it "just" works.\r\nStill good.']);
});

test("answers are added and everything else stays as it was", async () => {
  const { csv, scored, empty } = await addPredictions(REVIEWS, "review", byLength);
  assert.equal(csv, '\uFEFFid,review,predicted_sentiment,predicted_helpfulness\r\n'
    + '1,"Great, it ""just"" works.\r\nStill good.",positive,0.250\r\n2,,,\r\n03,Broken on arrival,negative,0.250\r\n');
  assert.deepEqual([scored, empty], [2, 1]);
});

test("files that would give wrong answers are refused", async () => {
  await assert.rejects(addPredictions("id,review\n1,Good\n", "text", byLength), /no columns named "text".*id, review/);
  await assert.rejects(addPredictions("id,review\n1,Good, cheap\n", "review", byLength), /Review 1 has 3 values/);
  await assert.rejects(addPredictions('id,review\n1,"Good\n', "review", byLength), /never closed/);
  await assert.rejects(addPredictions("review,predicted_sentiment\nGood,x\n", "review", byLength), /already has/);
});

test("the command writes a new file and never changes an old one", { skip: !model && "no packaged model" }, async () => {
  const folder = await mkdtemp(join(tmpdir(), "score_csv_"));
  try {
    const [input, output] = [join(folder, "reviews.csv"), join(folder, "scored.csv")];
    await writeFile(input, REVIEWS);
    const command = (target) => run(process.execPath, [path("../score_csv.mjs"), input, target, "--text", "review", "--model", model]);

    await command(output);
    const [, first, , last] = readRows(await readFile(output, "utf8"));
    for (const { values } of [first, last]) {
      assert.match(values[2], /^(negative|neutral|positive)$/);
      assert.ok(Number(values[3]) >= 0 && Number(values[3]) <= 1);
    }

    const before = await readFile(output, "utf8");
    await assert.rejects(command(input), /already exists/);
    await assert.rejects(command(output), /already exists/);
    assert.equal(await readFile(input, "utf8"), REVIEWS);
    assert.equal(await readFile(output, "utf8"), before);
  } finally {
    await rm(folder, { recursive: true });
  }
});
