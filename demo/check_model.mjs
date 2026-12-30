// Usage: node check_model.mjs <package folder> <sample.json> [output.json]
// Ends with an error if the packaged model is worse than TF-IDF or the released model.
import { readFile, stat, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { loadClassifier } from "./load_model.mjs";
import { measure, reasonsToBlock } from "./measure.js";

const [folder, samplePath, output] = process.argv.slice(2);
const limits = JSON.parse(await readFile(new URL("../model_check.json", import.meta.url)));
const { texts, labels } = JSON.parse(await readFile(samplePath));
const classifier = await loadClassifier(folder);

// Reviews of similar length together, so that little time goes into padding.
const order = texts.map((_, i) => i).sort((a, b) => texts[a].length - texts[b].length);
const answers = [];
for (let start = 0; start < order.length; start += 16) {
  const rows = order.slice(start, start + 16);
  const found = await classifier.classify(rows.map((i) => texts[i]));
  rows.forEach((row, i) => (answers[row] = found[i]));
}

const metrics = measure(labels, answers);
const megabytes = (await stat(join(folder, "classifier.onnx"))).size / 1e6;
const reasons = reasonsToBlock(metrics, limits);
if (megabytes > limits.largest_model_mb.value) reasons.push(`${megabytes.toFixed(1)} MB is too large for phones`);

const report = { model: classifier.settings.model, ...metrics, megabytes, passed: !reasons.length, reasons };
console.log(JSON.stringify(report, null, 2));
if (output) await writeFile(output, JSON.stringify(report, null, 2) + "\n");
process.exit(reasons.length ? 1 : 0);
