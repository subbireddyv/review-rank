// Usage: node check_model.mjs <package folder> <sample.json> [output.json]
// Ends with an error if the packaged model is worse than TF-IDF or the released model.
import { readFile, stat, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { isMainThread, parentPort, Worker, workerData } from "node:worker_threads";
import { loadClassifier } from "./load_model.mjs";
import { measure, reasonsToBlock } from "./measure.js";

const WORKERS = 4;
const BATCH = 16;

// The engine runs on one thread, as on the page, so the reviews are shared between workers.
if (!isMainThread) {
  const classifier = await loadClassifier(workerData.folder);
  for (const rows of workerData.batches) {
    const answers = await classifier.classify(rows.map(([, text]) => text));
    parentPort.postMessage(rows.map(([i], n) => [i, answers[n]]));
  }
  process.exit(0);
}

function classifyAll(folder, texts) {
  // Reviews of similar length together, so that little time goes into padding.
  const rows = texts.map((text, i) => [i, text]).sort((a, b) => a[1].length - b[1].length);
  const shares = Array.from({ length: WORKERS }, () => []);
  for (let n = 0; n * BATCH < rows.length; n++) {
    shares[n % WORKERS].push(rows.slice(n * BATCH, (n + 1) * BATCH));
  }
  const answers = [];
  const jobs = shares.map((batches) => new Promise((resolve, reject) => {
    const worker = new Worker(new URL(import.meta.url), { workerData: { folder, batches } });
    worker.on("message", (found) => found.forEach(([i, answer]) => (answers[i] = answer)));
    worker.on("error", reject);
    worker.on("exit", resolve);
  }));
  return Promise.all(jobs).then(() => answers);
}

const [folder, samplePath, output] = process.argv.slice(2);
const limits = JSON.parse(await readFile(new URL("../model_check.json", import.meta.url)));
const { texts, labels } = JSON.parse(await readFile(samplePath));
const answers = await classifyAll(folder, texts);
if (Object.keys(answers).length !== texts.length) throw new Error("Some reviews were not answered.");
const { model } = JSON.parse(await readFile(join(folder, "settings.json")));

const metrics = measure(labels, answers);
const megabytes = (await stat(join(folder, "classifier.onnx"))).size / 1e6;
const reasons = reasonsToBlock(metrics, limits);
if (megabytes > limits.largest_model_mb.value) reasons.push(`${megabytes.toFixed(1)} MB is too large for phones`);

const report = { model, ...metrics, megabytes, passed: !reasons.length, reasons };
console.log(JSON.stringify(report, null, 2));
if (output) await writeFile(output, JSON.stringify(report, null, 2) + "\n");
process.exit(reasons.length ? 1 : 0);
