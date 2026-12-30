// Classifies many reviews with a packaged model on the processor.
import { isMainThread, parentPort, Worker, workerData } from "node:worker_threads";
import { loadClassifier } from "./load_model.mjs";

const WORKERS = 4;
const BATCH = 16;

// The engine runs on one thread, as on the page, so the reviews are shared between workers.
if (!isMainThread) {
  const classifier = await loadClassifier(workerData.folder);
  for (const rows of workerData.batches) {
    const answers = await classifier.classify(rows.map(([, text]) => text));
    parentPort.postMessage(rows.map(([i], n) => [i, answers[n]]));
  }
}

export async function classifyAll(folder, texts) {
  // Reviews of similar length together, so that little time goes into padding.
  const rows = texts.map((text, i) => [i, text]).sort((a, b) => a[1].length - b[1].length);
  const shares = Array.from({ length: WORKERS }, () => []);
  for (let n = 0; n * BATCH < rows.length; n++) {
    shares[n % WORKERS].push(rows.slice(n * BATCH, (n + 1) * BATCH));
  }
  const answers = [];
  await Promise.all(shares.filter((batches) => batches.length).map((batches) => new Promise((resolve, reject) => {
    const worker = new Worker(new URL(import.meta.url), { workerData: { folder, batches } });
    worker.on("message", (found) => found.forEach(([i, answer]) => (answers[i] = answer)));
    worker.on("error", reject);
    worker.on("exit", resolve);
  })));
  if (Object.keys(answers).length !== texts.length) throw new Error("Some reviews were not answered.");
  return answers;
}
