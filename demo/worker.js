import * as ort from "./vendor/ort.wasm.min.mjs";
import { Tokenizer } from "./vendor/tokenizers.min.mjs";
import { Classifier, ReviewSearch } from "./review.js";

ort.env.wasm.wasmPaths = new URL("./vendor/", import.meta.url).href;
// More threads need special response headers that GitHub Pages cannot send.
ort.env.wasm.numThreads = 1;

const json = (path) => download(path).then((response) => response.json());

async function download(path) {
  const response = await fetch(new URL(`./model/${path}`, import.meta.url));
  if (!response.ok) throw new Error(`${path}: ${response.status}`);
  return response;
}

async function downloadWithProgress(path, size, report) {
  const response = await download(path);
  const data = new Uint8Array(size);
  let received = 0;
  for (const reader = response.body.getReader(); ; ) {
    const { done, value } = await reader.read();
    if (done) break;
    data.set(value, received);
    received += value.length;
    report(received / size);
  }
  return data;
}

async function loadModel(name, report) {
  const settings = await json("settings.json");
  const [tokenizer, tokenizerSettings, weights] = await Promise.all([
    json(`${name}_tokenizer.json`),
    json(`${name}_tokenizer_config.json`),
    downloadWithProgress(`${name}.onnx`, settings.sizes[name], report),
  ]);
  const session = await ort.InferenceSession.create(weights);
  return { settings, session, tokenizer: new Tokenizer(tokenizer, tokenizerSettings) };
}

/** Loads something once. After a failed download the next call tries again. */
function once(load) {
  let loading = null;
  return (report) => {
    loading ??= load(report).catch((error) => {
      loading = null;
      throw error;
    });
    return loading;
  };
}

const classifier = once(async (report) => {
  const { settings, session, tokenizer } = await loadModel("classifier", report);
  return new Classifier(ort, tokenizer, session, settings);
});

const search = once(async (report) => {
  const [{ session, tokenizer }, reviews, vectors] = await Promise.all([
    loadModel("search", report),
    json("reviews.json"),
    download("vectors.bin").then((response) => response.arrayBuffer()),
  ]);
  return new ReviewSearch(ort, tokenizer, session, reviews, new Int8Array(vectors));
});

const tasks = {
  async analyse({ words, explained }, reply, report) {
    const model = await classifier(report);
    const [answer] = await model.classify([words.join(" ")]);
    reply({ step: "answer", ...answer });
    const importance = await model.wordImportance(words, answer.label, explained);
    reply({ step: "words", importance });
  },
  async search({ question }, reply, report) {
    const model = await search(report);
    reply({ step: "found", reviews: await model.find(question) });
  },
};

// One task at a time, because the engine cannot run two at once.
let queue = Promise.resolve();

self.onmessage = ({ data }) => {
  const reply = (message) => self.postMessage({ id: data.id, ...message });
  const report = (share) => reply({ step: "progress", share });
  queue = queue
    .then(() => tasks[data.task](data, reply, report))
    .catch((error) => reply({ step: "error", message: String(error.message ?? error) }));
};
