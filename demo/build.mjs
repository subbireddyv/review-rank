// Puts the page, its libraries and the packaged model into one folder that any web server can serve.
import { cp, mkdir, readFile, readdir, rm, writeFile } from "node:fs/promises";

const here = new URL("./", import.meta.url);
const site = new URL("site/", here);
const model = new URL(`${process.argv[2] ?? "../dist/model"}/`, here);

const copy = (from, to) => cp(new URL(from, here), new URL(to, site), { recursive: true });

await rm(site, { recursive: true, force: true });
await mkdir(new URL("vendor/", site), { recursive: true });
for (const file of ["index.html", "style.css", "app.js", "worker.js", "review.js", "fuzzy.js"]) await copy(file, file);
await copy("public/", "./");
for (const file of ["ort.wasm.min.mjs", "ort-wasm-simd-threaded.mjs", "ort-wasm-simd-threaded.wasm"]) {
  await copy(`node_modules/onnxruntime-web/dist/${file}`, `vendor/${file}`);
}
await copy("node_modules/@huggingface/tokenizers/dist/tokenizers.min.mjs", "vendor/tokenizers.min.mjs");
await cp(model, new URL("model/", site), { recursive: true });

// The page shows only numbers that are in the results folder.
const metricsOf = async (file) => JSON.parse(await readFile(new URL(`../results/${file}.json`, here))).metrics;
const average = (values) => values.reduce((sum, value) => sum + value, 0) / values.length;

const models = [];
for (const { name, file, part, here: onThisPage } of JSON.parse(await readFile(new URL("results_shown.json", here)))) {
  const metrics = await metricsOf(file);
  const found = part.split(".").filter(Boolean).reduce((value, key) => value[key], metrics);
  // Models trained with several seeds are saved with their average.
  const value = (metric) => found[metric]?.mean ?? found[metric];
  models.push({ name, here: onThisPage, accuracy: value("accuracy"), macro_f1: value("macro_f1"), auc: value("auc") });
}

const DATA = { electronics: "Electronics", home: "Home and Kitchen" };
const HEADS = { linear: "One simple layer", dense: "Dense network", lstm: "LSTM" };
const comparisons = await metricsOf("main_comparisons");
const plots = [];
for (const [data, title] of Object.entries(DATA)) {
  if (comparisons[`${data}_tuned_all_sizes_lstm_over_linear`].significant) {
    throw new Error("The page says that the LSTM brings no clear gain, but the results now say something else.");
  }
  const bars = [];
  for (const [head, name] of Object.entries(HEADS)) {
    const runs = await Promise.all([42, 43, 44].map((seed) => metricsOf(`heads_${data}/tuned_20000_${head}_seed${seed}`)));
    bars.push({ name, picked: head === "linear", value: average(runs.map((run) => run.with_offsets.macro_f1)) });
  }
  plots.push({ title, bars });
}
const runCount = (await Promise.all(Object.keys(DATA).map((data) => readdir(new URL(`../results/heads_${data}/`, here)))))
  .flat().filter((file) => /_seed\d+\.json$/.test(file)).length;
const costs = await metricsOf("head_costs");
const lstm = {
  plots, runs: runCount, extra_training_time: costs.lstm.training_ms_per_review / costs.linear.training_ms_per_review - 1,
};

const TESTS = { latest: "Each shopper's latest reviews hidden", date: "Everything after one date hidden" };
const METHODS = { similar_users: "Similar shoppers", matrix_factorisation: "Matrix factorisation",
  similar_products: "Similar products", most_popular_all_users: "Most popular", average_stars: "Average stars" };
const ranking = [];
for (const [test, title] of Object.entries(TESTS)) {
  const metrics = await metricsOf(`ranking_${test}`);
  ranking.push({ title, bars: Object.entries(METHODS).map(([method, name]) =>
    ({ name, picked: method === "similar_users", value: metrics[method]["ndcg@10"] })) });
}
if (comparisons.ranking_date_similar_users_over_most_popular.significant) {
  throw new Error("The page says that the lead in the test by date is not clear, but the results now say something else.");
}
await writeFile(new URL("results.json", site), JSON.stringify({ models, lstm, ranking }));
await writeFile(new URL("version.json", site), JSON.stringify({ version: process.env.VERSION ?? "local" }));
console.log("Built demo/site");
