// Puts the page, its libraries and the packaged model into one folder that any web server can serve.
import { cp, mkdir, readFile, rm, writeFile } from "node:fs/promises";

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
const shown = JSON.parse(await readFile(new URL("results_shown.json", here)));
const rows = [];
for (const { name, file, part } of shown) {
  const { metrics } = JSON.parse(await readFile(new URL(`../results/${file}.json`, here)));
  const found = part.split(".").filter(Boolean).reduce((value, key) => value[key], metrics);
  // Models trained with several seeds are saved with their average.
  const value = (metric) => found[metric]?.mean ?? found[metric];
  rows.push({ name, accuracy: value("accuracy"), macro_f1: value("macro_f1"), auc: value("auc") });
}
await writeFile(new URL("results.json", site), JSON.stringify(rows));
await writeFile(new URL("version.json", site), JSON.stringify({ version: process.env.VERSION ?? "local" }));
console.log("Built demo/site");
