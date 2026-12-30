// Usage: node demo/score_csv.mjs <reviews.csv> <new.csv> --text <column> [--model <package folder>]
// Copies a CSV file and adds the sentiment and predicted helpfulness of each review.
import { existsSync } from "node:fs";
import { readFile, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { parseArgs } from "node:util";

const USAGE = "Usage: node demo/score_csv.mjs <reviews.csv> <new.csv> --text <column>";

function readArguments() {
  const { values, positionals } = parseArgs({
    allowPositionals: true,
    options: {
      text: { type: "string" },
      model: { type: "string", default: fileURLToPath(new URL("../dist/model", import.meta.url)) },
    },
  });
  if (positionals.length !== 2 || !values.text) throw new Error(USAGE);
  return { input: positionals[0], output: positionals[1], column: values.text, folder: values.model };
}

async function readText(path) {
  try {
    // The byte order mark that Excel writes is kept, so that Excel can read the new file as well.
    return new TextDecoder("utf-8", { fatal: true, ignoreBOM: true }).decode(await readFile(path));
  } catch (error) {
    if (error.code === "ENOENT") throw new Error(`There is no file ${path}.`);
    if (error instanceof TypeError) throw new Error(`${path} is not saved as UTF-8. In Excel, choose "CSV UTF-8".`);
    throw error;
  }
}

async function main() {
  const { input, output, column, folder } = readArguments();
  // Only a new file is ever written, so neither the input nor any other file can be lost.
  if (existsSync(output)) throw new Error(`${output} already exists. Choose another name for the new file.`);
  if (!existsSync(join(folder, "classifier.onnx"))) {
    throw new Error(`There is no model in ${folder}. The README says how to download it.`);
  }
  const csv = await readText(input);
  // Loaded only now, so that the messages above also appear before the packages are installed.
  const [{ addPredictions }, { classifyAll }] = await Promise.all([import("./csv.js"), import("./classify_all.mjs")]);
  const result = await addPredictions(csv, column, (texts) => classifyAll(folder, texts));
  await writeFile(output, result.csv, { flag: "wx" });
  const skipped = result.empty ? ` ${result.empty} rows without text got empty answers.` : "";
  console.log(`Read ${result.scored} reviews and wrote ${output}.${skipped}`);
}

try {
  await main();
} catch (error) {
  console.error(error.message);
  process.exitCode = 1;
}
