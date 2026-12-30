// Loads a packaged model in Node, with the same engine and code as the page.
import { readFile } from "node:fs/promises";
import { join } from "node:path";
import { Tokenizer } from "@huggingface/tokenizers";
import * as ort from "onnxruntime-web/wasm";
import { Classifier } from "./review.js";

export async function loadClassifier(folder, threads = 4) {
  ort.env.wasm.numThreads = threads;
  const json = async (file) => JSON.parse(await readFile(join(folder, file), "utf8"));
  const settings = await json("settings.json");
  const tokenizer = new Tokenizer(
    await json("classifier_tokenizer.json"),
    await json("classifier_tokenizer_config.json"),
  );
  const session = await ort.InferenceSession.create(await readFile(join(folder, "classifier.onnx")));
  return new Classifier(ort, tokenizer, session, settings);
}
