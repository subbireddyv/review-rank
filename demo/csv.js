// Reads comma-separated files and adds columns without changing what is already there.
import { cleanText } from "./review.js";

const LABELS = ["negative", "neutral", "positive"];
export const NEW_COLUMNS = ["predicted_sentiment", "predicted_helpfulness"];

/** Returns for each row its values and its original text. Quoted values may hold commas and line breaks. */
export function readRows(csv) {
  const rows = [];
  let values = [], value = "", quoted = false, start = 0;
  const endRow = (end) => {
    values.push(value);
    if (end > start) rows.push({ values, original: csv.slice(start, end) });
    values = [];
    value = "";
  };
  for (let i = 0; i < csv.length; i++) {
    const letter = csv[i];
    if (quoted) {
      if (letter !== '"') value += letter;
      else if (csv[i + 1] === '"') value += csv[++i];
      else quoted = false;
    } else if (letter === '"' && value === "") {
      quoted = true;
    } else if (letter === ",") {
      values.push(value);
      value = "";
    } else if (letter === "\n" || letter === "\r") {
      endRow(i);
      if (letter === "\r" && csv[i + 1] === "\n") i++;
      start = i + 1;
    } else {
      value += letter;
    }
  }
  if (quoted) throw new Error("A quotation mark is opened but never closed.");
  endRow(csv.length);
  return rows;
}

/** `classify` gets the cleaned texts and returns an answer for each. Rows without text get empty answers. */
export async function addPredictions(csv, column, classify) {
  const [header, ...rows] = readRows(csv);
  if (!header) throw new Error("The file is empty.");
  const names = header.values.map((name) => name.replace(/^\uFEFF/, ""));
  const matches = names.filter((name) => name === column).length;
  if (matches !== 1) {
    throw new Error(`The file has ${matches || "no"} columns named "${column}". Its columns are: ${names.join(", ")}`);
  }
  const taken = NEW_COLUMNS.find((name) => names.includes(name));
  if (taken) throw new Error(`The file already has a column named "${taken}".`);
  rows.forEach(({ values }, i) => {
    if (values.length !== names.length) {
      throw new Error(`Review ${i + 1} has ${values.length} values, but there are ${names.length} columns.`);
    }
  });

  const texts = rows.map(({ values }) => cleanText(values[names.indexOf(column)]));
  const answers = await classify(texts.filter(Boolean));
  let next = 0;
  const added = texts.map((text) => {
    if (!text) return ",";
    const { label, helpfulness } = answers[next++];
    return `${LABELS[label]},${helpfulness.toFixed(3)}`;
  });
  const lineEnd = csv.includes("\r\n") ? "\r\n" : "\n";
  const lines = [`${header.original},${NEW_COLUMNS}`, ...rows.map(({ original }, i) => `${original},${added[i]}`)];
  return { csv: lines.join(lineEnd) + lineEnd, scored: answers.length, empty: rows.length - answers.length };
}
