import { cleanText } from "./review.js";
import { firedRules, fuzzyScore } from "./fuzzy.js";

const LABELS = ["Negative", "Neutral", "Positive"];
const MAX_EXPLAINED_WORDS = 60;
const EXAMPLES = {
  Happy: "I bought this cable to connect my laptop to the TV and it worked right away. The picture is sharp and the plug sits firmly. Great value.",
  Unhappy: "The battery died after two weeks and nobody answered my emails. The plastic feels cheap too. I want my money back.",
  Mixed: "The sound is good for the price, but the cable is too short and the left side is sometimes quiet. It is okay for travel.",
};

const $ = (id) => document.getElementById(id);
const percent = (share, digits = 0) => `${(share * 100).toFixed(digits)}%`;

function make(tag, props = {}, ...children) {
  const element = Object.assign(document.createElement(tag), props);
  element.append(...children);
  return element;
}

const worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
const waiting = new Map();
let lastId = 0;

worker.onmessage = ({ data }) => waiting.get(data.id)?.(data);
// Without this a phone that cannot start the worker would wait forever.
worker.onerror = () => {
  for (const handle of waiting.values()) handle({ step: "error", message: "the worker did not start" });
};

/** Starts a task. Only the answers to the newest task of a kind are shown. */
const newest = {};
function ask(task, input, handle) {
  const id = ++lastId;
  newest[task] = id;
  waiting.set(id, (message) => {
    if (newest[task] === id) handle(message);
  });
  worker.postMessage({ id, task, ...input });
}

function showProgress(name, share) {
  $(`${name}-progress`).hidden = share >= 1;
  $(`${name}-progress`).value = share;
  $(`${name}-status`).textContent =
    share < 1 ? `Loading the model for the first time: ${percent(share)}` : "Starting the model";
}

function showProblem(name) {
  $(`${name}-progress`).hidden = true;
  $(`${name}-status`).textContent = "The model could not be loaded. Check your connection and try again.";
}

function bar(label, share) {
  const track = make("progress", { max: 1, value: share });
  track.setAttribute("aria-hidden", "true");
  return make("div", {}, make("dt", { textContent: label }), make("dd", { textContent: percent(share) }), track);
}

/** Votes from the form, the predicted helpfulness if that proved useful, or null. */
function chooseHelpfulness(votes, predicted) {
  if (votes !== null) return { value: votes, note: "From the reader votes you entered." };
  if (settings.use_predicted_helpfulness) {
    return { value: predicted, note: "No votes, so the predicted value is used in the score." };
  }
  return { value: null, note: "A prediction from the text. It is not used in the score, because it did not improve the score in our test. Enter votes to use them." };
}

function readVotes() {
  const [helpful, total] = [$("helpful"), $("total")].map((input) => input.valueAsNumber);
  return total > 0 && helpful >= 0 ? Math.min(helpful / total, 1) : null;
}

function scoreLabel(score) {
  if (score < 3.5) return "Not recommended";
  return score < 6.5 ? "Consider" : "Recommended";
}

function showAnswer({ probabilities, label, helpfulness }, votes, wordCount) {
  const chosen = chooseHelpfulness(votes, helpfulness);
  const score = fuzzyScore(probabilities[2], chosen.value, settings.rules);
  $("score").textContent = score.toFixed(1);
  $("score-label").textContent = scoreLabel(score);
  $("sentiment").replaceChildren(...LABELS.map((name, i) => bar(name, probabilities[i])));
  const likeliest = probabilities.indexOf(Math.max(...probabilities));
  $("sentiment-answer").textContent = `Answer: ${LABELS[label]}.${
    label === likeliest ? "" : " Rare answers get a small bonus, so this is not the most likely one."
  }`;
  $("helpfulness").replaceChildren(bar(votes === null ? "Predicted" : "Votes", votes ?? helpfulness));
  $("helpfulness-note").textContent = chosen.note;
  $("rules").replaceChildren(
    ...firedRules(probabilities[2], chosen.value, settings.rules).map((rule) =>
      make(
        "li",
        {},
        make("span", {
          textContent: `If the review is ${rule.sentiment}${
            rule.helpfulness ? ` and ${rule.helpfulness}` : " and has no votes"
          }, the score is ${rule.score.toFixed(1)}`,
        }),
        make("strong", { textContent: percent(rule.share) }),
      ),
    ),
  );
  $("words-note").textContent = "Taking out each word to see which ones matter.";
  $("answer").hidden = false;
  $("answer").dataset.ready = "sentiment";
  $("review-status").textContent = wordCount > MAX_EXPLAINED_WORDS
    ? `Only the first ${MAX_EXPLAINED_WORDS} words are coloured, because each one takes time to check.` : "";
}

function showWords(words, importance, label) {
  const strongest = Math.max(...importance.map(Math.abs), 0.02);
  $("words").replaceChildren(
    ...words.flatMap((word, i) => {
      const strength = Math.min(4, Math.round((Math.abs(importance[i] ?? 0) / strongest) * 4));
      const side = importance[i] > 0 ? "for" : "against";
      const mark = make("span", { textContent: word });
      if (strength > 0) mark.className = `word is-${side}-${strength}`;
      if (i < importance.length) mark.title = `${importance[i] > 0 ? "+" : ""}${(importance[i] * 100).toFixed(1)} points`;
      return [mark, " "];
    }),
  );
  $("words-note").textContent = $("words").querySelector(".word")
    ? `Blue words pushed towards "${LABELS[label]}", orange words pushed away from it.`
    : "No single word changed the answer much.";
  $("answer").dataset.ready = "words";
}

$("review-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const words = cleanText($("review").value).split(" ").filter(Boolean);
  if (!words.length) return;
  const votes = readVotes();
  let label = null;
  delete $("answer").dataset.ready;
  $("words").textContent = words.join(" ");
  $("review-status").textContent = "Reading";
  ask("analyse", { words, explained: Math.min(words.length, MAX_EXPLAINED_WORDS) }, (message) => {
    if (message.step === "progress") showProgress("review", message.share);
    if (message.step === "error") showProblem("review");
    if (message.step === "words") showWords(words, message.importance, label);
    if (message.step === "answer") {
      label = message.label;
      showAnswer(message, votes, words.length);
      $("answer").scrollIntoView({ block: "nearest" });
    }
  });
});

$("search-form").addEventListener("submit", (event) => {
  event.preventDefault();
  $("search-status").textContent = "Searching";
  ask("search", { question: $("question").value }, (message) => {
    if (message.step === "progress") showProgress("search", message.share);
    if (message.step === "error") showProblem("search");
    if (message.step === "found") {
      $("search-status").textContent = "The five closest reviews";
      $("found").replaceChildren(
        ...message.reviews.map(({ text, stars }) =>
          make("li", { className: "panel" }, make("p", { textContent: text }), starsLine(stars)),
        ),
      );
    }
  });
});

const starsLine = (stars) => make("p", { className: "quiet note", textContent: `${stars} of 5 stars from the buyer` });

function showMistakes({ mistakes, reviews, wrong }) {
  $("fails-note").textContent = `The small model got ${wrong.toLocaleString("en")} of ${reviews.toLocaleString(
    "en")} test reviews wrong. These are real ones, sorted into kinds after reading them.`;
  $("mistakes").replaceChildren(
    ...mistakes.map((mistake) =>
      make(
        "li",
        { className: "panel" },
        make("h3", { textContent: mistake.kind }),
        make("p", { textContent: mistake.text }),
        make("p", {
          className: "quiet note",
          textContent: `Buyer: ${mistake.stars} of 5 stars, ${LABELS[mistake.label].toLowerCase()}. Model: ${LABELS[
            mistake.predicted].toLowerCase()}, ${percent(mistake.probability)} sure.`,
        }),
        make("button", { className: "button is-soft", type: "button", textContent: "Try this one",
          onclick: () => useExample(mistake.text) }),
      ),
    ),
  );
}

function useExample(text) {
  $("review").value = text;
  $("helpful").value = $("total").value = "";
  $("review-form").requestSubmit();
  $("review").scrollIntoView({ block: "center" });
}

function showResults(rows) {
  $("results-note").textContent = settings.results_note;
  $("results-rows").replaceChildren(
    ...rows.map(({ name, accuracy, macro_f1: f1, auc }) =>
      make(
        "tr",
        {},
        make("th", { scope: "row", textContent: name }),
        make("td", { textContent: percent(accuracy, 1) }),
        make("td", { textContent: f1.toFixed(3) }),
        make("td", { textContent: auc === null ? "none" : auc.toFixed(3) }),
      ),
    ),
  );
}

$("theme").addEventListener("click", () => {
  const theme = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  document.documentElement.dataset.theme = theme;
  localStorage.setItem("theme", theme);
});
document.documentElement.dataset.theme = localStorage.getItem("theme") ?? "dark";

$("examples").append(
  ...Object.entries(EXAMPLES).map(([name, text]) =>
    make("button", { type: "button", textContent: name, onclick: () => ($("review").value = text) }),
  ),
);
$("review").value = EXAMPLES.Mixed;

const read = (path) => fetch(new URL(path, import.meta.url)).then((response) => response.json());
const settings = await read("./model/settings.json");
if (settings.use_predicted_helpfulness) {
  $("how-helpfulness").textContent =
    "Reader votes say how far to trust a review. Without votes, the model predicts how helpful readers would find it.";
}
showResults(await read("./results.json"));
showMistakes(await read("./model/mistakes.json"));
