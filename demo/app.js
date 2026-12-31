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
/** The form and the receipt are next to each other. The same width is in style.css. */
const wide = matchMedia("(min-width: 58rem)");
const percent = (share, digits = 0) => `${(share * 100).toFixed(digits)}%`;

function make(tag, props = {}, ...children) {
  const element = Object.assign(document.createElement(tag), props);
  element.append(...children);
  return element;
}

const worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
const waiting = new Map();
let lastId = 0;

worker.onmessage = ({ data }) => {
  // The model loads once for all tasks, so its progress matters to the newest one too.
  if (data.step === "progress") showProgress(data.share);
  else waiting.get(data.id)?.(data);
};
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

function showProgress(share) {
  $("review-progress").hidden = share >= 1;
  $("review-progress").value = share;
  $("review-status").textContent =
    share < 1 ? `Loading the model for the first time: ${percent(share)}` : "Starting the model";
}

function showProblem() {
  $("review-progress").hidden = true;
  $("answer").hidden = $("marked").hidden = true;
  $("review-form").classList.remove("is-reading");
  $("review-status").textContent = "The model could not be loaded. Check your connection and try again.";
}

function bar(label, share) {
  const track = make("progress", { max: 1, value: share });
  track.setAttribute("aria-hidden", "true");
  return make("div", {}, make("dt", { textContent: label }), make("dd", { textContent: percent(share) }), track);
}

/** A bar as long as `share` of its column. */
function track(share) {
  const element = make("div", { className: "track" });
  element.setAttribute("aria-hidden", "true");
  element.style.setProperty("--share", share);
  return element;
}

/** Votes from the form, the predicted helpfulness if that proved useful, or null. */
function chooseHelpfulness(votes, predicted) {
  if (votes !== null) return { value: votes, note: "From the reader votes you entered." };
  if (settings.use_predicted_helpfulness) {
    return { value: predicted, note: "No votes, so the predicted value is used in the score." };
  }
  return { value: null, note: "A guess from the text, not part of the score. In our test it did not make the score better. Enter reader votes and they count." };
}

function readVotes() {
  const [helpful, total] = [$("helpful"), $("total")].map((input) => input.valueAsNumber);
  return total > 0 && helpful >= 0 ? Math.min(helpful / total, 1) : null;
}

function scoreLabel(score) {
  if (score < 3.5) return "Not recommended";
  return score < 6.5 ? "Consider" : "Recommended";
}

/** Stars behind the receipt. The share that is lit is the score. Fixed steps spread them evenly. */
const STARS = 40;
$("stars").append(...Array.from({ length: STARS }, (_, i) => {
  const star = make("i");
  const place = { "--x": (i * 0.7549) % 1, "--y": (i * 0.5698 + 0.13) % 1, "--size": 0.5 + ((i * 0.37) % 1),
    "--wait": (i * 0.29) % 1 };
  for (const [name, value] of Object.entries(place)) star.style.setProperty(name, value);
  return star;
}));

function lightStars(score) {
  [...$("stars").children].forEach((star, i) => star.classList.toggle("is-lit", i < Math.round((score / 10) * STARS)));
}

let lastAnswer = null;

/** Prints the part of the receipt that depends on reader votes. They can change without asking the model again. */
function printReceipt() {
  const { probabilities, helpfulness } = lastAnswer;
  const votes = readVotes();
  const chosen = chooseHelpfulness(votes, helpfulness);
  const score = fuzzyScore(probabilities[2], chosen.value, settings.rules);
  $("score").textContent = score.toFixed(1);
  $("score-label").textContent = scoreLabel(score);
  lightStars(score);
  $("helpfulness").replaceChildren(bar(votes === null ? "Predicted" : "Votes", votes ?? helpfulness));
  $("helpfulness-note").textContent = chosen.note;
  $("rules").replaceChildren(
    ...firedRules(probabilities[2], chosen.value, settings.rules).map((rule) =>
      make(
        "li",
        {},
        make("span", { textContent: `${rule.sentiment}, ${rule.helpfulness ?? "no votes"}` }),
        make("span", { textContent: `${percent(rule.share)} \u00d7 ${rule.score.toFixed(2)}` }),
        make("span", { className: "amount", textContent: (rule.share * rule.score).toFixed(2) }),
      ),
    ),
  );
}

function showAnswer(answer, wordCount) {
  lastAnswer = answer;
  const { probabilities, label } = answer;
  $("sentiment").replaceChildren(...LABELS.map((name, i) => bar(name, probabilities[i])));
  const likeliest = probabilities.indexOf(Math.max(...probabilities));
  $("sentiment-answer").textContent = `Answer: ${LABELS[label]}.${
    label === likeliest ? "" : " Rare answers get a small bonus, so this is not the most likely one."
  }`;
  printReceipt();
  $("words-note").textContent = "Taking out each word to see which ones matter.";
  $("review-form").classList.remove("is-reading");
  $("answer").hidden = $("marked").hidden = false;
  $("answer").dataset.ready = "sentiment";
  $("review-status").textContent = wordCount > MAX_EXPLAINED_WORDS
    ? `Only the first ${MAX_EXPLAINED_WORDS} words are marked, because each one takes time to check.` : "";
}

function showWords(words, importance, label) {
  const strongest = Math.max(...importance.map(Math.abs), 0.02);
  let turn = 0;
  $("words").replaceChildren(
    ...words.flatMap((word, i) => {
      const strength = Math.min(4, Math.round((Math.abs(importance[i] ?? 0) / strongest) * 4));
      const side = importance[i] > 0 ? "for" : "against";
      const mark = make("span", { textContent: word });
      if (strength > 0) {
        mark.className = `word is-${side}-${strength}`;
        mark.style.setProperty("--turn", turn++);
      }
      if (i < importance.length) mark.title = `${importance[i] > 0 ? "+" : ""}${(importance[i] * 100).toFixed(1)} points`;
      return [mark, " "];
    }),
  );
  $("words-note").textContent = $("words").querySelector(".word")
    ? `Yellow words pushed towards "${LABELS[label]}". Lilac words with a broken line pushed away from it.`
    : "No single word changed the answer much.";
  $("answer").dataset.ready = "words";
}

function readReview() {
  const words = cleanText($("review").value).split(" ").filter(Boolean);
  if (!words.length) return;
  let label = null;
  delete $("answer").dataset.ready;
  $("answer").hidden = true;
  $("words").textContent = words.join(" ");
  $("words-note").textContent = "";
  $("review-status").textContent = "Reading";
  $("review-form").classList.add("is-reading");
  lightStars(0);
  ask("analyse", { words, explained: Math.min(words.length, MAX_EXPLAINED_WORDS) }, (message) => {
    if (message.step === "error") showProblem();
    if (message.step === "words") showWords(words, message.importance, label);
    if (message.step === "answer") {
      label = message.label;
      showAnswer(message, words.length);
    }
  });
}

$("review-form").addEventListener("submit", (event) => {
  event.preventDefault();
  readReview();
  // On a phone the receipt is below the form and grows down, so its top has to be at the top of the screen.
  document.querySelector(".printer").scrollIntoView({ block: wide.matches ? "nearest" : "start" });
});

for (const input of [$("helpful"), $("total")]) {
  input.addEventListener("input", () => lastAnswer && !$("answer").hidden && printReceipt());
}

function showMistakes({ mistakes, reviews, wrong }) {
  $("fails-note").textContent = `The small model got ${wrong.toLocaleString("en")} of ${reviews.toLocaleString(
    "en")} test reviews wrong. These examples are made up. They show kinds of mistakes found in those reviews, and the model really gets each one wrong.`;
  $("mistakes").replaceChildren(
    ...mistakes.map((mistake) =>
      make(
        "li",
        {},
        make("h3", { textContent: mistake.kind }),
        make("p", { textContent: mistake.text }),
        make("p", {
          className: "quiet note",
          textContent: `Made up as: ${mistake.stars} of 5 stars, ${LABELS[mistake.label].toLowerCase()}. Model: ${LABELS[
            mistake.predicted].toLowerCase()}, ${percent(mistake.probability)} sure.`,
        }),
        make("button", { type: "button", textContent: "Try this one",
          onclick: () => useExample(mistake.text) }),
      ),
    ),
  );
}

function useExample(text) {
  $("review").value = text;
  $("helpful").value = $("total").value = "";
  $("review-form").requestSubmit();
  if (wide.matches) $("try").scrollIntoView();
}

function showResults(rows) {
  $("results-note").textContent = settings.results_note;
  $("results-rows").replaceChildren(
    ...rows.map(({ name, here, accuracy, macro_f1: f1, auc }) => {
      const model = make("th", { scope: "row", textContent: name });
      if (here) model.append(" ", make("span", { className: "here", textContent: "on this page" }));
      return make(
        "tr",
        { className: here ? "picked" : "" },
        model,
        make("td", { textContent: percent(accuracy, 1) }),
        make("td", { textContent: auc === null ? "none" : auc.toFixed(3) }),
        make("td", { className: "with-bar" }, make("div", {}, make("span", { textContent: f1.toFixed(3) }), track(f1))),
      );
    }),
  );
}

/** Bars from zero, one list per plot. All plots of a group share one scale. */
function showPlots(id, plots, digits) {
  const longest = Math.max(...plots.flatMap(({ bars }) => bars.map(({ value }) => value)));
  $(id).replaceChildren(
    ...plots.map(({ title, bars }) =>
      make("div", {}, make("h3", { textContent: title }), make("ul", {}, ...bars.map(({ name, value, picked }) =>
        make("li", { className: picked ? "picked" : "" }, make("span", { textContent: name }),
          track(value / longest), make("b", { textContent: value.toFixed(digits) }))))),
    ),
  );
}

$("theme").addEventListener("click", () => {
  const theme = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  document.documentElement.dataset.theme = theme;
  localStorage.setItem("reviewrank-theme", theme);
});
document.documentElement.dataset.theme = localStorage.getItem("reviewrank-theme") ?? "light";

const stillPreferred = matchMedia("(prefers-reduced-motion: reduce)").matches;
function setMotion(on) {
  document.documentElement.dataset.motion = on ? "on" : "off";
  $("motion").setAttribute("aria-pressed", on);
}
$("motion").addEventListener("click", () => {
  const on = document.documentElement.dataset.motion !== "on";
  setMotion(on);
  localStorage.setItem("reviewrank-motion", on ? "on" : "off");
});
setMotion((localStorage.getItem("reviewrank-motion") ?? (stillPreferred ? "off" : "on")) === "on");

// Charts draw themselves when they come into view.
const seen = new IntersectionObserver((entries) => {
  for (const { isIntersecting, target } of entries) {
    if (isIntersecting) {
      target.classList.add("is-seen");
      seen.unobserve(target);
    }
  }
}, { threshold: 0.25 });
for (const id of ["stack", "heads", "results-rows", "ranking"]) seen.observe($(id));

$("examples").append(
  ...Object.entries(EXAMPLES).map(([name, text]) =>
    make("button", { type: "button", textContent: name, onclick: () => useExample(text) }),
  ),
);
$("review").value = EXAMPLES.Mixed;

const read = (path) => fetch(new URL(path, import.meta.url)).then((response) => response.json());
const settings = await read("./model/settings.json");
if (settings.use_predicted_helpfulness) {
  $("how-helpfulness").textContent =
    "Reader votes say how far to trust a review. Without votes, the model predicts how helpful readers would find it.";
}
const results = await read("./results.json");
showResults(results.models);
$("lstm-runs").textContent = results.lstm.runs;
$("lstm-cost").textContent = percent(results.lstm.extra_training_time);
showPlots("heads", results.lstm.plots, 3);
showPlots("ranking", results.ranking, 4);
showMistakes(await read("./model/mistakes.json"));

// On a laptop the first example is read at once. A phone may be on mobile data, so there the visitor decides.
if (wide.matches && !navigator.connection?.saveData && !lastId) readReview();
