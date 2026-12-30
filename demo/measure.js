/** Accuracy, macro F1 and one-against-rest AUC, like evaluate.py. */
export function measure(labels, answers) {
  const table = [0, 1, 2].map(() => [0, 0, 0]);
  labels.forEach((label, i) => table[label][answers[i].label]++);
  const f1 = [0, 1, 2].map((c) => {
    const row = table[c].reduce((a, b) => a + b);
    const column = table.reduce((sum, r) => sum + r[c], 0);
    return row + column ? (2 * table[c][c]) / (row + column) : 0;
  });
  const aucs = [0, 1, 2].map((c) => auc(labels.map((l) => l === c), answers.map((a) => a.probabilities[c])));
  return {
    reviews: labels.length,
    accuracy: (table[0][0] + table[1][1] + table[2][2]) / labels.length,
    macro_f1: f1.reduce((a, b) => a + b) / 3,
    auc: aucs.reduce((a, b) => a + b) / 3,
  };
}

/** The chance that a random yes scores higher than a random no. Equal scores count half. */
function auc(isYes, scores) {
  const order = scores.map((_, i) => i).sort((a, b) => scores[a] - scores[b]);
  let rankSum = 0;
  for (let start = 0; start < order.length; ) {
    let end = start;
    while (end < order.length && scores[order[end]] === scores[order[start]]) end++;
    for (let i = start; i < end; i++) if (isYes[order[i]]) rankSum += (start + end + 1) / 2;
    start = end;
  }
  const yes = isYes.filter(Boolean).length;
  return (rankSum - (yes * (yes + 1)) / 2) / (yes * (isYes.length - yes));
}

/** Compare a model with the limits in model_check.json. Returns the reasons to block it. */
export function reasonsToBlock(metrics, limits) {
  const reasons = [];
  for (const [name, limit] of Object.entries(limits.metrics)) {
    const value = metrics[name];
    const lowest = limit.released - limit.allowed_drop;
    if (!(value > limit.tfidf)) reasons.push(`${name} ${value.toFixed(4)} does not beat TF-IDF at ${limit.tfidf}`);
    if (!(value >= lowest)) reasons.push(`${name} ${value.toFixed(4)} is below ${lowest.toFixed(4)}, the released model minus the allowed drop`);
  }
  return reasons;
}
