// The same rules as fuzzy_rules.py. tests/fuzzy_cases.json checks that both give the same scores.
export const SENTIMENT_GROUPS = ["negative", "mixed", "positive"];
export const HELPFULNESS_GROUPS = ["unhelpful", "disputed", "helpful"];

/** Share of a value in three groups, falling in a straight line from one peak to the next. */
export function memberships(value, [low, middle, high]) {
  const v = Math.min(Math.max(value, low), high);
  if (v <= middle) {
    const share = (v - low) / (middle - low);
    return [1 - share, share, 0];
  }
  const share = (v - middle) / (high - middle);
  return [0, 1 - share, share];
}

/** The rules behind one score, strongest first. `helpfulness` is null when it is unknown. */
export function firedRules(positive, helpfulness, rules) {
  const sentiment = memberships(positive, rules.sentiment_peaks);
  const fired = [];
  if (helpfulness === null) {
    sentiment.forEach((share, i) =>
      fired.push({ sentiment: SENTIMENT_GROUPS[i], helpfulness: null, share, score: rules.scores_without_votes[i] }),
    );
  } else {
    const trust = memberships(helpfulness, rules.helpfulness_peaks);
    sentiment.forEach((s, i) =>
      trust.forEach((h, j) =>
        fired.push({
          sentiment: SENTIMENT_GROUPS[i],
          helpfulness: HELPFULNESS_GROUPS[j],
          share: s * h,
          score: rules.scores[i][j],
        }),
      ),
    );
  }
  return fired.filter((rule) => rule.share > 0).sort((a, b) => b.share - a.share);
}

export function fuzzyScore(positive, helpfulness, rules) {
  return firedRules(positive, helpfulness, rules).reduce((sum, rule) => sum + rule.share * rule.score, 0);
}
