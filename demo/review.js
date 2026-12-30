// Runs the exported models. The page, the tests and the model check all use this file.

/** The same cleaning as clean_text in data_loader.py. */
export function cleanText(text) {
  return text
    .replace(/<[^>]+>/g, " ")
    .replace(/[^\p{L}\p{N}_\s.,!?]/gu, " ")
    .replace(/\s+/g, " ")
    .trim();
}

export function softmax(logits) {
  const top = Math.max(...logits);
  const shifted = logits.map((x) => Math.exp(x - top));
  const total = shifted.reduce((a, b) => a + b, 0);
  return shifted.map((x) => x / total);
}

/** Pick a class after adding an offset to each log probability, like decide in decision.py. */
export function decide(probabilities, offsets) {
  const values = probabilities.map((p, i) => Math.log(Math.max(p, 1e-9)) + offsets[i]);
  return values.indexOf(Math.max(...values));
}

class Encoder {
  constructor(ort, tokenizer, session, maxTokens) {
    Object.assign(this, { ort, tokenizer, session, maxTokens });
  }

  tokens(text) {
    const ids = this.tokenizer.encode(text).ids;
    if (ids.length <= this.maxTokens) return ids;
    // Keep the closing token, because the model always saw one in training.
    return [...ids.slice(0, this.maxTokens - 1), ids[ids.length - 1]];
  }

  async run(texts) {
    const rows = texts.map((text) => this.tokens(text));
    const width = Math.max(...rows.map((row) => row.length));
    const ids = new BigInt64Array(rows.length * width);
    const mask = new BigInt64Array(rows.length * width);
    rows.forEach((row, r) =>
      row.forEach((id, i) => {
        ids[r * width + i] = BigInt(id);
        mask[r * width + i] = 1n;
      }),
    );
    const shape = [rows.length, width];
    return this.session.run({
      input_ids: new this.ort.Tensor("int64", ids, shape),
      attention_mask: new this.ort.Tensor("int64", mask, shape),
    });
  }
}

export class Classifier extends Encoder {
  constructor(ort, tokenizer, session, settings) {
    super(ort, tokenizer, session, settings.max_tokens);
    this.settings = settings;
  }

  /** Returns for each text the three calibrated probabilities, the answer and the helpfulness. */
  async classify(texts) {
    const output = await this.run(texts);
    return texts.map((_, i) => {
      const logits = Array.from(output.sentiment.data.slice(i * 3, i * 3 + 3));
      const probabilities = softmax(logits.map((x) => x / this.settings.temperature));
      return {
        probabilities,
        label: decide(probabilities, this.settings.offsets),
        helpfulness: 1 / (1 + Math.exp(-output.helpfulness.data[i])),
      };
    });
  }

  /** How much the probability of `label` drops without each of the first `count` words. */
  async wordImportance(words, label, count = words.length) {
    const [{ probabilities }] = await this.classify([words.join(" ")]);
    const importance = [];
    for (let start = 0; start < count; start += 8) {
      const texts = words
        .slice(start, Math.min(start + 8, count))
        .map((_, i) => words.filter((_, j) => j !== start + i).join(" "));
      const answers = await this.classify(texts);
      importance.push(...answers.map((answer) => probabilities[label] - answer.probabilities[label]));
    }
    return importance;
  }
}

export class ReviewSearch extends Encoder {
  /** `vectors` holds one row of 8-bit numbers per review. */
  constructor(ort, tokenizer, session, reviews, vectors) {
    super(ort, tokenizer, session, 128);
    Object.assign(this, { reviews, vectors });
  }

  async find(question, count = 5) {
    const output = await this.run([cleanText(question)]);
    const query = output.vector.data;
    const scores = this.reviews.map((_, r) => {
      let dot = 0;
      for (let i = 0; i < query.length; i++) dot += query[i] * this.vectors[r * query.length + i];
      return dot / 127;
    });
    return scores
      .map((score, r) => ({ score, ...this.reviews[r] }))
      .sort((a, b) => b.score - a.score)
      .slice(0, count);
  }
}
