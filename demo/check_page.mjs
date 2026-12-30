// Usage: node check_page.mjs [address] [--any-answer]
// Opens the page in a real browser at phone and laptop size and uses it like a visitor.
// Without an address it serves demo/site itself.
import assert from "node:assert/strict";
import { createServer } from "node:http";
import { readFile } from "node:fs/promises";
import { extname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { chromium } from "playwright-core";

const anyAnswer = process.argv.includes("--any-answer");
const address = process.argv.slice(2).find((option) => option.startsWith("http"));
const TYPES = { ".html": "text/html", ".js": "text/javascript", ".mjs": "text/javascript", ".css": "text/css",
  ".svg": "image/svg+xml", ".json": "application/json", ".wasm": "application/wasm", ".woff2": "font/woff2" };
const SIZES = { phone: { width: 360, height: 740 }, laptop: { width: 1366, height: 768 } };
const UNHAPPY = "Terrible. It broke after two days, the sound is awful and I want my money back.";

function serve() {
  const site = fileURLToPath(new URL("site/", import.meta.url));
  const server = createServer(async (request, response) => {
    const path = new URL(request.url, "http://localhost").pathname;
    try {
      const body = await readFile(join(site, path === "/" ? "index.html" : path));
      response.writeHead(200, { "content-type": TYPES[extname(path)] ?? (path === "/" ? "text/html" : "application/octet-stream") });
      response.end(body);
    } catch {
      response.writeHead(404).end();
    }
  });
  return new Promise((resolve) => server.listen(0, "127.0.0.1", () => resolve(server)));
}

/** Pages can show the previous version for some minutes after a release. */
async function waitForVersion(url, expected) {
  for (let attempt = 0; attempt < 30; attempt++) {
    const response = await fetch(new URL(`version.json?now=${Date.now()}`, url));
    if (response.ok && (await response.json()).version === expected) return;
    await new Promise((resolve) => setTimeout(resolve, 20_000));
  }
  throw new Error(`${url} does not show version ${expected}`);
}

async function visit(browser, url, name, viewport) {
  const page = await browser.newPage({ viewport, isMobile: name === "phone", hasTouch: name === "phone" });
  const problems = [];
  page.on("pageerror", (error) => problems.push(error.message));
  page.on("console", (message) => message.type() === "error" && problems.push(message.text()));
  await page.goto(url);

  await page.locator("#mistakes li").first().waitFor();
  assert.ok((await page.locator("#results-rows tr").count()) > 0, "the results table is empty");

  await page.fill("#review", UNHAPPY);
  const started = Date.now();
  await page.getByRole("button", { name: "Read this review" }).click();
  await page.locator('#answer[data-ready="words"]').waitFor({ timeout: 120_000 });
  const seconds = (Date.now() - started) / 1000;
  const score = Number(await page.locator("#score").textContent());
  assert.ok(score >= 0 && score <= 10, `score ${score}`);
  assert.ok((await page.locator("#rules li").count()) > 0, "no fuzzy rules are shown");
  if (!anyAnswer) {
    assert.match(await page.locator("#sentiment-answer").textContent(), /Negative/);
    assert.ok(score < 3.5, `an unhappy review scored ${score}`);
    assert.ok((await page.locator("#words .word").count()) > 0, "no words are highlighted");
  }

  for (const example of anyAnswer ? [] : await page.locator("#mistakes li").all()) {
    const shown = await example.locator(".note").textContent();
    const [, meant, answered] = shown.match(/stars, (\w+)\. Model: (\w+)/);
    assert.notEqual(answered, meant, shown);
    await example.getByRole("button", { name: "Try this one" }).click();
    await page.locator('#answer[data-ready="words"]').waitFor({ timeout: 60_000 });
    assert.match((await page.locator("#sentiment-answer").textContent()).toLowerCase(), new RegExp(`answer: ${answered}`), shown);
  }

  const sideways = await page.evaluate(() => document.documentElement.scrollWidth - innerWidth);
  assert.ok(sideways <= 0, `the page is ${sideways}px too wide on a ${name}`);
  const cut = await page.locator(".table-scroll").evaluate((box) => box.scrollWidth - box.clientWidth);
  assert.ok(cut <= 0, `the results table is ${cut}px too wide on a ${name}`);
  assert.deepEqual(problems, []);
  if (process.env.SCREENSHOTS) {
    await page.screenshot({ path: join(process.env.SCREENSHOTS, `${name}.png`), fullPage: true });
  }
  await page.close();
  console.log(`${name}: score ${score}, first answer with loading ${seconds.toFixed(1)} s`);
}

const server = address ? null : await serve();
const url = address ?? `http://127.0.0.1:${server.address().port}/`;
if (process.env.EXPECTED_VERSION) await waitForVersion(url, process.env.EXPECTED_VERSION);
const browser = await chromium.launch({ channel: "chrome" });
try {
  for (const [name, viewport] of Object.entries(SIZES)) await visit(browser, url, name, viewport);
} finally {
  await browser.close();
  server?.close();
}
