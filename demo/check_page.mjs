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
const SIZES = { "small phone": { width: 320, height: 568 }, phone: { width: 360, height: 740 }, laptop: { width: 1366, height: 768 } };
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

const moving = (page) => page.evaluate(() => document.getAnimations().length);
const settled = (page) => page.waitForFunction(() => document.getAnimations().every((one) => one.effect.getTiming().iterations === Infinity));

/** Charts draw themselves only when they are on the screen. */
async function checkCharts(page) {
  for (const [id, lists, bars] of [["heads", 2, 3], ["ranking", 2, 5]]) {
    assert.equal(await page.locator(`#${id} ul`).count(), lists, `#${id} has the wrong number of charts`);
    await page.locator(`#${id} ul`).last().scrollIntoViewIfNeeded();
    await page.locator(`#${id}.is-seen`).waitFor();
    await settled(page);
    const drawn = await page.locator(`#${id} li`).evaluateAll((rows) => rows.map((row) => {
      const bar = getComputedStyle(row.querySelector(".track"), "::before");
      return { value: Number(row.querySelector("b").textContent), width: parseFloat(bar.width), hidden: bar.transform.startsWith("matrix(0") };
    }));
    assert.equal(drawn.length, lists * bars);
    const scale = Math.max(...drawn.map(({ width }) => width)) / Math.max(...drawn.map(({ value }) => value));
    for (const { value, width, hidden } of drawn) {
      assert.ok(value > 0 && !hidden, `#${id} has an empty bar`);
      assert.ok(Math.abs(width - value * scale) < 3, `#${id}: a bar for ${value} is ${width}px long`);
    }
  }
  assert.match(await page.locator("#lstm-runs").textContent(), /^\d+$/);
  assert.match(await page.locator("#lstm-cost").textContent(), /^\d+%$/);
}

async function checkVotes(page) {
  const scores = [];
  for (const helpful of ["0", "20"]) {
    await page.fill("#helpful", helpful);
    await page.fill("#total", "20");
    scores.push(await page.locator("#score").textContent());
  }
  assert.notEqual(scores[0], scores[1], "the votes do not change the score");
}

async function checkThemes(page, screenshot) {
  const colours = () => page.evaluate(() => {
    const { color, backgroundColor } = getComputedStyle(document.documentElement);
    return [color, backgroundColor].map((value) => value.match(/\d+/g).slice(0, 3).reduce((sum, part) => sum + Number(part), 0));
  });
  for (const theme of ["light", "dark"]) {
    assert.equal(await page.locator("html").getAttribute("data-theme"), theme);
    const [text, background] = await colours();
    assert.ok(theme === "light" ? background > text + 300 : text > background + 300, `the ${theme} theme is hard to read`);
    await screenshot(theme);
    await page.locator("#theme").click();
  }
  assert.equal(await page.locator("html").getAttribute("data-theme"), "light");
}

async function checkPause(page) {
  assert.ok((await moving(page)) > 0, "nothing moves before the pause");
  await page.locator("#motion").click();
  assert.equal(await moving(page), 0, "something still moves after the pause");
  await page.getByRole("button", { name: "Read this review" }).click();
  await page.locator('#answer[data-ready="words"]').waitFor({ timeout: 60_000 });
  assert.equal(await moving(page), 0, "a new receipt moves after the pause");
  await page.locator("#motion").click();
  assert.ok((await moving(page)) > 0, "nothing moves after the pause has ended");
}

async function checkReducedMotion(browser, url) {
  const page = await browser.newPage({ viewport: SIZES.laptop, reducedMotion: "reduce" });
  await page.goto(url);
  await page.locator('#answer[data-ready="words"]').waitFor({ timeout: 120_000 });
  assert.equal(await page.locator("#motion").getAttribute("aria-pressed"), "false");
  assert.equal(await moving(page), 0, "the page moves although the system asks for reduced motion");
  await page.close();
  console.log("reduced motion: nothing moves");
}

async function visit(browser, url, name, viewport) {
  // A dark system must not change the light start.
  const onPhone = name.includes("phone");
  const page = await browser.newPage({ viewport, colorScheme: "dark", isMobile: onPhone, hasTouch: onPhone });
  const problems = [];
  page.on("pageerror", (error) => problems.push(error.message));
  page.on("console", (message) => message.type() === "error" && problems.push(message.text()));
  await page.goto(url);

  await page.locator("#mistakes li").first().waitFor();
  assert.ok((await page.locator("#results-rows tr").count()) > 0, "the results table is empty");

  if (onPhone) assert.equal(await page.locator("#review-status").textContent(), "Your score prints here.");
  else await page.locator("#answer[data-ready]").waitFor({ timeout: 120_000 });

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

  await checkVotes(page);
  await checkCharts(page);
  await checkPause(page);

  await settled(page);
  // Phones widen their window to fit a page that is too wide, so the window itself is no measure.
  const right = await page.evaluate(() => Math.max(document.documentElement.scrollWidth,
    ...[...document.querySelectorAll("a, button, input, textarea, li, h1, h2, h3, p")].map((part) => part.getBoundingClientRect().right)));
  assert.ok(right <= viewport.width + 0.5, `the page is ${right - viewport.width}px too wide on a ${name}`);
  const cut = await page.locator(".table-scroll").evaluate((box) => box.scrollWidth - box.clientWidth);
  assert.ok(cut <= 0, `the results table is ${cut}px too wide on a ${name}`);
  await page.locator("#results-rows").scrollIntoViewIfNeeded();
  await page.locator("#results-rows.is-seen").waitFor();
  await checkThemes(page, async (theme) => {
    if (!process.env.SCREENSHOTS) return;
    await settled(page);
    await page.screenshot({ path: join(process.env.SCREENSHOTS, `${name}-${theme}.png`), fullPage: true });
  });
  assert.deepEqual(problems, []);
  await page.close();
  console.log(`${name}: score ${score}, answer after ${seconds.toFixed(1)} s`);
}

const server = address ? null : await serve();
const url = address ?? `http://127.0.0.1:${server.address().port}/`;
if (process.env.EXPECTED_VERSION) await waitForVersion(url, process.env.EXPECTED_VERSION);
const browser = await chromium.launch({ channel: "chrome" });
try {
  await Promise.all([
    ...Object.entries(SIZES).map(([name, viewport]) => visit(browser, url, name, viewport)),
    checkReducedMotion(browser, url),
  ]);
} finally {
  await browser.close();
  server?.close();
}
