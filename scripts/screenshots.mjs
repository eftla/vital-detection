// Capture README screenshots of the Streamlit dashboard with Playwright (Node).
//
//   node scripts/screenshots.mjs            # starts `streamlit run app/dashboard.py` itself
//
// Writes docs/img/dashboard_live.png, docs/img/dashboard_live_valsalva.png and
// docs/img/dashboard_results.png.
import { spawn } from "node:child_process";
import { mkdirSync } from "node:fs";
import { createRequire } from "node:module";

// CommonJS resolution (honours NODE_PATH, where a global Playwright usually lives)
const { chromium } = createRequire(import.meta.url)("playwright");

const PORT = 8599;
const URL = `http://localhost:${PORT}`;
mkdirSync("docs/img", { recursive: true });

const app = spawn(".venv/bin/python", ["-m", "streamlit", "run", "app/dashboard.py",
  "--server.port", String(PORT), "--server.headless", "true"], { stdio: "ignore" });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function waitForServer() {
  for (let i = 0; i < 60; i++) {
    try {
      const r = await fetch(URL);
      if (r.ok) return;
    } catch {}
    await sleep(1000);
  }
  throw new Error("streamlit did not start");
}

async function settle(page) {
  await page.waitForSelector('[data-testid="stAppViewContainer"]');
  await page.waitForFunction(() => !document.querySelector('[data-testid="stStatusWidget"]'), null, { timeout: 60000 })
    .catch(() => {});
  await sleep(2500);
}

async function pick(page, label, option) {
  await page.getByRole("combobox", { name: label }).click();
  await page.getByRole("option", { name: option }).first().click();
  await settle(page);
}

async function playbackTime(page) {
  const txt = await page.getByText(/t = \d+ s \//).first().innerText().catch(() => "");
  const m = txt.match(/t = (\d+) s/);
  return m ? Number(m[1]) : -1;
}

async function seekTo(page, seconds) {
  // play at 20x until the playback time passes `seconds`, then pause
  await page.getByText("20×", { exact: true }).click();
  await settle(page);
  await page.getByRole("button", { name: /Play/ }).click();
  for (let i = 0; i < 240 && (await playbackTime(page)) < seconds; i++) await sleep(250);
  await page.getByRole("button", { name: /Pause/ }).click();
  await settle(page);
  console.log(`paused at t = ${await playbackTime(page)} s`);
}

try {
  await waitForServer();
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1600, height: 1900 }, deviceScaleFactor: 2 });
  await page.goto(URL);
  await settle(page);

  await seekTo(page, 150);
  await page.screenshot({ path: "docs/img/dashboard_live.png", fullPage: true });

  await pick(page, "Scenario", "Valsalva");
  await seekTo(page, 405);
  await page.screenshot({ path: "docs/img/dashboard_live_valsalva.png", fullPage: true });

  await page.getByRole("tab", { name: "Test-set results" }).click();
  await settle(page);
  await page.screenshot({ path: "docs/img/dashboard_results.png", fullPage: true });
  await browser.close();
  console.log("screenshots written to docs/img/");
} finally {
  app.kill();
}
