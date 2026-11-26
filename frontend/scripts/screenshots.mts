/**
 * README screenshots and the demo GIF, taken from a running deployment with the seeded demo
 * account (backend/scripts/seed_demo.py: jd01 analyzed, jd02 applied, two evaluated
 * interview sessions on jd01).
 *
 *   cd frontend
 *   pnpm exec playwright install chromium     # once (WSL may need --with-deps, with sudo)
 *   SUPABASE_URL=… SUPABASE_SECRET_KEY=… SHOTS_EMAIL=… pnpm shots
 *
 * Writes documents, tracker-board, fit-analysis, cover-letter, interview-feedback and
 * weaknesses .png, plus demo.gif. The nav shows "Account" instead of the account's email.
 *
 * Env:
 *   SHOTS_BASE_URL       the web app (default: production)
 *   SHOTS_API_URL        the API, pinged first to wake Render's free plan (optional)
 *   SUPABASE_URL         falls back to NEXT_PUBLIC_SUPABASE_URL
 *   SUPABASE_SECRET_KEY  sb_secret_…: mints a magic link, since Turnstile blocks scripted
 *                        password sign-in (same approach as backend/scripts/smoke.py)
 *   SHOTS_EMAIL          the demo account's email address
 *   SHOTS_OUT            output directory (default: ../docs/img)
 *   SHOTS_VIDEO=0        skip the GIF recording
 *
 * If the demo account has no cover letter for the job, one is generated through the UI
 * (one writer + one verifier call, about $0.002). The GIF needs ffmpeg on PATH; without it
 * the .webm is kept and the conversion command is printed.
 */
import { spawnSync } from "node:child_process";
import { mkdirSync, renameSync, rmSync } from "node:fs";
import { join, resolve } from "node:path";

import { chromium, type Browser, type BrowserContext, type Page } from "playwright";

const BASE_URL = (process.env.SHOTS_BASE_URL ?? "https://career-pilot-indol-omega.vercel.app").replace(/\/$/, "");
const API_URL = process.env.SHOTS_API_URL?.replace(/\/$/, "");
const SUPABASE_URL = (process.env.SUPABASE_URL ?? process.env.NEXT_PUBLIC_SUPABASE_URL ?? "").replace(/\/$/, "");
const SECRET_KEY = process.env.SUPABASE_SECRET_KEY ?? "";
const EMAIL = process.env.SHOTS_EMAIL ?? "";
const OUT = resolve(process.env.SHOTS_OUT ?? "../docs/img");
const VIDEO = process.env.SHOTS_VIDEO !== "0";

const VIEWPORT = { width: 1280, height: 800 };
const SLOW = 90_000; // LLM-backed pages and Render cold starts

function fail(message: string): never {
  console.error(`screenshots: ${message}`);
  process.exit(1);
}

async function wakeApi(): Promise<void> {
  if (!API_URL) return;
  const deadline = Date.now() + 90_000;
  while (Date.now() < deadline) {
    try {
      const response = await fetch(`${API_URL}/health`, { signal: AbortSignal.timeout(30_000) });
      if (response.ok) return;
    } catch {
      // still waking up
    }
    await new Promise((r) => setTimeout(r, 3_000));
  }
  fail(`${API_URL}/health didn't answer within 90 s`);
}

/** A one-time token hash for the demo account; the app's /auth/confirm route turns it into a
 * session cookie. Never printed. */
async function magicLinkTokenHash(): Promise<string> {
  const response = await fetch(`${SUPABASE_URL}/auth/v1/admin/generate_link`, {
    method: "POST",
    headers: {
      apikey: SECRET_KEY,
      Authorization: `Bearer ${SECRET_KEY}`,
      "Content-Type": "application/json",
    },
    body: JSON.stringify({ type: "magiclink", email: EMAIL }),
  });
  if (!response.ok) fail(`generate_link: ${response.status} ${(await response.text()).slice(0, 200)}`);
  const body = (await response.json()) as { hashed_token?: string; properties?: { hashed_token?: string } };
  const hash = body.hashed_token ?? body.properties?.hashed_token;
  if (!hash) fail("generate_link returned no hashed_token");
  return hash;
}

/** Show "Account" instead of the signed-in email in the nav, in every page of the context. */
async function hideEmail(context: BrowserContext): Promise<void> {
  await context.addInitScript(() => {
    const css =
      'a[href="/account"] > span:first-child { font-size: 0 }' +
      'a[href="/account"] > span:first-child::after { content: "Account"; font-size: 0.875rem }';
    document.addEventListener("DOMContentLoaded", () => {
      const style = document.createElement("style");
      style.textContent = css;
      document.head.append(style);
    });
  });
}

async function signIn(context: BrowserContext): Promise<Page> {
  await hideEmail(context);
  const page = await context.newPage();
  const hash = await magicLinkTokenHash();
  await page.goto(`${BASE_URL}/auth/confirm?token_hash=${encodeURIComponent(hash)}&type=email&next=/jobs`);
  await page.waitForURL(/\/jobs/, { timeout: SLOW }).catch(() => fail(`sign-in ended at ${page.url()}`));
  return page;
}

function card(page: Page, title: string | RegExp) {
  return page
    .locator('[data-slot="card"]')
    .filter({ has: page.locator('[data-slot="card-title"]', { hasText: title }) })
    .first();
}

async function settle(page: Page): Promise<void> {
  await page.waitForLoadState("networkidle").catch(() => {});
  await page.waitForTimeout(400); // let transitions finish
}

/** Scroll `target` to the top of the viewport (with a little margin) and capture the viewport. */
async function shotAt(page: Page, target: ReturnType<Page["locator"]>, file: string): Promise<void> {
  await target.evaluate((el) => {
    const top = el.getBoundingClientRect().top + window.scrollY - 24;
    window.scrollTo({ top, behavior: "instant" });
  });
  await settle(page);
  await page.screenshot({ path: join(OUT, file) });
  console.log(`  ${file}`);
}

/** The job with a fit analysis (jd01 in the seed): the only score link with a score. */
async function analyzedJobUrl(page: Page): Promise<string> {
  await page.goto(`${BASE_URL}/jobs`);
  const scored = page.locator('a[href^="/jobs/"][aria-label^="Fit score"]').first();
  await scored.waitFor({ timeout: SLOW }).catch(() => fail("no analyzed job; run make seed-demo for this account"));
  const href = await scored.getAttribute("href");
  return `${BASE_URL}${href!.replace(/[#?].*$/, "")}`;
}

async function openCoverLetter(page: Page): Promise<void> {
  await page.getByRole("tab", { name: "Cover letter" }).click();
  const panel = page.getByRole("tabpanel").filter({ has: page.getByText(/cover letter/i) }).first();
  const generate = panel.getByRole("button", { name: "Generate cover letter" });
  if (await generate.isVisible().catch(() => false)) {
    console.log("  (no cover letter yet: generating one, about $0.002)");
    await generate.click();
  }
  await page.locator("button[aria-pressed]").first().waitFor({ timeout: SLOW });
}

/** Select the first claim the verifier didn't fully support, else the first claim. */
async function selectFlaggedClaim(page: Page): Promise<void> {
  const flagged = page.locator(
    "button[aria-pressed][aria-label$='(Unsupported)'], button[aria-pressed][aria-label$='(Partly supported)']",
  );
  const target = (await flagged.count()) > 0 ? flagged.first() : page.locator("button[aria-pressed]").first();
  await target.click();
}

async function screenshots(browser: Browser): Promise<void> {
  const context = await browser.newContext({ viewport: VIEWPORT, deviceScaleFactor: 2, colorScheme: "light" });
  const page = await signIn(context);
  console.log("Screenshots:");

  await page.goto(`${BASE_URL}/documents`);
  await page.getByRole("table").first().waitFor({ timeout: SLOW });
  await settle(page);
  await page.screenshot({ path: join(OUT, "documents.png") });
  console.log("  documents.png");

  // The board scrolls sideways inside the page width; crop the empty space below it.
  await page.goto(`${BASE_URL}/jobs?view=board`);
  await page.locator('a[href^="/jobs/"]').first().waitFor({ timeout: SLOW });
  await settle(page);
  await page.screenshot({ path: join(OUT, "tracker-board.png"), clip: { x: 0, y: 0, width: VIEWPORT.width, height: 440 } });
  console.log("  tracker-board.png");

  const jobUrl = await analyzedJobUrl(page);
  await page.goto(jobUrl);
  const overall = card(page, "Overall fit");
  await overall.waitFor({ timeout: SLOW });
  // Expand the first requirement that has cited evidence, to show the excerpts.
  const requirements = card(page, "Requirements");
  const row = requirements.locator("details").filter({ hasText: /strong/i }).first();
  await row.locator("summary").click();
  // The score card, the gaps panel and the expanded requirement fit in one viewport.
  await shotAt(page, overall, "fit-analysis.png");

  await openCoverLetter(page);
  await selectFlaggedClaim(page);
  await shotAt(page, page.getByRole("heading", { name: "Application" }), "cover-letter.png");

  // Interview sessions on the job page link to /interviews/<id>; the oldest (last) is the
  // weak-answers session in the seed, with the most weakness tags.
  const sessions = page.locator('a[href^="/interviews/"]');
  await sessions.first().waitFor({ timeout: SLOW });
  await page.goto(`${BASE_URL}${await sessions.last().getAttribute("href")}`);
  const scored = page.locator('nav[aria-label="Questions"] button[aria-label*="scored"]').first();
  await scored.waitFor({ timeout: SLOW });
  await scored.click();
  await shotAt(page, page.getByRole("heading", { name: "Feedback" }), "interview-feedback.png");

  await page.goto(`${BASE_URL}/weaknesses`);
  await card(page, "Weaknesses").waitFor({ timeout: SLOW });
  await settle(page);
  await page.screenshot({ path: join(OUT, "weaknesses.png") });
  console.log("  weaknesses.png");

  await context.close();
}

/** A ~25 s walk through the main flow, recorded at 1x and converted to a GIF. */
async function demoVideo(browser: Browser): Promise<void> {
  const videoDir = join(OUT, ".video");
  rmSync(videoDir, { recursive: true, force: true });
  const context = await browser.newContext({
    viewport: VIEWPORT,
    colorScheme: "light",
    recordVideo: { dir: videoDir, size: VIEWPORT },
  });
  // Sign in and find the job before recording anything worth keeping; the GIF is trimmed to
  // start at the jobs page (see -ss below).
  const page = await signIn(context);
  const jobUrl = await analyzedJobUrl(page);
  await settle(page);
  const started = Date.now();
  const pause = (ms: number) => page.waitForTimeout(ms);
  console.log("Recording the demo walk…");

  await pause(1500);
  await page.goto(jobUrl);
  const overall = card(page, "Overall fit");
  await overall.waitFor({ timeout: SLOW });
  await settle(page);
  await pause(1500);
  const row = card(page, "Requirements").locator("details").filter({ hasText: /strong/i }).first();
  await row.scrollIntoViewIfNeeded();
  await pause(800);
  await row.locator("summary").click();
  await pause(2500);
  await card(page, /^Gaps$/).scrollIntoViewIfNeeded();
  await pause(2000);
  await page.getByRole("heading", { name: "Application" }).scrollIntoViewIfNeeded();
  await openCoverLetter(page);
  await pause(1000);
  await selectFlaggedClaim(page);
  await pause(3000);
  await page.goto(`${BASE_URL}/weaknesses`);
  await card(page, "Weaknesses").waitFor({ timeout: SLOW });
  await settle(page);
  await pause(3000);

  const lead = (Date.now() - started) / 1000;
  const video = page.video();
  await context.close();
  const webm = join(OUT, "demo.webm");
  renameSync(await video!.path(), webm);
  rmSync(videoDir, { recursive: true, force: true });

  // Two-pass palette GIF, trimmed to the recorded walk (the sign-in comes first).
  const gif = join(OUT, "demo.gif");
  const filters = "fps=8,scale=960:-1:flags=lanczos";
  const args = [
    "-y", "-sseof", `-${Math.ceil(lead)}`, "-i", webm,
    "-vf", `${filters},split[a][b];[a]palettegen=stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle`,
    gif,
  ];
  const ffmpeg = spawnSync("ffmpeg", args, { stdio: "ignore" });
  if (ffmpeg.error || ffmpeg.status !== 0) {
    console.log(`  ffmpeg not available or failed; kept ${webm}. Convert with:\n  ffmpeg ${args.map((a) => (/[\s;\[]/.test(a) ? `'${a}'` : a)).join(" ")}`);
    return;
  }
  rmSync(webm);
  console.log("  demo.gif");
}

async function main(): Promise<void> {
  if (!SUPABASE_URL || !SECRET_KEY || !EMAIL) fail("set SUPABASE_URL, SUPABASE_SECRET_KEY and SHOTS_EMAIL");
  mkdirSync(OUT, { recursive: true });
  await wakeApi();
  const browser = await chromium.launch();
  try {
    await screenshots(browser);
    if (VIDEO) await demoVideo(browser);
  } finally {
    await browser.close();
  }
}

await main();
