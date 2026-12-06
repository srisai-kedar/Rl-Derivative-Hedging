// Render paper.md to paper.pdf: pandoc (HTML + MathML) then headless Chromium.
// Usage: node docs/paper/build_pdf.mjs   (needs pandoc and the playwright package)
import { execFileSync } from "node:child_process";
import { readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { createRequire } from "node:module";

const require = createRequire(import.meta.url);
const { chromium } = require("playwright");
const here = dirname(fileURLToPath(import.meta.url));
const html = join(here, "paper.html");

execFileSync("pandoc", [
  join(here, "paper.md"), "--standalone", "--mathml", "--css", "style.css",
  "--metadata", "lang=en", "-o", html,
], { cwd: here, stdio: "inherit" });

// Chromium stretches MathML fences to the full line height without a math
// font; keep inline brackets at text size.
writeFileSync(html, readFileSync(html, "utf8").replaceAll('stretchy="true"', 'stretchy="false"'));

const browser = await chromium.launch();
const page = await browser.newPage();
await page.goto(pathToFileURL(html).href, { waitUntil: "networkidle" });
await page.pdf({ path: join(here, "paper.pdf"), format: "Letter", preferCSSPageSize: true,
                 printBackground: true });
await browser.close();
console.log("wrote", join(here, "paper.pdf"));
