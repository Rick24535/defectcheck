// Orkestrator test frontend: menjalankan node --test dengan NODE_V8_COVERAGE
// lalu mencetak cakupan baris 7 berkas JS halaman. Dipanggil dari tests/test_frontend.py
// (yang menyiapkan HTML hasil render Flask) atau langsung:
//   node tests/frontend/run.mjs --html-dir <dir-html> [--min 90]

import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import { REPO_ROOT } from "./harness.mjs";
import { collectCoverage, reportCoverage } from "./coverage.mjs";

const HERE = path.dirname(fileURLToPath(import.meta.url));

function parseArgs(argv) {
  const out = { htmlDir: process.env.DC_HTML_DIR || "", min: 90 };
  for (let i = 0; i < argv.length; i++) {
    if (argv[i] === "--html-dir") out.htmlDir = argv[++i];
    else if (argv[i] === "--min") out.min = Number(argv[++i]);
    else if (argv[i].startsWith("--html-dir=")) out.htmlDir = argv[i].split("=")[1];
    else if (argv[i].startsWith("--min=")) out.min = Number(argv[i].split("=")[1]);
  }
  return out;
}

const args = parseArgs(process.argv.slice(2));
if (!args.htmlDir) {
  console.error("Pakai: node tests/frontend/run.mjs --html-dir <dir-html> [--min 90]");
  process.exit(2);
}
const htmlDir = path.resolve(args.htmlDir);
if (!fs.existsSync(path.join(htmlDir, "training.html"))) {
  console.error(`HTML halaman tidak ditemukan di ${htmlDir}`);
  process.exit(2);
}

const covDir = fs.mkdtempSync(path.join(os.tmpdir(), "dc_fe_cov_"));
const testFiles = fs
  .readdirSync(HERE)
  .filter((f) => f.endsWith(".test.mjs"))
  .sort()
  .map((f) => path.join(HERE, f));

const started = Date.now();
const res = spawnSync(process.execPath, ["--test", "--test-concurrency=1", ...testFiles], {
  cwd: REPO_ROOT,
  env: {
    ...process.env,
    NODE_V8_COVERAGE: covDir,
    DC_HTML_DIR: htmlDir,
  },
  stdio: "inherit",
});
const testsOk = res.status === 0;

let cov;
try {
  cov = collectCoverage(covDir);
} finally {
  try {
    fs.rmSync(covDir, { recursive: true, force: true });
  } catch {}
}
const summary = reportCoverage(cov, args.min);
console.log(`Selesai dalam ${Date.now() - started} ms.`);
const coverageOk = summary.failing.length === 0 && summary.totalPct + 1e-9 >= args.min;
process.exit(testsOk && coverageOk ? 0 : 1);
