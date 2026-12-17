// Penghitung cakupan baris JS dari berkas NODE_V8_COVERAGE.
// Menggabungkan beberapa eksekusi skrip yang sama (satu per halaman jsdom)
// lalu menghitung baris non-komentar yang tereksekusi per berkas di frontend/static/js.

import fs from "node:fs";
import path from "node:path";
import { REPO_ROOT, JS_DIR } from "./harness.mjs";

const JS_FILES = [
  "main.js",
  "inference.js",
  "labeling.js",
  "training-upload.js",
  "training-datasets.js",
  "training-runner.js",
  "training-models.js",
];

function normalizeUrl(url) {
  return String(url).replaceAll("\\", "/");
}

function isCommentLine(line) {
  const t = line.trim();
  if (!t) return true;
  if (t.startsWith("//")) return true;
  if (t.startsWith("/*") || t.startsWith("*/")) return true;
  if (t.startsWith("*") && !t.startsWith("*=") && !t.startsWith("**")) return true;
  return false;
}

function lineOffsets(source) {
  const offsets = [];
  let line = 1;
  let start = 0;
  const lineStarts = [0];
  const lineNumbers = [1];
  for (let i = 0; i < source.length; i++) {
    if (source[i] === "\n") {
      line += 1;
      start = i + 1;
      lineStarts.push(start);
      lineNumbers.push(line);
    }
  }
  for (let idx = 0; idx < lineStarts.length; idx++) {
    const s = lineStarts[idx];
    const e = idx + 1 < lineStarts.length ? lineStarts[idx + 1] - 1 : source.length;
    const text = source.slice(s, e).replace(/\r$/, "");
    if (isCommentLine(text)) continue;
    // offset karakter non-spasi pertama di baris
    let off = 0;
    while (off < text.length && /\s/.test(text[off])) off += 1;
    if (off >= text.length) continue;
    offsets.push({ line: lineNumbers[idx], offset: s + off });
  }
  return offsets;
}

export function buildLineMap(file) {
  const source = fs.readFileSync(file, "utf8");
  return { source, lines: lineOffsets(source) };
}

export function collectCoverage(coverageDir) {
  const perUrl = new Map();
  const files = fs.readdirSync(coverageDir).filter((f) => f.endsWith(".json"));
  for (const file of files) {
    let data;
    try {
      data = JSON.parse(fs.readFileSync(path.join(coverageDir, file), "utf8"));
    } catch {
      continue;
    }
    for (const script of data.result || []) {
      const url = normalizeUrl(script.url || "");
      if (!url.includes("/frontend/static/js/")) continue;
      const base = path.basename(url);
      if (!JS_FILES.includes(base)) continue;
      if (!perUrl.has(url)) perUrl.set(url, []);
      for (const fn of script.functions || []) {
        for (const r of fn.ranges || []) {
          perUrl.get(url).push({ start: r.startOffset, end: r.endOffset, count: r.count });
        }
      }
    }
  }

  const results = {};
  for (const name of JS_FILES) {
    const abs = path.join(JS_DIR, name);
    const { lines } = buildLineMap(abs);
    const urlEntry = [...perUrl.keys()].find((u) => u.endsWith(`/frontend/static/js/${name}`));
    const ranges = urlEntry ? perUrl.get(urlEntry) : [];
    // urutkan range dari yang terlebar ke tersempit
    ranges.sort((a, b) => b.end - b.start - (a.end - a.start));
    let covered = 0;
    const uncovered = [];
    for (const { line, offset } of lines) {
      let count = 0;
      let width = Infinity;
      for (const r of ranges) {
        if (r.start <= offset && offset < r.end) {
          const w = r.end - r.start;
          if (w < width || (w === width && r.count > count)) {
            width = w;
            count = r.count;
          }
        }
      }
      if (count > 0) covered += 1;
      else uncovered.push(line);
    }
    results[name] = {
      total: lines.length,
      covered,
      percent: lines.length ? (covered / lines.length) * 100 : 100,
      uncovered,
    };
  }
  return results;
}

function compressLines(nums) {
  const out = [];
  let start = null;
  let prev = null;
  for (const n of nums) {
    if (start === null) {
      start = prev = n;
    } else if (n === prev + 1) {
      prev = n;
    } else {
      out.push(start === prev ? `${start}` : `${start}-${prev}`);
      start = prev = n;
    }
  }
  if (start !== null) out.push(start === prev ? `${start}` : `${start}-${prev}`);
  return out.join(",");
}

export function reportCoverage(results, minPercent) {
  let totalLines = 0;
  let totalCovered = 0;
  const failing = [];
  console.log("\nCoverage frontend JS (baris non-komentar):");
  for (const [name, r] of Object.entries(results)) {
    totalLines += r.total;
    totalCovered += r.covered;
    const flag = r.percent + 1e-9 < minPercent ? "FAIL" : "OK";
    console.log(
      `  ${flag.padEnd(4)} ${name.padEnd(22)} ${r.covered.toString().padStart(4)}/${r.total
        .toString()
        .padEnd(4)} ${r.percent.toFixed(1).padStart(5)}%`,
    );
    if (flag === "FAIL") {
      failing.push(name);
      const uncov = r.uncovered;
      console.log(`       belum tercakup (${uncov.length} baris): ${compressLines(uncov).slice(0, 1200)}`);
    }
  }
  const totalPct = totalLines ? (totalCovered / totalLines) * 100 : 100;
  const totalFlag = totalPct + 1e-9 < minPercent ? "FAIL" : "OK";
  console.log(
    `  ${totalFlag.padEnd(4)} ${"TOTAL".padEnd(22)} ${totalCovered.toString().padStart(4)}/${totalLines
      .toString()
      .padEnd(4)} ${totalPct.toFixed(1).padStart(5)}%  (ambang ${minPercent}%)`,
  );
  return { totalPct, failing, totalLines, totalCovered };
}

if (process.argv[1] && normalizeUrl(process.argv[1]).endsWith("/coverage.mjs")) {
  const dir = process.argv[2];
  const min = Number(process.argv[3] || 90);
  if (!dir) {
    console.error("Pakai: node tests/frontend/coverage.mjs <dir-coverage> [min%]");
    process.exit(2);
  }
  const results = collectCoverage(dir);
  const { failing, totalPct } = reportCoverage(results, min);
  process.exit(failing.length || totalPct + 1e-9 < min ? 1 : 0);
}
