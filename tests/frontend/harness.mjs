// Harness DOM tiruan untuk test frontend DefectCheck.
// Memuat halaman HTML hasil render Flask ke jsdom, memasang stub API browser
// (fetch, EventSource, XHR, Image, timer) lalu menjalankan skrip halaman asli
// lewat vm dengan nama berkas asli supaya coverage V8 bisa diukur.

import { JSDOM, VirtualConsole } from "jsdom";
import vm from "node:vm";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

export const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..", "..");
export const JS_DIR = path.join(REPO_ROOT, "frontend", "static", "js");

export const PAGES = {
  dashboard: { file: "dashboard.html", url: "/dashboard", scripts: ["main.js"] },
  inference: { file: "inference.html", url: "/inference", scripts: ["main.js", "inference.js"] },
  labeling: { file: "labeling.html", url: "/labeling", scripts: ["main.js", "labeling.js"] },
  training: {
    file: "training.html",
    url: "/training",
    scripts: [
      "main.js",
      "training-upload.js",
      "training-datasets.js",
      "training-runner.js",
      "training-models.js",
    ],
  },
};

const DEFAULT_RECT = () => ({
  x: 0,
  y: 0,
  left: 0,
  top: 0,
  width: 800,
  height: 600,
  right: 800,
  bottom: 600,
  toJSON() {
    return this;
  },
});

function makeCanvasContext() {
  const target = {
    canvas: null,
    fillStyle: "#000",
    strokeStyle: "#000",
    lineWidth: 1,
    font: "10px sans-serif",
    textAlign: "left",
    textBaseline: "alphabetic",
    globalAlpha: 1,
    measureText(text) {
      return { width: String(text ?? "").length * 6 };
    },
    createLinearGradient() {
      return { addColorStop() {} };
    },
    createRadialGradient() {
      return { addColorStop() {} };
    },
    getImageData() {
      return { data: new Uint8ClampedArray(4) };
    },
  };
  return new Proxy(target, {
    get(t, prop) {
      if (prop in t) return t[prop];
      return () => {};
    },
    set(t, prop, value) {
      t[prop] = value;
      return true;
    },
  });
}

export function makeResponse(payload, opts = {}) {
  if (payload && typeof payload === "object" && typeof payload.json === "function" && "ok" in payload) {
    return payload;
  }
  const ok = opts.ok !== undefined ? opts.ok : !(payload && payload.__ok === false);
  const status =
    opts.status !== undefined ? opts.status : payload && payload.__status ? payload.__status : ok ? 200 : 500;
  const data = payload && payload.__body !== undefined ? payload.__body : payload;
  return {
    ok,
    status,
    statusText: ok ? "OK" : "ERROR",
    headers: { get() { return null; } },
    async json() {
      if (data instanceof Error) throw data;
      if (typeof data === "string") return JSON.parse(data);
      return data === undefined ? {} : data;
    },
    async text() {
      return typeof data === "string" ? data : JSON.stringify(data);
    },
    async blob() {
      return new Blob([typeof data === "string" ? data : JSON.stringify(data)]);
    },
  };
}

export async function createEnv(pageName, options = {}) {
  const page = PAGES[pageName];
  if (!page) throw new Error(`Halaman tidak dikenal: ${pageName}`);
  if (!options.htmlDir) throw new Error("htmlDir wajib diisi");
  const htmlPath = path.join(options.htmlDir, page.file);
  const html = fs.readFileSync(htmlPath, "utf8");

  const jsdomErrors = [];
  const vc = new VirtualConsole();
  vc.on("jsdomError", (e) => jsdomErrors.push(e));
  vc.on("error", () => {});
  vc.on("warn", () => {});
  vc.on("log", () => {});

  const dom = new JSDOM(html, {
    url: `http://127.0.0.1:5055${page.url}`,
    runScripts: "outside-only",
    pretendToBeVisual: false,
    virtualConsole: vc,
  });
  const win = dom.window;
  const doc = win.document;
  // jsdom memicu DOMContentLoaded asli secara asinkron setelah konstruksi; pasang
  // penangkapnya sebelum skrip dimuat supaya event tidak dobel dengan dispatch manual.
  const domReadyPromise = new Promise((resolve) => {
    if (doc.readyState === "complete") resolve();
    else doc.addEventListener("DOMContentLoaded", () => resolve(), { once: true });
  });

  const env = {
    page: pageName,
    dom,
    win,
    doc,
    ctx: null,
    logs: { log: [], warn: [], error: [] },
    fetchCalls: [],
    eventSources: [],
    xhrs: [],
    images: [],
    timers: new Map(),
    timerSeq: 1,
    now: 0,
    hidden: false,
    confirmResult: true,
    promptResult: "ModelUji",
  };

  // console capture supaya output test bersih dan bisa diperiksa
  for (const level of ["log", "warn", "error"]) {
    win.console[level] = (...args) => {
      env.logs[level].push(args.map(String).join(" "));
    };
  }

  // ---- Timer tiruan (deterministik, tanpa menunggu waktu nyata) ----
  const schedule = (kind, fn, delay, args) => {
    const id = env.timerSeq++;
    const ms = Math.max(0, Number(delay) || 0);
    env.timers.set(id, {
      id,
      kind,
      fn,
      args,
      at: env.now + ms,
      interval: kind === "interval" ? Math.max(1, ms) : 0,
    });
    return id;
  };
  win.setTimeout = (fn, ms, ...args) => schedule("timeout", fn, ms, args);
  win.setInterval = (fn, ms, ...args) => schedule("interval", fn, ms, args);
  win.clearTimeout = (id) => env.timers.delete(id);
  win.clearInterval = (id) => env.timers.delete(id);
  win.requestAnimationFrame = (fn) => schedule("raf", fn, 0, [env.now]);
  win.cancelAnimationFrame = (id) => env.timers.delete(id);

  env.advance = (ms = 0) => {
    const target = env.now + Math.max(0, Number(ms) || 0);
    let guard = 0;
    while (guard++ < 2000) {
      let next = null;
      for (const t of env.timers.values()) {
        if (t.at <= target && (!next || t.at < next.at || (t.at === next.at && t.id < next.id))) {
          next = t;
        }
      }
      if (!next) break;
      env.now = Math.max(env.now, next.at);
      if (next.kind === "interval") {
        next.at = env.now + next.interval;
      } else {
        env.timers.delete(next.id);
      }
      try {
        next.fn(...next.args);
      } catch (e) {
        env.logs.error.push("TIMER ERROR: " + (e && e.stack ? e.stack : e));
      }
    }
    env.now = Math.max(env.now, target);
  };
  env.settle = async (rounds = 8) => {
    for (let i = 0; i < rounds; i++) {
      await Promise.resolve();
      await new Promise((r) => setImmediate(r));
    }
  };
  env.tick = async (ms = 0, rounds = 6) => {
    env.advance(ms);
    await env.settle(rounds);
  };

  // ---- Stub API browser ----
  win.HTMLDialogElement.prototype.showModal = function showModal() {
    this.setAttribute("open", "");
  };
  win.HTMLDialogElement.prototype.close = function close() {
    this.removeAttribute("open");
    this.dispatchEvent(new win.Event("close"));
  };
  win.HTMLDialogElement.prototype.show = function show() {
    this.setAttribute("open", "");
  };
  win.Element.prototype.scrollIntoView = function scrollIntoView() {};
  win.Element.prototype.scrollTo = function scrollTo() {};
  if (!win.HTMLElement.prototype.focus) {
    win.HTMLElement.prototype.focus = function focus() {};
  }
  win.Element.prototype.getBoundingClientRect = function getBoundingClientRect() {
    if (this.__rect) return this.__rect;
    return DEFAULT_RECT();
  };
  if (!win.matchMedia) {
    win.matchMedia = () => ({
      matches: false,
      media: "",
      addEventListener() {},
      removeEventListener() {},
      addListener() {},
      removeListener() {},
    });
  }
  if (!win.CSS) win.CSS = {};
  if (!win.CSS.escape) {
    win.CSS.escape = (value) => String(value).replace(/[^a-zA-Z0-9_-]/g, (c) => `\\${c}`);
  }
  if (!win.URL.createObjectURL) {
    win.URL.createObjectURL = () => "blob:mock-url";
    win.URL.revokeObjectURL = () => {};
  }
  if (win.AbortSignal && !win.AbortSignal.timeout) {
    win.AbortSignal.timeout = () => new win.AbortController().signal;
  }
  win.confirm = () => env.confirmResult;
  win.prompt = (_msg, def) => env.promptResult ?? def;
  win.alert = () => {};

  Object.defineProperty(doc, "hidden", {
    configurable: true,
    get: () => env.hidden,
  });
  Object.defineProperty(doc, "visibilityState", {
    configurable: true,
    get: () => (env.hidden ? "hidden" : "visible"),
  });

  win.HTMLCanvasElement.prototype.getContext = function getContext() {
    if (!this.__ctx) {
      this.__ctx = makeCanvasContext();
      this.__ctx.canvas = this;
    }
    return this.__ctx;
  };

  class FakeEventSource {
    constructor(url) {
      this.url = String(url);
      this.onmessage = null;
      this.onerror = null;
      this.closed = false;
      this.readyState = 0;
      env.eventSources.push(this);
    }
    close() {
      this.closed = true;
      this.readyState = 2;
    }
    emitMessage(data) {
      if (this.onmessage) this.onmessage({ data: typeof data === "string" ? data : JSON.stringify(data) });
    }
    emitError(err) {
      if (this.onerror) this.onerror(err || new Error("SSE error"));
    }
  }
  win.EventSource = FakeEventSource;

  class FakeXHR {
    constructor() {
      this.upload = {};
      this.status = 0;
      this.statusText = "";
      this.responseText = "";
      this.response = "";
      this.readyState = 0;
      this.method = "";
      this.url = "";
      this.headers = {};
      this.sent = false;
      this.aborted = false;
      env.xhrs.push(this);
    }
    open(method, url) {
      this.method = method;
      this.url = String(url);
      this.readyState = 1;
    }
    setRequestHeader(k, v) {
      this.headers[k] = v;
    }
    getResponseHeader() {
      return null;
    }
    send(body) {
      this.body = body;
      this.sent = true;
      this.readyState = 1;
    }
    abort() {
      if (this.aborted) return;
      this.aborted = true;
      if (typeof this.onabort === "function") this.onabort();
    }
    progress(loaded, total, lengthComputable = true) {
      if (this.upload && typeof this.upload.onprogress === "function") {
        this.upload.onprogress({ loaded, total, lengthComputable });
      }
    }
    respond(status, body) {
      this.status = status;
      this.responseText = typeof body === "string" ? body : JSON.stringify(body);
      this.response = this.responseText;
      this.readyState = 4;
      if (typeof this.onload === "function") this.onload();
    }
    fail() {
      this.readyState = 4;
      if (typeof this.onerror === "function") this.onerror();
    }
  }
  win.XMLHttpRequest = FakeXHR;

  class FakeImage {
    constructor() {
      this.naturalWidth = 800;
      this.naturalHeight = 600;
      this.width = 800;
      this.height = 600;
      this.style = {};
      this.onload = null;
      this.onerror = null;
      this._src = "";
      env.images.push(this);
    }
    set src(value) {
      this._src = String(value);
    }
    get src() {
      return this._src;
    }
    triggerLoad(width, height) {
      if (width) this.naturalWidth = this.width = width;
      if (height) this.naturalHeight = this.height = height;
      if (typeof this.onload === "function") return this.onload();
    }
    triggerError() {
      if (typeof this.onerror === "function") return this.onerror();
    }
  }
  win.Image = FakeImage;

  // fetch tiruan; rute dapat diganti per test lewat env.onFetch / env.routes
  env.routes = new Map();
  env.onFetch = null;
  if (options.routes) {
    const entries = options.routes instanceof Map ? options.routes.entries() : Object.entries(options.routes);
    for (const [k, v] of entries) env.routes.set(k, v);
  }
  if (options.onFetch) env.onFetch = options.onFetch;
  env.resolveUrl = (url) => {
    const pathName = String(url);
    if (env.routes.has(pathName)) {
      const v = env.routes.get(pathName);
      return typeof v === "function" ? v() : v;
    }
    for (const [pattern, value] of env.routes.entries()) {
      if (pattern instanceof RegExp && pattern.test(pathName)) {
        return typeof value === "function" ? value(pathName) : value;
      }
    }
    return undefined;
  };
  env.defaultFetch = async (url) => {
    const hit = env.resolveUrl(url);
    if (hit !== undefined) return hit;
    return { success: true, message: "OK" };
  };
  win.fetch = async (url, opts = {}) => {
    const rawUrl = typeof url === "string" ? url : url && url.url ? url.url : String(url);
    env.fetchCalls.push({ url: rawUrl, options: opts });
    const handler = env.onFetch || env.defaultFetch;
    const res = await handler(rawUrl, opts);
    if (res instanceof Error) throw res;
    return makeResponse(res);
  };

  // helper event
  env.fire = (el, type, props = {}, opts = {}) => {
    if (!el) throw new Error(`Elemen null untuk event ${type}`);
    let ev;
    const keyName = props["key"];
    if (type.startsWith("key")) {
      ev = new win.KeyboardEvent(type, {
        bubbles: true,
        cancelable: true,
        key: keyName,
        ctrlKey: props.ctrlKey,
        metaKey: props.metaKey,
      });
    } else if (type.startsWith("mouse") || type === "click" || type === "dblclick" || type === "contextmenu") {
      ev = new win.MouseEvent(type, {
        bubbles: true,
        cancelable: true,
        button: props.button || 0,
        clientX: props.clientX || 0,
        clientY: props.clientY || 0,
        ctrlKey: props.ctrlKey,
        metaKey: props.metaKey,
      });
    } else if (type === "wheel") {
      ev = new win.WheelEvent(type, {
        bubbles: true,
        cancelable: true,
        deltaY: props.deltaY || 0,
        clientX: props.clientX || 0,
        clientY: props.clientY || 0,
      });
    } else {
      ev = new win.Event(type, { bubbles: props.bubbles !== false, cancelable: true });
    }
    for (const [k, v] of Object.entries(props)) {
      if (["key", "ctrlKey", "metaKey", "button", "clientX", "clientY", "deltaY", "target"].includes(k)) continue;
      try {
        Object.defineProperty(ev, k, { configurable: true, writable: true, value: v });
      } catch {}
    }
    if (props.target) {
      try {
        Object.defineProperty(ev, "target", { configurable: true, value: props.target });
      } catch {}
    }
    if (opts.trusted) {
      try {
        Object.defineProperty(ev, "isTrusted", { configurable: true, value: true });
      } catch {}
    }
    el.dispatchEvent(ev);
    return ev;
  };
  env.click = (el, props = {}) => env.fire(el, "click", props);
  env.change = (el, value) => {
    if (value !== undefined) el.value = value;
    return env.fire(el, "change");
  };
  env.input = (el, value, opts = {}) => {
    if (value !== undefined) el.value = value;
    return env.fire(el, "input", {}, opts);
  };
  env.key = (target, keyName, props = {}) => env.fire(target || doc, "keydown", { key: keyName, ...props });
  env.eval = (code) => vm.runInContext(code, env.ctx);
  env.$$ = (sel) => Array.from(doc.querySelectorAll(sel));
  env.$ = (id) => doc.getElementById(id);
  env.call = (name, ...args) => {
    const fn = win[name];
    if (typeof fn !== "function") throw new Error(`Fungsi global tidak ada: ${name}`);
    return fn.apply(win, args);
  };
  env.makeFile = (name = "gambar.jpg", type = "image/jpeg", content = "data") =>
    new win.File([content], name, { type });
  env.makeFormData = (entries = {}) => {
    const fd = new win.FormData();
    for (const [k, v] of Object.entries(entries)) {
      if (Array.isArray(v)) v.forEach((x) => fd.append(k, x));
      else fd.append(k, v);
    }
    return fd;
  };
  env.dialogOpen = (id) => {
    const d = doc.getElementById(id);
    return !!(d && d.hasAttribute("open"));
  };

  env.close = () => {
    try {
      dom.window.close();
    } catch {}
  };

  // ---- Muat skrip halaman ----
  const ctx = dom.getInternalVMContext();
  env.ctx = ctx;
  const loaded = [];
  for (const name of options.scripts || page.scripts) {
    const file = path.join(JS_DIR, name);
    const code = fs.readFileSync(file, "utf8");
    vm.runInContext(code, ctx, { filename: file.replaceAll("\\", "/") });
    loaded.push(name);
  }
  env.loadedScripts = loaded;

  // inline bootstrap tema/global di base.html tidak dieksekusi (bukan target coverage JS);
  // event DOMContentLoaded dimicu manual setelah semua skrip terpasang.
  if (options.domReady !== false) {
    await domReadyPromise;
    if (options.settle !== false) await env.settle();
  }

  if (jsdomErrors.length) env.jsdomErrors = jsdomErrors;
  return env;
}
