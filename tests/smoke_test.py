"""Smoke test DefectCheck: menyalakan app di port sementara lalu memeriksa halaman dan API.

Hanya memakai request baca (GET) plus beberapa POST yang memang harus ditolak, jadi tidak
menulis/mengubah data di datasets/, storage/, atau models/. Thread startup (warmup YOLO +
normalisasi label Mentah) dimatikan secara default supaya smoke test ringan dan tidak memakai
semua core; set SMOKE_WARMUP=1 untuk ikut menjalankan warmup seperti app sungguhan. Jalankan:

    ./env/Scripts/python.exe tests/smoke_test.py

Exit code 0 kalau semua lulus, 1 kalau ada yang gagal. Port bisa diubah lewat SMOKE_PORT.
"""

import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PORT = int(os.environ.get("SMOKE_PORT", "5056"))
BASE = f"http://127.0.0.1:{PORT}"
STARTUP_LIMIT = 120.0
REQUEST_TIMEOUT = 30.0

results: list[tuple[bool, str, str]] = []


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def call(path: str, method: str = "GET", payload: dict | None = None, follow: bool = True):
    """Kirim satu request; kembalikan (status, header content-type, body bytes, durasi ms)."""
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(BASE + path, data=data, headers=headers, method=method)
    opener = urllib.request.build_opener()
    if not follow:
        opener = urllib.request.build_opener(_NoRedirect)
    started = time.perf_counter()
    try:
        with opener.open(req, timeout=REQUEST_TIMEOUT) as resp:
            body = resp.read()
            status = resp.status
            ctype = resp.headers.get("Content-Type", "")
    except urllib.error.HTTPError as exc:
        body = exc.read()
        status = exc.code
        ctype = exc.headers.get("Content-Type", "") if exc.headers else ""
    return status, ctype, body, (time.perf_counter() - started) * 1000


def record(ok: bool, name: str, detail: str) -> None:
    results.append((ok, name, detail))
    print(f"{'PASS' if ok else 'FAIL'}  {name:<48} {detail}")


def check_page(path: str, marker: str) -> None:
    status, _, body, ms = call(path)
    text = body.decode("utf-8", errors="ignore")
    ok = status == 200 and marker in text
    record(ok, f"halaman {path}", f"HTTP {status}, {len(body)} byte, {ms:.0f} ms")


def check_json(path: str, want_key: str, method: str = "GET", payload: dict | None = None,
               require_success: bool = True):
    status, _, body, ms = call(path, method=method, payload=payload)
    try:
        data = json.loads(body)
    except json.JSONDecodeError:
        record(False, f"api {method} {path}", f"HTTP {status}, respons bukan JSON")
        return None
    ok = status == 200 and isinstance(data, dict) and want_key in data
    if require_success:
        ok = ok and data.get("success") is True
    record(ok, f"api {method} {path}", f"HTTP {status}, {len(body)} byte, {ms:.0f} ms")
    return data if ok else None


def check_rejected(name: str, path: str, method: str = "GET", payload: dict | None = None) -> None:
    """Request tidak valid harus ditolak 4xx, bukan 200 dan bukan 5xx."""
    status, _, body, ms = call(path, method=method, payload=payload)
    ok = 400 <= status < 500
    record(ok, name, f"HTTP {status}, {ms:.0f} ms")


def wait_ready(proc: subprocess.Popen) -> bool:
    deadline = time.time() + STARTUP_LIMIT
    while time.time() < deadline:
        if proc.poll() is not None:
            return False
        try:
            status, _, body, _ = call("/health")
            if status == 200 and b'"status"' in body:
                return True
        except (urllib.error.URLError, OSError):
            pass
        time.sleep(0.5)
    return False


def main() -> int:
    env = dict(os.environ)
    # Warmup YOLO memuat bobot model di background thread (semua core) dan startup juga
    # menormalisasi label di datasets/Mentah; smoke test cukup memeriksa HTTP tanpa keduanya.
    warmup = os.environ.get("SMOKE_WARMUP", "").lower() in ("1", "true")
    env.update(
        {
            "FLASK_PORT": str(PORT),
            "FLASK_HOST": "127.0.0.1",
            "FLASK_DEBUG": "0",
            "DEFECTCHECK_SKIP_STARTUP": "0" if warmup else "1",
        }
    )
    log_path = Path(os.environ.get("TEMP", ".")) / "defectcheck_smoke_app.log"
    with open(log_path, "wb") as log_file:
        proc = subprocess.Popen(
            [sys.executable, str(ROOT / "src" / "app.py")],
            cwd=str(ROOT),
            env=env,
            stdout=log_file,
            stderr=subprocess.STDOUT,
        )
        try:
            if not wait_ready(proc):
                print(f"GAGAL: server tidak siap di {BASE} (log: {log_path})")
                return 1

            health = check_json("/health", "status", require_success=False)
            if health:
                detail = f"model={health.get('model')} device={health.get('device')} rust={health.get('rust_accel')}"
                record(health.get("status") == "ok", "isi /health", detail)

            check_page("/dashboard", "api/dashboard/stats")
            check_page("/labeling", "labeling.js")
            check_page("/inference", "inference.js")
            check_page("/training", "training-runner.js")
            status, _, _, ms = call("/", follow=False)
            record(status == 302, "redirect halaman /", f"HTTP {status}, {ms:.0f} ms")

            datasets = check_json("/api/labeling/datasets", "datasets")
            check_json("/api/categories", "categories", require_success=False)
            check_json("/api/dashboard/stats", "dataset_stats", require_success=False)
            check_json("/training/datasets", "datasets", require_success=False)

            target = None
            if datasets:
                for ds in datasets.get("datasets", []):
                    subs = [s["name"] for s in ds.get("subfolders", []) if s.get("name")]
                    if subs:
                        target = (ds["name"], subs[0], ds)
                        break
                record(bool(datasets.get("datasets")), "ada dataset untuk diuji", str(len(datasets["datasets"])))

            if target:
                ds_name, sub, ds = target
                images = check_json(
                    f"/api/labeling/images?dataset={ds_name}&subfolder={sub}", "images"
                )
                record(
                    bool(ds.get("classes")),
                    "urutan kelas dataset",
                    ", ".join(ds.get("classes", [])[:6]) or "(kosong)",
                )
                first = (images or {}).get("images") or []
                if first:
                    filename = first[0].get("filename") or first[0].get("name") or first[0]
                    anno = check_json(
                        f"/api/labeling/annotations?dataset={ds_name}&subfolder={sub}&filename={filename}",
                        "boxes",
                    )
                    if anno:
                        record(
                            isinstance(anno.get("classes"), list),
                            "annotations mengirim daftar kelas",
                            f"{len(anno['boxes'])} box, kelas: {', '.join(anno['classes'][:4]) or '(kosong)'}",
                        )
                    status, ctype, body, ms = call(
                        f"/api/labeling/image/{ds_name}/{sub}/{urllib.parse.quote(str(filename))}"
                    )
                    record(
                        status == 200 and ctype.startswith("image/"),
                        "bytes gambar anotasi",
                        f"HTTP {status}, {ctype.split(';')[0]}, {len(body)} byte, {ms:.0f} ms",
                    )

                check_rejected(
                    "tolak annotations tanpa parameter",
                    "/api/labeling/annotations",
                )
                check_rejected(
                    "tolak annotations filename tidak aman",
                    "/api/labeling/annotations?dataset=..&filename=../app.py",
                )
                check_rejected(
                    "tolak images dataset traversal",
                    "/api/labeling/images?dataset=..",
                )
                check_rejected(
                    "tolak auto-predict tanpa data",
                    "/api/labeling/auto-predict",
                    method="POST",
                    payload={},
                )
                check_rejected(
                    "tolak auto-predict-batch tanpa data",
                    "/api/labeling/auto-predict-batch",
                    method="POST",
                    payload={},
                )
                check_rejected(
                    "tolak simpan kelas tanpa dataset",
                    "/api/labeling/classes",
                    method="POST",
                    payload={},
                )

                call("/api/labeling/datasets")
                status, _, _, ms = call("/api/labeling/datasets")
                record(
                    status == 200 and ms < 100,
                    "cache daftar dataset (warm)",
                    f"{ms:.0f} ms",
                )
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()

    failed = [r for r in results if not r[0]]
    print(f"\n{len(results) - len(failed)}/{len(results)} lulus")
    if failed:
        print("Gagal:")
        for _, name, detail in failed:
            print(f" - {name} ({detail})")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
