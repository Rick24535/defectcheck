import csv
import io
import logging
import os
import threading
from urllib.parse import urlparse

from flask import Flask, jsonify, redirect, render_template, request, send_from_directory, url_for

import core
import rust_accel
from dataset_routes import dataset_bp
from inference_routes import inference_bp
from labeling import create_labeling_blueprint
from models_routes import models_bp
from training_routes import training_bp
from upload_routes import upload_bp

logger = logging.getLogger(__name__)

core.prepopulate_initial_model_state()


def _startup_init_worker() -> None:
    """Normalisasi label & hangatkan model YOLO di background agar HTTP server siap instan."""
    try:
        renamed = core.normalize_mentah_labels()
        if renamed:
            core.invalidate_dataset_cache()
    except Exception as exc:
        logger.warning(f"Startup normalize labels error: {core.sanitize_log(exc)}")
    try:
        if not core.TRAINING_STATE.get("running"):
            core.ensure_model_loaded()
    except Exception as exc:
        logger.warning(f"Startup warmup model error: {core.sanitize_log(exc)}")


_STARTUP_THREAD = threading.Thread(
    target=_startup_init_worker, name="startup-init", daemon=True
)
if os.environ.get("DEFECTCHECK_SKIP_STARTUP", "").lower() not in ("1", "true"):
    _STARTUP_THREAD.start()

DEBUG_MODE = os.environ.get("FLASK_DEBUG", "").lower() in ("1", "true")

app = Flask(
    __name__,
    template_folder=str(core.BASE_DIR / "frontend" / "templates"),
    static_folder=str(core.BASE_DIR / "frontend" / "static"),
)
app.config["MAX_CONTENT_LENGTH"] = 500 * 1024 * 1024  # 500 MB
app.config["TEMPLATES_AUTO_RELOAD"] = DEBUG_MODE
app.jinja_env.auto_reload = DEBUG_MODE


@app.before_request
def csrf_origin_validation():
    if request.method in {"POST", "PUT", "DELETE", "PATCH"}:
        origin = request.headers.get("Origin")
        referer = request.headers.get("Referer")
        host = request.host

        if origin:
            origin_host = urlparse(origin).netloc
            if origin_host and origin_host.lower() != host.lower():
                logger.warning(
                    f"Cross-Origin request blocked from {core.sanitize_log(origin)} to {core.sanitize_log(host)}"
                )
                return (
                    jsonify({"success": False, "message": "Permintaan Cross-Origin (CSRF) ditolak."}),
                    403,
                )
        elif referer:
            referer_host = urlparse(referer).netloc
            if referer_host and referer_host.lower() != host.lower():
                logger.warning(
                    f"Cross-Referer request blocked from {core.sanitize_log(referer)} to {core.sanitize_log(host)}"
                )
                return (
                    jsonify({"success": False, "message": "Permintaan Cross-Referer (CSRF) ditolak."}),
                    403,
                )


@app.context_processor
def inject_asset_version():
    """Tambahkan versi berbasis mtime file agar cache immutable otomatis invalidasi saat aset berubah."""
    def asset_v(filename: str) -> str:
        try:
            fpath = os.path.join(app.static_folder, filename)
            return str(int(os.path.getmtime(fpath)))
        except OSError:
            return "1"

    return {"asset_v": asset_v}


@app.after_request
def add_security_headers(response):
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "SAMEORIGIN"
    response.headers["X-Permitted-Cross-Domain-Policies"] = "none"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; "
        "script-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; "
        "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
        "font-src 'self' https://fonts.gstatic.com data:; "
        "img-src 'self' data: blob:; connect-src 'self'; "
        "object-src 'none'; "
        "base-uri 'none'; "
        "form-action 'self'; "
        "frame-ancestors 'self';"
    )
    response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
    response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
    path = request.path
    if not DEBUG_MODE and path.startswith("/static/"):
        response.headers["Cache-Control"] = "public, max-age=31536000, immutable"
    elif path.startswith("/api/labeling/image/") or (
        path.startswith("/models/") and path.endswith((".png", ".jpg", ".jpeg"))
    ):
        response.headers["Cache-Control"] = "private, max-age=3600"
    elif "Cache-Control" not in response.headers:
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    return response


@app.errorhandler(413)
def request_entity_too_large(error):
    return (
        jsonify({"success": False, "message": "Ukuran file terlalu besar (maksimal 500MB)."}),
        413,
    )


@app.route("/favicon.ico")
def favicon():
    return send_from_directory(
        app.static_folder,
        "favicon.svg",
        mimetype="image/svg+xml",
    )


@app.route("/")
def index_redirect():
    return redirect(url_for("dashboard"))


def _get_dataset_stats() -> list[dict]:
    return core.get_cached_dataset_stats()


_DETECTION_STATS_LOCK = threading.Lock()
_DETECTION_STATS = {
    "offset": 0,
    "total": 0,
    "distribution": {},
}


def _read_defect_distribution() -> tuple[int, dict]:
    """Baca log deteksi secara inkremental (hanya baris baru) agar dashboard tidak membaca ulang seluruh file."""
    if not core.DETECTION_LOG_CSV.exists():
        with _DETECTION_STATS_LOCK:
            _DETECTION_STATS.update(offset=0, total=0, distribution={})
        return 0, {}

    try:
        with _DETECTION_STATS_LOCK:
            file_size = core.DETECTION_LOG_CSV.stat().st_size
            if file_size < _DETECTION_STATS["offset"]:
                # Log dipangkas/dirotasi atau diganti: hitung ulang dari awal.
                _DETECTION_STATS.update(offset=0, total=0, distribution={})
            if file_size > _DETECTION_STATS["offset"]:
                with open(core.DETECTION_LOG_CSV, mode="rb") as f:
                    f.seek(_DETECTION_STATS["offset"])
                    chunk = f.read()
                # Baris terakhir bisa belum lengkap; sisakan untuk pembacaan berikutnya.
                complete_length = chunk.rfind(b"\n") + 1
                if complete_length < len(chunk):
                    chunk = chunk[:complete_length]
                _DETECTION_STATS["offset"] += len(chunk)
                reader = csv.reader(
                    io.StringIO(chunk.decode("utf-8", errors="replace"))
                )
                for row in reader:
                    if len(row) < 4 or row[0].strip().lower() == "timestamp":
                        continue
                    cls = row[3]
                    _DETECTION_STATS["total"] += 1
                    _DETECTION_STATS["distribution"][cls] = (
                        _DETECTION_STATS["distribution"].get(cls, 0) + 1
                    )
            return _DETECTION_STATS["total"], dict(_DETECTION_STATS["distribution"])
    except Exception as e:
        logger.error(f"Error reading detections log for dashboard: {core.sanitize_log(e)}")
        with _DETECTION_STATS_LOCK:
            return _DETECTION_STATS["total"], dict(_DETECTION_STATS["distribution"])


@app.route("/dashboard")
def dashboard():
    total_defects, defect_distribution = _read_defect_distribution()
    return render_template(
        "dashboard.html",
        active_page="dashboard",
        current_model=core.CURRENT_MODEL_NAME,
        models=core.get_available_models(),
        dataset_stats=_get_dataset_stats(),
        total_defects=total_defects,
        defect_distribution=defect_distribution,
    )


@app.route("/api/dashboard/stats")
def api_dashboard_stats():
    total_defects, defect_distribution = _read_defect_distribution()
    return jsonify(
        {
            "current_model": core.CURRENT_MODEL_NAME,
            "dataset_stats": _get_dataset_stats(),
            "total_defects": total_defects,
            "defect_distribution": defect_distribution,
        }
    )


@app.route("/health")
def health():
    with core.REALTIME_LOCK:
        running = core.REALTIME_STATE.get("running", False)
        frames = core.REALTIME_STATE.get("frames_processed", 0)
        last_error = core.REALTIME_STATE.get("last_error")
        infer_ms = core.REALTIME_STATE.get("inference_ms", 0.0)
    return jsonify(
        {
            "status": "ok",
            "model": core.CURRENT_MODEL_NAME,
            "realtime_running": running,
            "frames_processed": frames,
            "last_error": last_error,
            "inference_ms": infer_ms,
            "rust_accel": rust_accel.RUST_AVAILABLE,
            **core.get_device_info(),
        }
    )


# Register Blueprints
app.register_blueprint(create_labeling_blueprint(core.DATASETS_DIR, core.get_loaded_model_tuple))
app.register_blueprint(inference_bp)
app.register_blueprint(models_bp)
app.register_blueprint(upload_bp)
app.register_blueprint(dataset_bp)
app.register_blueprint(training_bp)


if __name__ == "__main__":
    host = os.environ.get("FLASK_HOST", "127.0.0.1")
    port = int(os.environ.get("FLASK_PORT", 5000))
    if not DEBUG_MODE:
        try:
            from waitress import serve
            print(f" * Serving with Waitress WSGI on http://{host}:{port} (threads=8)")
            serve(app, host=host, port=port, threads=8)
        except ImportError:
            app.run(host=host, port=port, debug=False, threaded=True)
    else:
        app.run(host=host, port=port, debug=True, threaded=True)
