import os
import io
import mimetypes
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from flask import (
    Flask,
    abort,
    render_template,
    request,
    send_file,
)
from PIL import Image

APP_ROOT = os.path.dirname(os.path.abspath(__file__))

# Sesuaikan ini dengan lokasi folder hasil unzip dataset Kaggle kamu
DATASET_DIR = os.path.join(APP_ROOT, "data", "ai-art-vs-human-art")

# Folder cache thumbnail biar tidak resize berulang-ulang
THUMB_CACHE_DIR = os.path.join(APP_ROOT, "data", "_thumb_cache")

ALLOWED_IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
DEFAULT_PAGE_SIZE = 24
MAX_PAGE_SIZE = 60
THUMB_SIZE = (320, 320)  # kotak thumbnail


@dataclass
class DatasetIndex:
    label_dirs: Dict[str, str]          # label -> abs path
    items: List[Tuple[str, str, str]]   # (label, relpath_from_dataset, filename)


def create_app() -> Flask:
    app = Flask(__name__)
    os.makedirs(THUMB_CACHE_DIR, exist_ok=True)

    # Build index once at startup (cukup cepat untuk dataset ukuran sedang).
    # Kalau dataset besar sekali, bisa dibuat lazy + cache.
    ds_index = build_dataset_index(DATASET_DIR)

    @app.get("/")
    def home():
        return (
            '<div style="font-family:system-ui;padding:24px">'
            "<h2>Flask App</h2>"
            '<p>Buka: <a href="/pbl0203">/pbl0203</a></p>'
            "</div>"
        )

    @app.get("/pbl0203")
    def pbl0203():
        label = (request.args.get("label") or "all").strip().lower()
        page = int(request.args.get("page") or "1")
        page_size = int(request.args.get("page_size") or str(DEFAULT_PAGE_SIZE))

        page = max(page, 1)
        page_size = max(1, min(page_size, MAX_PAGE_SIZE))

        filtered = ds_index.items
        if label != "all":
            filtered = [x for x in filtered if x[0].lower() == label]

        total = len(filtered)
        start = (page - 1) * page_size
        end = start + page_size
        page_items = filtered[start:end]

        # statistik label
        label_counts = count_by_label(ds_index.items)
        labels = sorted(ds_index.label_dirs.keys())

        return render_template(
            "pbl0203.html",
            dataset_dir=os.path.relpath(DATASET_DIR, APP_ROOT),
            labels=labels,
            current_label=label,
            label_counts=label_counts,
            total=total,
            page=page,
            page_size=page_size,
            max_page=max(1, (total + page_size - 1) // page_size),
            items=page_items,
        )

    @app.get("/pbl0203/thumb")
    def pbl0203_thumb():
        # rel = path relatif dari dataset root
        rel = request.args.get("rel")
        if not rel:
            abort(400, "Missing rel")

        abs_img = safe_join(DATASET_DIR, rel)
        if not abs_img or not os.path.isfile(abs_img):
            abort(404)

        ext = os.path.splitext(abs_img)[1].lower()
        if ext not in ALLOWED_IMG_EXT:
            abort(415)

        cache_key = rel.replace("/", "__").replace("\\", "__")
        cache_name = f"{cache_key}.jpg"
        abs_thumb = os.path.join(THUMB_CACHE_DIR, cache_name)

        if os.path.isfile(abs_thumb):
            return send_file(abs_thumb, mimetype="image/jpeg", max_age=3600)

        # build thumbnail
        try:
            with Image.open(abs_img) as im:
                im = im.convert("RGB")
                im.thumbnail(THUMB_SIZE)
                im.save(abs_thumb, format="JPEG", quality=85, optimize=True)
        except Exception:
            abort(500, "Failed to generate thumbnail")

        return send_file(abs_thumb, mimetype="image/jpeg", max_age=3600)

    @app.get("/pbl0203/image")
    def pbl0203_image():
        # tampilkan file aslinya (hati-hati: bisa besar)
        rel = request.args.get("rel")
        if not rel:
            abort(400, "Missing rel")

        abs_img = safe_join(DATASET_DIR, rel)
        if not abs_img or not os.path.isfile(abs_img):
            abort(404)

        ext = os.path.splitext(abs_img)[1].lower()
        if ext not in ALLOWED_IMG_EXT:
            abort(415)

        mime = mimetypes.guess_type(abs_img)[0] or "application/octet-stream"
        return send_file(abs_img, mimetype=mime, max_age=3600)

    return app


def safe_join(root: str, rel: str) -> Optional[str]:
    # anti path traversal
    rel = rel.lstrip("/\\")
    candidate = os.path.abspath(os.path.join(root, rel))
    root_abs = os.path.abspath(root)
    if not candidate.startswith(root_abs + os.sep) and candidate != root_abs:
        return None
    return candidate


def build_dataset_index(dataset_dir: str) -> DatasetIndex:
    if not os.path.isdir(dataset_dir):
        # tetap jalan, tapi kosong
        return DatasetIndex(label_dirs={}, items=[])

    # Cari folder label yang berisi gambar.
    # Umumnya dataset klasifikasi Kaggle: root/{AI,Human}/...
    label_dirs = {}
    for name in os.listdir(dataset_dir):
        p = os.path.join(dataset_dir, name)
        if os.path.isdir(p) and not name.startswith("_"):
            label_dirs[name] = p

    items: List[Tuple[str, str, str]] = []
    for label, dirpath in label_dirs.items():
        for root, _, files in os.walk(dirpath):
            for fn in files:
                ext = os.path.splitext(fn)[1].lower()
                if ext in ALLOWED_IMG_EXT:
                    abs_path = os.path.join(root, fn)
                    rel_path = os.path.relpath(abs_path, dataset_dir).replace("\\", "/")
                    items.append((label, rel_path, fn))

    # sort agar stabil
    items.sort(key=lambda x: (x[0].lower(), x[2].lower()))
    return DatasetIndex(label_dirs=label_dirs, items=items)


def count_by_label(items: List[Tuple[str, str, str]]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for label, _, _ in items:
        out[label] = out.get(label, 0) + 1
    return out


if __name__ == "__main__":
    app = create_app()
    # Host 0.0.0.0 biar gampang kalau mau run di docker/VM
    app.run(host="0.0.0.0", port=5000, debug=True)
