"""
AI Tell Self-Audit — Flask app.

Upload an image, get back a scorecard against the "generic AI output"
rubric: default accent colors, uncanny symmetry, uniform grids, dead-center
composition, stock-photo blandness. Runs entirely on local heuristics
(Pillow + numpy) — no API key required. See llm_critique.py for the
optional Claude-vision enhancement layer.
"""

from __future__ import annotations

import io

from flask import Flask, jsonify, render_template, request
from PIL import Image

from analysis import score_image
from llm_critique import get_llm_critique, is_available

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10MB upload cap

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}


def _allowed(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route("/")
def index():
    return render_template("index.html", llm_available=is_available())


@app.route("/analyze", methods=["POST"])
def analyze():
    file = request.files.get("image")
    if file is None or file.filename == "":
        return render_template(
            "index.html", error="Choose an image first.", llm_available=is_available()
        ), 400

    if not _allowed(file.filename):
        return render_template(
            "index.html",
            error="Use a PNG, JPG, or WEBP file.",
            llm_available=is_available(),
        ), 400

    image_bytes = file.read()

    # Validate it's actually a readable image before scoring.
    try:
        Image.open(io.BytesIO(image_bytes)).verify()
    except Exception:
        return render_template(
            "index.html", error="That file isn't a valid image.", llm_available=is_available()
        ), 400

    scorecard = score_image(image_bytes)
    llm_note = get_llm_critique(image_bytes) if is_available() else None

    if request.headers.get("Accept") == "application/json":
        payload = scorecard.to_dict()
        payload["llm_critique"] = llm_note
        return jsonify(payload)

    return render_template(
        "index.html",
        result=scorecard.to_dict(),
        llm_note=llm_note,
        llm_available=is_available(),
    )


@app.route("/api/analyze", methods=["POST"])
def api_analyze():
    """JSON-only endpoint for programmatic use / demo scripting."""
    file = request.files.get("image")
    if file is None or file.filename == "":
        return jsonify({"error": "no image provided"}), 400
    if not _allowed(file.filename):
        return jsonify({"error": "unsupported file type"}), 400

    image_bytes = file.read()
    try:
        Image.open(io.BytesIO(image_bytes)).verify()
    except Exception:
        return jsonify({"error": "invalid image"}), 400

    scorecard = score_image(image_bytes)
    payload = scorecard.to_dict()
    payload["llm_critique"] = get_llm_critique(image_bytes) if is_available() else None
    return jsonify(payload)


if __name__ == "__main__":
    app.run(debug=True, port=5050)
