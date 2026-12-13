"""Flask API: upload papers and a syllabus, get ranked questions back."""
import tempfile
from pathlib import Path

from flask import Flask, jsonify, request
from werkzeug.utils import secure_filename

from pipeline import analyse

app = Flask("Exam Analyser")
app.config["MAX_CONTENT_LENGTH"] = 100 * 1024 * 1024  # 40 MB per upload


@app.get("/")
def home():
    return app.send_static_file("index.html")


@app.post("/api/analyse")
def run():
    papers = [f for f in request.files.getlist("papers") if f.filename.lower().endswith(".pdf")]
    syllabus = request.files.get("syllabus")
    if not papers or not syllabus or not syllabus.filename.lower().endswith(".pdf"):
        return jsonify(error="Upload question paper PDFs and a syllabus PDF."), 400

    # The temporary folder and every upload are deleted when this block ends
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp, "papers")
        folder.mkdir()
        for n, f in enumerate(papers):
            f.save(folder / (secure_filename(f.filename) or f"paper{n}.pdf"))
        syllabus_path = Path(tmp, "syllabus.pdf")
        syllabus.save(syllabus_path)
        try:
            result = analyse(folder, syllabus_path, request.form.getlist("deleted"))
        except SystemExit as e:  # raised when no questions are found
            return jsonify(error=str(e)), 422

    return app.response_class(result.to_json(orient="records"), mimetype="application/json")


if __name__ == "__main__":
    app.run(port=5000)
