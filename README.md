# Exam Paper Analyzer

Upload past question papers and a syllabus, and see which questions keep
coming back, grouped by syllabus module.

## What it does

- Reads typed and scanned PDFs (Tesseract OCR)
- Splits papers into questions using their marks tags, such as `[10]`
- Matches each question to a syllabus module
- Skips topics you list as removed from the exam
- Groups similar questions and ranks them by the number of papers
- Flags unclear scans so you can check the original

## How it works

`PDFs → text → questions → modules → repeat groups → ranked list`

Modules and repeats are matched with TF-IDF and cosine similarity. Uploads
are stored in a temporary folder and deleted after each request.

**Stack:** Python, Flask, scikit-learn, pandas, pdfplumber, Tesseract, React

## Run it locally

Install [Tesseract](https://github.com/UB-Mannheim/tesseract/wiki) first,
then:

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:5000. If Tesseract is not found, set its path in
`extract.py`.

## Model experiment

I built a logistic regression classifier to decide whether two questions
are repeats, using five features: TF-IDF similarity, shared words, command
words, numbers and length difference. It was trained on hand-labelled
Control Systems questions.

| Method (32 test pairs) | F1 |
|---|---|
| Always answer "repeat" | 0.90 |
| My classifier | 0.71 |

The classifier did worse than the trivial baseline, so the app does not use
it. The likely causes are very little data (56 training pairs) and broad
labels. The test ran before a small fix to the command-word feature.

`model.py` trains the classifier and `baseline.py` scores the TF-IDF method.
The labelled data is not included.

## Limitations

- Table-style papers without bracketed marks may give no questions
- Photos, equations and diagrams are often read badly
- TF-IDF misses repeats that are worded very differently
- Removed topics are matched by exact phrase or module name
- Tested only on Control Systems papers
- The ranking shows what has repeated; it cannot guarantee the next exam

## Next steps

Table-row detection for scanned papers, more labelled data, and deployment
on AWS EC2.