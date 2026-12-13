import re
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from extract import pdf_to_text

COMMANDS = {"find", "derive", "draw", "determine", "obtain", "sketch",
            "explain", "construct", "plot", "compare", "comment"}
# A question ends at its marks tag: [10], {10}, [8 Marks], (5 Mark)
END = re.compile(r"[\[{]\s*\d{1,2}(?:\.\d)?\s*(?:marks?)?\s*[\]}]"
                 r"|[\[{(|]\s*\d{1,2}(?:\.\d)?\s*marks?\s*[\]})|]", re.I)
NOISE = re.compile(r"\(\s*CO[^)]{0,12}\)|Page\s*\d+\s*of\s*\d+", re.I)


def split_questions(text):
    # Drop the cover-page text before "Answer all Questions (... Marks)"
    head = re.search(r"(?is)Answer\s+(?:all|any)\s+(?:the\s+)?questions?"
                     r"(?:[^)\n]{0,40}Marks\s*\))?", text[:4000])
    if head:
        text = text[head.end():]
    questions = []
    for part in END.split(text)[:-1]:  # text after the last tag is the footer
        q = " ".join(NOISE.sub(" ", part).split())
        if len(re.findall(r"[A-Za-z]{3,}", q)) >= 6:  # skip OCR scraps
            questions.append(q)
    return questions


def overlap(x, y):
    return len(x & y) / len(x | y) if x | y else 0.0


def read_topics(path):
    """One topic per syllabus module (or per line if there are no modules)."""
    path = Path(path)
    text = pdf_to_text(path) if path.suffix.lower() == ".pdf" else path.read_text(encoding="utf-8")
    blocks = re.split(r"(?mi)^(?=\s*Module\s*[:\-]?\s*\d)", text)
    blocks = [b.strip() for b in blocks if re.match(r"(?i)\s*Module", b)]
    if not blocks:
        blocks = [line.strip() for line in text.splitlines() if line.strip()]
    return [b.splitlines()[0] for b in blocks], blocks


def analyse(folder, syllabus_file, deleted=()):
    rows = []
    for f in sorted(Path(folder).glob("*.pdf")):
        for n, q in enumerate(split_questions(pdf_to_text(f)), 1):
            note = ""
            if "¤" in q:  # doubtful text: tell the student where to look
                q = " ".join(q.replace("¤", " ").split())
                printed = re.match(r"\D{0,4}?0?([1-9]\d?)\s*[.)]", q)
                where = f"question {printed[1]}" if printed else f"the original (number unreadable; it is item {n} found)"
                note = f"Unclear scan. Check {where} in {f.stem}."
            rows.append({"paper": f.stem, "question": q, "note": note})
    if not rows:
        raise SystemExit("No questions found. Check the folder and numbering format.")
    df = pd.DataFrame(rows)
    df.to_csv(Path(folder) / "questions.csv", index=False)  # check the splitting here
    print(df.paper.value_counts().to_string(), "\n")

    # Match each question to a syllabus topic
    names, topics = read_topics(syllabus_file)
    vec = TfidfVectorizer(stop_words="english")
    m = vec.fit_transform(topics + df.question.tolist())
    scores = cosine_similarity(m[len(topics):], m[:len(topics)])
    df["topic"] = [names[s.argmax()] if s.max() > 0 else "Unmatched" for s in scores]
    # A deleted entry removes a module by name, or any question mentioning it
    for d in deleted:
        gone = (df.topic.str.contains(d, case=False, regex=False)
                | df.question.str.contains(d, case=False, regex=False))
        df = df[~gone]
    df = df.reset_index(drop=True)
    if df.empty:
        return df

    # Find repeats within each topic
    vec = TfidfVectorizer(stop_words="english")
    sim = cosine_similarity(vec.fit_transform(df.question))
    words = [set(vec.build_analyzer()(q)) for q in df.question]
    model = joblib.load("model.joblib")["model"] if Path("model.joblib").exists() else None

    def is_repeat(i, j):
        if model is None:
            return sim[i, j] >= 0.25
        a, b = df.question[i].lower(), df.question[j].lower()
        x = pd.DataFrame([{
            "tfidf": sim[i, j],
            "words": overlap(words[i], words[j]),
            "commands": overlap(set(re.findall(r"[a-z]+", a)) & set(COMMANDS),
                            set(re.findall(r"[a-z]+", b)) & set(COMMANDS)),
            "numbers": overlap(set(re.findall(r"\d+", a)), set(re.findall(r"\d+", b))),
            "length": abs(len(a) - len(b)) / max(len(a), len(b)),
        }])
        return bool(model.predict(x)[0])

    group = list(range(len(df)))
    for i in range(len(df)):
        for j in range(i):
            if df.topic[i] == df.topic[j] and group[i] != group[j] and is_repeat(i, j):
                old = group[i]
                group = [group[j] if g == old else g for g in group]
    df["group"] = group

    # Rank: seen in more papers first, then more recent
    df["year"] = df.paper.str.extract(r"(20\d\d)", expand=False).fillna("0").astype(int)
    ranked = [{"topic": g.topic.iloc[0],
               "question": g.sort_values("year").question.iloc[-1],
               "note": g.sort_values("year").note.iloc[-1],
               "papers": g.paper.nunique(),
               "latest_year": g.year.max(),
               "seen_in": "; ".join(sorted(g.paper.unique()))}
              for _, g in df.groupby("group")]
    return pd.DataFrame(ranked).sort_values(["papers", "latest_year"], ascending=False)


if __name__ == "__main__":
    result = analyse(sys.argv[1], sys.argv[2], sys.argv[3:])
    result.to_csv("predictions.csv", index=False)
    top = result.groupby("topic").papers.sum().sort_values(ascending=False)
    print("Topics most likely to repeat:\n" + top.to_string(), "\n")
    for r in result.head(10).itertuples():
        print(f"[{r.papers} paper(s)] {r.topic}\n   {r.question[:150]}\n   {r.note}\n")
