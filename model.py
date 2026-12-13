import re
from itertools import combinations

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.metrics.pairwise import cosine_similarity

TEST_PAPER = "FAT B2 Fall 2026"
COMMANDS = ["find", "derive", "draw", "determine", "obtain", "sketch",
            "explain", "construct", "plot", "compare", "comment"]

df = pd.read_csv("labels_option_b.csv")
is_test = (df.paper == TEST_PAPER).to_numpy()
assert is_test.any(), f"No paper called {TEST_PAPER!r}"

vec = TfidfVectorizer(stop_words="english")
vec.fit(df.question_text[~is_test])
sim = cosine_similarity(vec.transform(df.question_text))
analyze = vec.build_analyzer()

def overlap(x,y):
    return len(x & y) / len(x | y) if x | y else 0.0

def features(i, j):
    a, b = df.question_text[i].lower(), df.question_text[j].lower()
    wa, wb = set(analyze(a)), set(analyze(b))
    return {
        "tfidf": sim[i, j],
        "words": overlap(wa, wb),
        "commands": overlap(set(re.findall(r"[a-z]+", a)) & set(COMMANDS),
                            set(re.findall(r"[a-z]+", b)) & set(COMMANDS)),
        "numbers": overlap(set(re.findall(r"\d+", a)), set(re.findall(r"\d+", b))),
        "length": abs(len(a) - len(b)) / max(len(a), len(b)),
    }

rows, X = [], []
for i,j in combinations(range(len(df)), 2):
    if df.topic[i] != df.topic[j]:
        continue
    rows.append({"repeat": int(df.repeat_group_id[i] == df.repeat_group_id[j]),
                "test": bool(is_test[i] or is_test[j])})
    X.append(features(i,j))

pairs, X = pd.DataFrame(rows), pd.DataFrame(X)

y_train, y_test = pairs.repeat[~pairs.test], pairs.repeat[pairs.test]
model = LogisticRegression(class_weight = "balanced")
model.fit(X[~pairs.test], y_train)

def report(name, pred):
    print(f"{name:14} P={precision_score(y_test,pred, zero_division=0): .2f} "
        f"R={recall_score(y_test, pred, zero_division=0): .2f} "
        f"F1={f1_score(y_test, pred, zero_division=0): .2f}")

report("Always repeat: ", [1] * len(y_test))
report("My model =  ", model.predict(X[pairs.test]))
print("\nFeature weights: ", dict(zip(X.columns, model.coef_[0].round(2))))
joblib.dump({"model":model,"vectorizer":vec}, "model.joblib")