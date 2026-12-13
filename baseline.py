from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.metrics.pairwise import cosine_similarity

TEST_PAPER = 'FAT B2 Fall 2026'

df = pd.read_csv("labels_option_b.csv")
is_test = (df.paper == TEST_PAPER).to_numpy()

vec = TfidfVectorizer(stop_words="english")
vec.fit(df.question_text[~is_test])
sim = cosine_similarity(vec.transform(df.question_text))

rows = []

for i,j in combinations(range(len(df)), 2):
    if df.topic[i] != df.topic[j]:
        continue
    rows.append({
        "a": i, "b": j, "score": sim[i, j],
        "repeat": int(df.repeat_group_id[i] == df.repeat_group_id[j]),
        "test": bool(is_test[i] or is_test[j]),
    })
pairs = pd.DataFrame(rows)
train, test = pairs[~pairs.test], pairs[pairs.test]

cutoffs = np.arange(0.05,0.96,0.05)
best = max(cutoffs, key=lambda t: f1_score(train.repeat, train.score>=t, zero_division=0))

pred = test.score>=best
print(f"train pairs: {len(train)} ({train.repeat.sum()} repeats)")
print(f"test pairs:  {len(test)} ({test.repeat.sum()} repeats)")
print(f"cutoff:      {best:.2f}")
print(f"precision:   {precision_score(test.repeat, pred, zero_division=0):.2f}")
print(f"recall:      {recall_score(test.repeat, pred, zero_division=0):.2f}")
print(f"F1:          {f1_score(test.repeat, pred, zero_division=0):.2f}")

if pairs.repeat.nunique() < 2:
    print("\nWARNING: every pair has the same label. Relabel before trusting these scores.")
