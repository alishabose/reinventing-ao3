"""Build data.json for the faceted browser from the combined AO3 CSV.

Usage: python prep.py AO3_Combined_Final.csv data.json
"""
import json
import re
import sys
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline

src, out = sys.argv[1], sys.argv[2]
df = pd.read_csv(src, dtype={"work_id": str})


def split_list(v):
    if pd.isna(v) or not str(v).strip():
        return []
    return [s.strip() for s in str(v).split(";") if s.strip()]


def to_int(v):
    if pd.isna(v):
        return 0
    return int(str(v).replace(",", "").split(".")[0] or 0)


# ---------- paragraph reconstruction ----------
# The CSV flattened all line breaks, so rebuild readable paragraphs:
# a new paragraph starts at each new line of dialogue, and long runs of
# narration are broken every few sentences.
SENT = re.compile(r'(?<=[.!?…”"])\s+(?=[“"‘A-Z*(\[])')
OPENQ = ("“", '"', "‘")


def paragraphs(text):
    text = re.sub(r"^\s*Work Text:\s*", "", text).strip()
    sents = SENT.split(text)
    paras, cur, narr = [], [], 0
    for s in sents:
        s = s.strip()
        if not s:
            continue
        starts_dialogue = s.startswith(OPENQ)
        if cur and (starts_dialogue or narr >= 4 or
                    (cur[-1].rstrip().endswith(("”", '"')) and not starts_dialogue and narr == 0 and len(cur) > 1)):
            paras.append(" ".join(cur))
            cur, narr = [], 0
        cur.append(s)
        narr = 0 if starts_dialogue else narr + 1
    if cur:
        paras.append(" ".join(cur))
    return paras


# ---------- derived "setting" facet from freeform tags ----------
SETTING_RULES = [
    ("Marauders Era", r"marauder|first wizarding war|1970s|hogwarts era \(1970"),
    ("Founders / Historical", r"founders|hogwarts legacy|1890|historical"),
    ("Hogwarts years", r"hogwarts( years|  eighth| sixth| seventh| fifth)|eighth year|(sixth|seventh|fifth|fourth) year|yule ball|triwizard|^hogwarts$"),
    ("Post-War / Adult", r"post[- ]war|post-hogwarts|epilogue what epilogue|ewe|auror|after the war|next generation|post-battle"),
    ("Muggle / Modern AU", r"muggle|modern setting|modern au|no magic|coffee shop|college|university"),
    ("Canon Divergence / AU", r"canon divergence|alternate universe|time travel|\bau\b|fix-it"),
]


def setting(tags):
    joined = [t.lower() for t in tags]
    hits = []
    for name, pat in SETTING_RULES:
        if any(re.search(pat, t) for t in joined):
            hits.append(name)
    return hits or ["Unmarked"]


def length_bin(n):
    if n < 1000:
        return "Under 1k words"
    if n < 2000:
        return "1k–2k words"
    if n < 3000:
        return "2k–3k words"
    return "3k+ words"


def kudos_bin(k):
    if k < 50:
        return "Under 50 kudos"
    if k < 250:
        return "50–249 kudos"
    if k < 1000:
        return "250–999 kudos"
    return "1,000+ kudos"


# ---------- reproduce the HW3 classifier (cross-validated) ----------
texts = df["Work Text"].astype(str).tolist()
labels = np.array(df["Label"].astype(str).tolist())
model = Pipeline([
    ("vec", CountVectorizer(lowercase=True, binary=True, min_df=2, token_pattern=r"[A-Za-z0-9']+")),
    ("clf", LogisticRegression(C=1.0, max_iter=10000)),
])
n_splits = min(5, Counter(labels).most_common()[-1][1])
cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=0)
probs = cross_val_predict(model, texts, labels, cv=cv, method="predict_proba")
classes = np.unique(labels)
pred = classes[probs.argmax(1)]
acc = float((pred == labels).mean())
print(f"CV accuracy {acc:.3f}  (majority {Counter(labels).most_common(1)[0][1] / len(labels):.3f})")

works = []
for i, r in df.iterrows():
    tags = split_list(r["additional tags"])
    rels = split_list(r["relationship"])
    cats = split_list(r["category"]) or ["Unspecified"]
    words = to_int(r["words"])
    kudos = to_int(r["kudos"])
    p = probs[i]
    order = np.argsort(-p)
    works.append({
        "id": r["work_id"],
        "title": str(r["title"]),
        "author": "" if pd.isna(r["author"]) else str(r["author"]),
        "label": r["Label"],
        "pred": str(classes[order[0]]),
        "pred_conf": round(float(p[order[0]]), 3),
        "pred2": str(classes[order[1]]),
        "probs": {str(c): round(float(x), 3) for c, x in zip(classes, p)},
        "rating": r["rating"],
        "category": cats,
        "relationship": rels,
        "rel_kind": sorted({"Romantic (/)" if "/" in x else "Platonic (&)" for x in rels}) or ["No relationship tagged"],
        "characters": split_list(r["character"]),
        "tags": tags,
        "setting": setting(tags),
        "published": str(r["published"]),
        "year": str(r["published"])[:4],
        "words": words,
        "length": length_bin(words),
        "chapters": str(r["chapters"]),
        "kudos": kudos,
        "popularity": kudos_bin(kudos),
        "hits": to_int(r["hits"]),
        "bookmarks": to_int(r["bookmarks"]),
        "comments": to_int(r["comments"]),
        "paras": paragraphs(str(r["Work Text"])),
    })

with open(out, "w", encoding="utf-8") as f:
    json.dump({"works": works, "classes": [str(c) for c in classes], "cv_accuracy": round(acc, 3)}, f, ensure_ascii=False)
print("wrote", len(works), "works")

# also save predictions as a standalone CSV (assignment asks for actual outputs)
pd.DataFrame({
    "work_id": df["work_id"], "title": df["title"], "hand_label": labels, "predicted": pred,
    **{f"p_{c}": probs[:, j].round(4) for j, c in enumerate(classes)},
}).to_csv(out.replace(".json", "_predictions.csv"), index=False)
