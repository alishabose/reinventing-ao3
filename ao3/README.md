# Reinventing AO3: a faceted browser for Harry Potter one-shots

A faceted browser and BM25 search engine for my collection of Harry Potter one-shot fanfics from AO3, aimed at first-time fanfiction readers. Stories sit on bookshelves by mood, and a short quiz combines the mood classifier, metadata and BM25 to pick a story for you. You can filter by facet, search the full text, and read any story in a formatted reader.

## Running it

**Easiest:** double-click `standalone.html`. All the data is built into the file, so it works offline in any modern browser.

**From source:** `index.html` loads `data.json`, and browsers block that over `file://`, so serve the folder first:

```bash
python -m http.server 8000
# then open http://localhost:8000/index.html
```

## Rebuilding the data

```bash
pip install pandas scikit-learn
python prep.py AO3_Combined_Final.csv data.json   # writes data.json + data_predictions.csv
python build_standalone.py                        # writes standalone.html
```

## Files

| File | What it is |
|---|---|
| `AO3_Combined_Final.csv` | The collection: AO3 metadata, full text and my hand-labeled `Label` (mood) for every work |
| `prep.py` | Cleans the metadata, derives facets, rebuilds paragraphs, re-runs the HW3 classifier |
| `data.json` | The processed collection the browser loads |
| `data_predictions.csv` | Cross-validated classifier output: hand label, predicted label and per-class probabilities for every work |
| `index.html` | The browser (HTML/CSS/JS, no build step) |
| `standalone.html` | `index.html` with `data.json` built in |

## Facets

AND across facets, OR within a facet. Each count shows how many results you'd get by adding that value, given every other active filter and the search (Hearst-style query previews). Values with no results are dimmed rather than hidden in the fixed facets.

| Facet | Source | Notes |
|---|---|---|
| **Mood** | **Invented by me, hand-labeled** | romance, angst, comedy, family, conflict, character-focused |
| Model's guess | HW3 classifier | Bag-of-words logistic regression, binary counts, min_df=2, C=1, 5-fold stratified CV |
| Me vs. the model | Derived | Agree/disagree, for finding boundary cases |
| Setting | Derived from freeform tags by regex rules in `prep.py` | Multi-valued; **"Unmarked"** is the residual category (≈42% of works had no setting tag) |
| Rating | AO3 | |
| Relationship category | AO3 | Missing values become "Unspecified" |
| Romantic or platonic | Derived from the relationship tag (`/` vs `&`) | |
| Pairing, Characters, Tags | AO3 | Searchable inside the facet |
| Length, Popularity, Year | AO3, binned | |

## Find my story (quiz)

Five questions: mood, characters, setting, crowd favourite vs. hidden gem, and an optional free-text "perfect scene". Each story is scored as 3 × the classifier's probability for the chosen mood + 2.5 if I hand-labeled it with that mood + 2 for a character match + 1.5 for a setting match + up to 1.5 for popularity (log kudos) + 3 × normalized BM25 for the free text, plus a little randomness so retakes vary. Each match lists why it was picked.

## Search

BM25 (k1 = 1.2, b = 0.75, idf = log(N/df)) with the same tokenizer as my BM25 notebook, built in the browser when the page loads. Scores match the notebook. For example, Q10's top result is "Hearts Collide" at 11.47. The notebook's collection had one more story than the CSV, so some scores differ slightly in later decimal places.

- The ten test queries (Q01–Q10) from my evaluation are one-click buttons in the header.
- Search and facets combine: search first, then narrow down with facets. That makes it easy to see where browsing beats querying.
- The reader highlights query terms (idf > 0.9, so words like "the" aren't highlighted) and scrolls to the first match.

## Notes and limitations

- **Paragraphs are reconstructed.** The CSV stores each story's text with line breaks removed, so `prep.py` rebuilds paragraphs: a new paragraph starts at each new line of dialogue, and long stretches of narration are split every few sentences. Paragraphing won't exactly match the author's original.
- **Classifier is re-run, not copied.** The HW3 notebook used 279 items. `prep.py` re-runs the same setup on the whole collection (CV accuracy ≈ 0.40 vs. 0.31 majority baseline), so individual predictions may differ from the notebook.
- The "Setting" facet is rule-based over tags. Untagged works fall into "Unmarked", even when the text clearly has a setting.
