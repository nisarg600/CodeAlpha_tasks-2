# SupportAI — FAQ Customer Support Chatbot (TF-IDF + Cosine Similarity)

**Author:** Nisarg Pawar | **Program:** CodeAlpha Internship — Project 2

A production-structured Natural Language Processing (NLP) customer support FAQ chatbot built for **CodeAlpha Project 2**. The system normalizes incoming user queries, indexes a categorized FAQ knowledge base with **TF-IDF (unigrams + bigrams)** and **character n-gram typo fallback**, ranks answers via **Cosine Similarity**, and exposes both a full-featured **CLI** and a **modern zero-dependency Web Application + REST API**.

---

## Key Features

- **NLP Matching Engine (`chatbot.py`)**
  - Custom text preprocessing: contraction expansion (`can't` -> `cannot`), punctuation normalization, and domain inflection normalization (`cancelling` -> `cancel`, `orders` -> `order`).
  - Topic-fair IDF weighting over 24 structured FAQs across 6 categories, indexing canonical questions, natural variations, and domain keywords.
  - Unigram + bigram word TF-IDF matching (`sublinear_tf=True`) with conservative character n-gram (`char_wb`, 3–5) fallback for minor typos (e.g., `"passwrod"`).
  - Confidence classification (`High`, `Medium`, `Low`, `None`), Top-K ranked candidate inspection, and clickable **"Did you mean?"** suggestions for borderline queries.
- **Interactive CLI (`chatbot.py`)**
  - Colorized terminal interface with slash commands (`/help`, `/categories`, `/list`, `/threshold`, `/stats`, `/clear`, `quit`/`exit`).
  - Automation flags: `--query`, `--json`, `--threshold`, `--faqs`, `--benchmark`, `--no-color`.
- **Web UI & REST API (`web_app.py`)**
  - Multi-threaded HTTP server (`ThreadingHTTPServer`) with zero extra web dependencies beyond `scikit-learn`.
  - Modern responsive chat UI with adjustable threshold slider, live session analytics, searchable Knowledge Base Explorer modal, Top-K candidate inspector, clickable suggestion chips, feedback buttons (`Helpful` / `Not Helpful`), and transcript export.
  - JSON REST endpoints: `GET /api/health`, `GET /api/faqs`, `GET /api/stats`, `POST /api/chat`, `POST /api/feedback`.
- **Optional Streamlit UI (`app.py`)**
  - Alternative Streamlit chat interface synced with the `FAQBot` metadata and category filters.

---

## Project Structure

```text
CodeAlpha project 2/
├── faqs.json          # 24 structured customer support FAQs (ID, category, variations, keywords, answer)
├── chatbot.py         # Preprocessing, TF-IDF + Cosine Similarity engine, CLI & benchmark runner
├── web_app.py         # Multi-threaded web server, REST API & interactive browser UI
├── app.py             # Optional Streamlit web interface
├── test_chatbot.py    # Automated unit & HTTP API integration test suite
├── requirements.txt   # Python dependencies (core: scikit-learn)
├── .gitignore         # Standard Python ignore rules
└── README.md          # Project documentation & evaluation report
```

---

## Methodology & Mathematical Formulation

### 1. Text Preprocessing
Before vectorization, queries and FAQ entries pass through `preprocess_text()`:
1. Lowercasing and apostrophe normalization.
2. Contraction expansion (`"haven't"` -> `"have not"`, `"i'm"` -> `"i am"`).
3. Punctuation removal while preserving alphanumeric domain tokens (e.g., `2fa`, `30`).
4. Inflection and plural normalization (e.g., `"cancelling"` -> `"cancel"`, `"damaged"` -> `"damage"`).

### 2. TF-IDF Vectorization & Cosine Similarity
Each FAQ topic contributes a combined document for unbiased Inverse Document Frequency (IDF) fitting, while canonical questions, variations, and combined text are indexed in the utterance matrix:

$$\text{TF-IDF}(t, d, D) = \text{TF}(t, d) \times \left(\ln\left(\frac{1 + |D|}{1 + |\{d \in D : t \in d\}|}\right) + 1\right)$$

Similarity between normalized user vector $\mathbf{u}$ and indexed vector $\mathbf{v}$ is computed via cosine similarity:

$$\text{Cosine Similarity}(\mathbf{u}, \mathbf{v}) = \frac{\mathbf{u} \cdot \mathbf{v}}{\|\mathbf{u}\|_2 \|\mathbf{v}\|_2}$$

Each FAQ receives the maximum similarity across its canonical question and variations. If the top word-level similarity falls below the confidence threshold (default `0.20`), a strict character n-gram fallback (`char_wb`, threshold `0.48`) checks for minor spelling typos without falsely matching unrelated topics.

---

## Benchmark & Evaluation

Run the built-in benchmark suite via:
```bash
python chatbot.py --benchmark
```

Tested against 12 benchmark queries (exact matches, paraphrases, inflections, typos, and out-of-domain rejections):
- **Accuracy:** `12/12 passed (100.0%)`
- **Average Query Latency:** `~1 ms`

| Query | Expected | Matched ID | Score | Result |
| :--- | :---: | :---: | :---: | :---: |
| `"How do I reset my password?"` | Match | `FAQ-001` | 1.00 | PASS |
| `"I forgot my password, what should I do?"` | Match | `FAQ-001` | 1.00 | PASS |
| `"Where do I get help?"` | Match | `FAQ-006` | 1.00 | PASS |
| `"Can I stop an order?"` | Match | `FAQ-009` | 1.00 | PASS |
| `"How can I track my package?"` | Match | `FAQ-010` | 1.00 | PASS |
| `"What payment cards are accepted?"` | Match | `FAQ-021` | 0.37 | PASS |
| `"My item arrived broken"` | Match | `FAQ-020` | 0.61 | PASS |
| `"How long for a refund?"` | Match | `FAQ-018` | 0.54 | PASS |
| `"Can I passwrod reset?"` | Match | `FAQ-001` | 0.58 | PASS |
| `"What is the weather today in Tokyo?"` | Reject | — | 0.00 | PASS |
| `"Recipe for homemade pepperoni pizza"` | Reject | — | 0.00 | PASS |
| `"Who won the 2022 World Cup?"` | Reject | — | 0.00 | PASS |

---

## Limitations & Future Work

- **Vocabulary Coverage:** TF-IDF relies on lexical or character-level overlap; novel synonyms outside the indexed variations/keywords (e.g., `"reimburse"` instead of `"refund"`) may score low unless added to `faqs.json`.
- **Single-Turn Context:** Each query is evaluated independently without multi-turn conversation memory.
- **Future Enhancements:** Semantic dense embeddings (e.g., Sentence-Transformers) or hybrid BM25 + vector retrieval.

---

## Getting Started

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Interactive CLI
```bash
python chatbot.py
```
Single-query JSON mode:
```bash
python chatbot.py --query "Can I stop an order?" --json
```

### 3. Run the Web Application
```bash
python web_app.py
```
Opens `http://localhost:8501` automatically (pass `--no-browser` or `--port 8080` to customize).

Optional Streamlit UI (requires `pip install streamlit`):
```bash
streamlit run app.py
```

### 4. Run Automated Tests
```bash
python test_chatbot.py
```

---

## Author

**Nisarg Pawar**  
CodeAlpha Project 2 — FAQ Chatbot (NLP / TF-IDF + Cosine Similarity)
