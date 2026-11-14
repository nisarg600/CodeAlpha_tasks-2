# FAQ Chatbot using TF-IDF & Cosine Similarity

An intelligent Natural Language Processing (NLP) conversational agent designed for **CodeAlpha Project 2**. The chatbot matches user queries against a curated knowledge base of frequently asked customer support questions using **Term Frequency - Inverse Document Frequency (TF-IDF)** vectorization and **Cosine Similarity**.

---

## 📌 Project Overview

Customer support portals often receive repetitive questions regarding order tracking, account recovery, refund processing, and payment options. This project provides an automated FAQ answering system that:
1. Preprocesses and indexes FAQ questions into TF-IDF vector space.
2. Vectorizes user questions at runtime.
3. Computes pairwise cosine similarity against all indexed FAQs.
4. Determines the closest match and applies a confidence threshold to admit when no good answer exists.
5. Provides both a **Command-Line Interface (CLI)** and an **Interactive Web Interface**.

---

## 🗂️ Project Structure

```text
CodeAlpha project 2/
├── faqs.json          # Knowledge base with 20 categorized customer service Q&A pairs
├── chatbot.py         # Core NLP vectorization, similarity matching & CLI chat loop
├── web_app.py         # Zero-dependency, modern glassmorphic web interface (Python stdlib)
├── app.py             # Optional Streamlit interactive web interface
├── test_chatbot.py    # Automated test suite (unit tests & edge cases)
├── requirements.txt   # Project dependencies (scikit-learn, streamlit)
└── README.md          # Comprehensive documentation and evaluation report
```

---

## 🧠 Methodology & Mathematical Formulation

### 1. Text Preprocessing
Input questions undergo text normalization:
- **Lowercasing**: Ensures case-insensitive comparisons (`"Password"` vs `"password"`).
- **Stop Words Removal**: Eliminates common English filler words (e.g., *the*, *is*, *at*, *which*) using Scikit-Learn's built-in English stop-word dictionary.

### 2. TF-IDF Vectorization
The FAQ collection is converted into numerical vector representations where terms are weighted by importance:

$$\text{TF}(t, d) = \frac{f_{t, d}}{\sum_{t' \in d} f_{t', d}}$$

$$\text{IDF}(t, D) = \ln\left(\frac{1 + |D|}{1 + |\{d \in D : t \in d\}|}\right) + 1$$

$$\text{TF-IDF}(t, d, D) = \text{TF}(t, d) \times \text{IDF}(t, D)$$

- High weight is assigned to informative keywords (e.g., *cancel*, *refund*, *tracking*).
- Low weight is given to common words across documents.
- Vectors are L2-normalized so that query length differences do not distort similarity scores.

### 3. Cosine Similarity Matching
The degree of alignment between the user query vector $\mathbf{u}$ and candidate FAQ vector $\mathbf{v}$ is calculated as:

$$\text{Cosine Similarity}(\mathbf{u}, \mathbf{v}) = \frac{\mathbf{u} \cdot \mathbf{v}}{\|\mathbf{u}\|_2 \|\mathbf{v}\|_2} = \frac{\sum_{i=1}^{n} u_i v_i}{\sqrt{\sum_{i=1}^{n} u_i^2} \sqrt{\sum_{i=1}^{n} v_i^2}}$$

Scores range from `0.0` (orthogonal/no shared terms) to `1.0` (identical term distribution).

### 4. Confidence Thresholding
To prevent the chatbot from returning incorrect answers to unrelated or out-of-domain questions, a similarity threshold (default `0.20`) is applied:
- **Score $\ge 0.20$**: Chatbot returns the corresponding answer and matched FAQ.
- **Score $< 0.20$**: Chatbot returns a fallback message:
  > *"Sorry, I couldn't find a relevant FAQ. Please rephrase or contact support."*

---

## 📊 Benchmark & Evaluation Results

Below is a benchmark evaluation of queries tested against the system:

| Query | Closest Matched FAQ | Similarity Score | Status | Chatbot Action |
| :--- | :--- | :---: | :---: | :--- |
| `"How do I reset my account password?"` | How do I reset or recover my account password? | **0.91** | Valid Match | Returns password reset steps |
| `"I forgot my password, what should I do?"` | How do I reset or recover my account password? | **0.51** | Valid Match | Returns password reset steps |
| `"Where do I get help?"` | How can I contact customer support or get help? | **0.53** | Valid Match | Returns contact methods & hours |
| `"Can I stop an order?"` | Can I cancel or stop my order? | **0.80** | Valid Match | Returns order cancellation policy |
| `"How can I track my package?"` | How do I track my order shipment or package? | **0.78** | Valid Match | Returns tracking link instructions |
| `"What payment cards are accepted?"` | What payment methods and cards do you accept? | **0.73** | Valid Match | Returns Visa, PayPal, Apple Pay, etc. |
| `"What is the weather today in Tokyo?"` | N/A | **0.00** | Out of Domain | Falls back gracefully |
| `"Recipe for homemade pizza"` | N/A | **0.00** | Out of Domain | Falls back gracefully |
| `""` (Empty query) | N/A | **0.00** | Edge Case | Prompts for valid input |
| `"!@#$%^&*()???"` | N/A | **0.00** | Edge Case | Falls back gracefully |

---

## ⚡ Strengths & Limitations

### Strengths
- **Fast and Lightweight**: Sub-millisecond inference time without requiring GPUs or large model downloads.
- **Deterministic & Controllable**: Responses are directly tied to verified FAQs, eliminating hallucinations.
- **Adjustable Sensitivity**: The similarity threshold can be tuned dynamically to favor precision or recall.

### Limitations & Improvements
- **Lexical Overlap Dependency**: Standard TF-IDF matches words based on shared tokens. Synonyms not present in the vocabulary (e.g., *"halt"* for *"cancel"*) may yield lower scores unless the knowledge base is enriched with synonyms.
- **Future Enhancements**: Integrating semantic dense vector embeddings (e.g., Sentence-Transformers `all-MiniLM-L6-v2`) or token lemmatization (spaCy/NLTK) to capture deep semantic intent.

---

## 🚀 Getting Started

### 1. Installation
Clone or navigate to the project directory and install the requirements:
```bash
pip install -r requirements.txt
```
*(Or install scikit-learn directly: `pip install scikit-learn`)*

### 2. Run the Command-Line Interface (CLI)
```bash
python chatbot.py
```
**Example CLI Session:**
```text
============================================================
Welcome to the FAQ Customer Support Chatbot!
Type your question below, or type 'quit' / 'exit' to end the session.
============================================================

You: I forgot my password, what should I do?
Bot: To reset your password, click on 'Forgot Password' on the login screen, enter your registered email address, and follow the password reset link sent to your inbox.
   [Matched FAQ: "How do I reset or recover my account password?" | Similarity: 0.51]

You: Where do I get help?
Bot: You can reach our customer support team 24/7 via email at support@example.com, via live chat on our website, or by calling our toll-free line at 1-800-555-0199.
   [Matched FAQ: "How can I contact customer support or get help?" | Similarity: 0.53]

You: What is the weather in London?
Bot: Sorry, I couldn't find a relevant FAQ. Please rephrase or contact support.

You: quit
Bot: Goodbye! Have a great day!
```

### 3. Run the Web Interface
You can run either the standalone web interface or the Streamlit app:

#### Option A: Standalone Browser Interface (Zero Extra Dependencies)
```bash
python web_app.py
```
- Automatically opens your default web browser at `http://localhost:8501`.
- Features real-time similarity score displays, adjustable threshold slider, and sample question buttons.

#### Option B: Streamlit Web Interface
```bash
streamlit run app.py
```

### 4. Run Automated Unit Tests
To verify all test cases, paraphrased queries, and edge cases:
```bash
python test_chatbot.py
```
Output:
```text
.........
----------------------------------------------------------------------
Ran 9 tests in 0.009s

OK
```
