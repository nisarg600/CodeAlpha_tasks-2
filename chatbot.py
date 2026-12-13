"""
FAQ Customer Support Chatbot Engine & CLI.

Author: Nisarg Pawar
Uses text normalization, TF-IDF vectorization (unigrams + bigrams),
char-level typo fallback, and Cosine Similarity to match user queries
against a categorized FAQ knowledge base.
"""

from __future__ import annotations

__author__ = "Nisarg Pawar"

import argparse
import json
import logging
import os
import re
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Ensure UTF-8 output on Windows terminal
if sys.platform == "win32" and hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

try:
    import colorama

    colorama.just_fix_windows_console()
except Exception:
    pass

logger = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FAQ_FILE = os.path.join(BASE_DIR, "faqs.json")

DEFAULT_THRESHOLD = 0.20
DEFAULT_SUGGESTION_THRESHOLD = 0.08
TYPO_CHAR_THRESHOLD = 0.48
FALLBACK_MESSAGE = (
    "Sorry, I couldn't find a relevant FAQ. Please rephrase your question or contact support."
)

CONTRACTIONS: Dict[str, str] = {
    "can't": "cannot",
    "won't": "will not",
    "don't": "do not",
    "doesn't": "does not",
    "didn't": "did not",
    "isn't": "is not",
    "aren't": "are not",
    "wasn't": "was not",
    "weren't": "were not",
    "haven't": "have not",
    "hasn't": "has not",
    "hadn't": "had not",
    "couldn't": "could not",
    "wouldn't": "would not",
    "shouldn't": "should not",
    "i'm": "i am",
    "i've": "i have",
    "i'll": "i will",
    "i'd": "i would",
    "you're": "you are",
    "you've": "you have",
    "we're": "we are",
    "they're": "they are",
    "it's": "it is",
    "that's": "that is",
    "what's": "what is",
    "where's": "where is",
    "who's": "who is",
    "how's": "how is",
}

LEMMA_MAP: Dict[str, str] = {
    "cancelling": "cancel",
    "canceling": "cancel",
    "cancelled": "cancel",
    "canceled": "cancel",
    "cancellation": "cancel",
    "orders": "order",
    "ordered": "order",
    "ordering": "order",
    "packages": "package",
    "parcels": "parcel",
    "shipments": "shipment",
    "shipping": "ship",
    "shipped": "ship",
    "ships": "ship",
    "delivering": "deliver",
    "delivered": "deliver",
    "delivery": "deliver",
    "tracking": "track",
    "tracked": "track",
    "tracks": "track",
    "returning": "return",
    "returned": "return",
    "returns": "return",
    "refunding": "refund",
    "refunded": "refund",
    "refunds": "refund",
    "exchanging": "exchange",
    "exchanged": "exchange",
    "exchanges": "exchange",
    "paying": "pay",
    "paid": "pay",
    "pays": "pay",
    "payments": "payment",
    "passwords": "password",
    "accounts": "account",
    "emails": "email",
    "cards": "card",
    "items": "item",
    "products": "product",
    "vouchers": "voucher",
    "coupons": "coupon",
    "discounts": "discount",
    "promos": "promo",
    "hours": "hour",
    "countries": "country",
    "charges": "charge",
    "rates": "rate",
    "fees": "fee",
    "prices": "price",
    "updating": "update",
    "updated": "update",
    "changing": "change",
    "changed": "change",
    "modifying": "modify",
    "modified": "modify",
    "resetting": "reset",
    "recovering": "recover",
    "deleting": "delete",
    "deleted": "delete",
    "deactivating": "deactivate",
    "closing": "close",
    "closed": "close",
    "receiving": "receive",
    "received": "receive",
    "damaged": "damage",
    "broken": "damage",
    "missing": "miss",
    "unsubscribing": "unsubscribe",
    "unsubscribed": "unsubscribe",
    "questions": "question",
}

_CONTRACTION_RE = re.compile(
    r"\b(" + "|".join(re.escape(k) for k in CONTRACTIONS) + r")\b"
)


def preprocess_text(text: str) -> str:
    """
    Normalize input text for TF-IDF matching:
    - Lowercase and standardize apostrophes
    - Expand common English contractions
    - Strip punctuation while preserving alphanumeric tokens
    - Normalize common domain inflections and simple plurals
    """
    if not text:
        return ""

    normalized = text.lower().replace("’", "'").strip()
    normalized = _CONTRACTION_RE.sub(lambda m: CONTRACTIONS[m.group(0)], normalized)
    normalized = re.sub(r"[^a-z0-9\s]", " ", normalized)

    tokens: List[str] = []
    for tok in normalized.split():
        if tok in LEMMA_MAP:
            tokens.append(LEMMA_MAP[tok])
        elif len(tok) > 4 and tok.endswith("s") and not tok.endswith(("ss", "is", "us")):
            tokens.append(tok[:-1])
        else:
            tokens.append(tok)

    return " ".join(tokens)


def load_faqs(filepath: str = FAQ_FILE) -> List[Dict[str, Any]]:
    """Load and validate FAQ dataset from a JSON file."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"FAQ file not found at: {filepath}")

    with open(filepath, "r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, list) or not data:
        raise ValueError("FAQ JSON must be a non-empty list of FAQ objects.")

    validated: List[Dict[str, Any]] = []
    for idx, item in enumerate(data, start=1):
        if not isinstance(item, dict) or "question" not in item or "answer" not in item:
            raise ValueError(f"FAQ entry #{idx} must be a dict with 'question' and 'answer'.")
        entry = dict(item)
        entry.setdefault("id", f"FAQ-{idx:03d}")
        entry.setdefault("category", "General")
        entry.setdefault("variations", [])
        entry.setdefault("keywords", [])
        validated.append(entry)

    return validated


def classify_confidence(score: float, threshold: float) -> str:
    """Map a similarity score to a human-readable confidence label."""
    if score < threshold:
        return "None"
    if score >= 0.65:
        return "High"
    if score >= 0.38:
        return "Medium"
    return "Low"


class FAQBot:
    """FAQ Chatbot using TF-IDF vectorization and Cosine Similarity."""

    def __init__(
        self,
        faqs: Optional[List[Dict[str, Any]]] = None,
        threshold: float = DEFAULT_THRESHOLD,
        suggestion_threshold: float = DEFAULT_SUGGESTION_THRESHOLD,
    ) -> None:
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be between 0.0 and 1.0")

        self.threshold = float(threshold)
        self.suggestion_threshold = float(suggestion_threshold)
        self.faqs = faqs if faqs is not None else load_faqs()
        self.questions = [faq["question"] for faq in self.faqs]

        # Build one combined document per FAQ so IDF weights reflect topic rarity fairly
        topic_docs: List[str] = []
        utterance_texts: List[str] = []
        self._utterance_to_faq: List[int] = []
        self._canonical_texts: List[str] = []

        for faq_idx, faq in enumerate(self.faqs):
            variations = faq.get("variations") or []
            keywords = faq.get("keywords") or []

            combined_raw = " ".join(
                [faq["question"], *variations, *keywords]
            )
            combined_clean = preprocess_text(combined_raw)
            topic_docs.append(combined_clean)

            # Index canonical question, each variation, and the combined topic document
            candidates = [faq["question"], *variations, combined_raw]
            self._canonical_texts.append(preprocess_text(faq["question"]))
            for text in candidates:
                cleaned = preprocess_text(text)
                if cleaned:
                    utterance_texts.append(cleaned)
                    self._utterance_to_faq.append(faq_idx)

        # Primary word n-gram vectorizer
        self.vectorizer = TfidfVectorizer(
            lowercase=False,
            stop_words="english",
            ngram_range=(1, 2),
            sublinear_tf=True,
            token_pattern=r"(?u)\b[a-z0-9]{2,}\b",
        )
        self.vectorizer.fit(topic_docs)
        self.faq_vectors = self.vectorizer.transform(utterance_texts)

        # Secondary character n-gram vectorizer for minor typo resilience
        self.char_vectorizer = TfidfVectorizer(
            lowercase=False,
            analyzer="char_wb",
            ngram_range=(3, 5),
            sublinear_tf=True,
        )
        self.char_vectorizer.fit(topic_docs)
        self.char_faq_vectors = self.char_vectorizer.transform(utterance_texts)

        logger.debug(
            "Initialized FAQBot with %d FAQs (%d indexed utterances).",
            len(self.faqs),
            len(utterance_texts),
        )

    def get_categories(self) -> List[str]:
        """Return sorted unique FAQ categories preserving natural grouping."""
        seen: List[str] = []
        for faq in self.faqs:
            cat = faq.get("category", "General")
            if cat not in seen:
                seen.append(cat)
        return seen

    def list_faqs(self, category: Optional[str] = None) -> List[Dict[str, Any]]:
        """List FAQs, optionally filtered by category (case-insensitive)."""
        if not category:
            return list(self.faqs)
        cat_lower = category.strip().lower()
        return [
            faq
            for faq in self.faqs
            if faq.get("category", "General").lower() == cat_lower
        ]

    def _rank_faqs(self, clean_question: str) -> List[Tuple[int, float]]:
        """Compute max similarity score per FAQ and return descending ranked list."""
        user_vector = self.vectorizer.transform([clean_question])
        word_scores = cosine_similarity(user_vector, self.faq_vectors)[0]

        best_per_faq: Dict[int, float] = {}
        for utt_idx, score in enumerate(word_scores):
            faq_idx = self._utterance_to_faq[utt_idx]
            s = float(score)
            if faq_idx not in best_per_faq or s > best_per_faq[faq_idx]:
                best_per_faq[faq_idx] = s

        top_word_score = max(best_per_faq.values(), default=0.0)

        # Typo fallback: only engage if word overlap is weak AND char n-gram match is strong
        if top_word_score < self.threshold and len(clean_question) >= 5:
            char_vec = self.char_vectorizer.transform([clean_question])
            char_scores = cosine_similarity(char_vec, self.char_faq_vectors)[0]
            for utt_idx, c_score in enumerate(char_scores):
                cs = float(c_score)
                if cs >= TYPO_CHAR_THRESHOLD:
                    faq_idx = self._utterance_to_faq[utt_idx]
                    # Scale conservatively so exact word matches remain higher
                    scaled = min(0.95, cs * 0.75)
                    if scaled > best_per_faq.get(faq_idx, 0.0):
                        best_per_faq[faq_idx] = scaled

        ranked = sorted(best_per_faq.items(), key=lambda item: item[1], reverse=True)
        return ranked

    def get_response(
        self,
        user_question: str,
        threshold: Optional[float] = None,
        top_k: int = 3,
    ) -> Dict[str, Any]:
        """
        Find the closest FAQ question using cosine similarity.

        Returns a structured dictionary with answer, metadata, confidence,
        top_matches, suggestions, and latency_ms.
        """
        start_time = time.perf_counter()
        active_threshold = self.threshold if threshold is None else float(threshold)
        raw_question = (user_question or "").strip()

        if not raw_question:
            return {
                "query": raw_question,
                "answer": "Please enter a valid question.",
                "matched_id": None,
                "matched_question": None,
                "category": None,
                "score": 0.0,
                "confidence": "None",
                "is_match": False,
                "top_matches": [],
                "suggestions": [],
                "latency_ms": round((time.perf_counter() - start_time) * 1000, 2),
            }

        clean_question = preprocess_text(raw_question)
        if not clean_question:
            return {
                "query": raw_question,
                "answer": FALLBACK_MESSAGE,
                "matched_id": None,
                "matched_question": None,
                "category": None,
                "score": 0.0,
                "confidence": "None",
                "is_match": False,
                "top_matches": [],
                "suggestions": [],
                "latency_ms": round((time.perf_counter() - start_time) * 1000, 2),
            }

        ranked = self._rank_faqs(clean_question)
        top_matches = [
            {
                "id": self.faqs[idx]["id"],
                "category": self.faqs[idx]["category"],
                "question": self.faqs[idx]["question"],
                "answer": self.faqs[idx]["answer"],
                "score": round(score, 4),
            }
            for idx, score in ranked[: max(1, top_k)]
            if score > 0.0
        ]

        best_idx, best_score = ranked[0]
        best_faq = self.faqs[best_idx]
        is_match = best_score >= active_threshold
        confidence = classify_confidence(best_score, active_threshold)

        suggestions = [
            m
            for m in top_matches
            if m["score"] >= self.suggestion_threshold
        ]

        latency_ms = round((time.perf_counter() - start_time) * 1000, 2)

        if not is_match:
            return {
                "query": raw_question,
                "answer": FALLBACK_MESSAGE,
                "matched_id": best_faq["id"] if best_score > 0 else None,
                "matched_question": best_faq["question"] if best_score > 0 else None,
                "category": best_faq["category"] if best_score > 0 else None,
                "score": best_score,
                "confidence": confidence,
                "is_match": False,
                "top_matches": top_matches,
                "suggestions": suggestions,
                "latency_ms": latency_ms,
            }

        return {
            "query": raw_question,
            "answer": best_faq["answer"],
            "matched_id": best_faq["id"],
            "matched_question": best_faq["question"],
            "category": best_faq["category"],
            "score": best_score,
            "confidence": confidence,
            "is_match": True,
            "top_matches": top_matches,
            "suggestions": [],
            "latency_ms": latency_ms,
        }

    def get_answer(
        self, user_question: str, threshold: Optional[float] = None
    ) -> str:
        """Return only the answer string for a user question."""
        return self.get_response(user_question, threshold=threshold)["answer"]


# Global default instance for backwards compatibility
bot = FAQBot()


def get_answer(user_question: str, threshold: Optional[float] = None) -> str:
    """Module-level function compatible with the assignment specification."""
    return bot.get_answer(user_question, threshold=threshold)


class _Colors:
    """ANSI color helper that degrades cleanly when disabled."""

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled and sys.stdout.isatty()

    def wrap(self, text: str, code: str) -> str:
        if not self.enabled:
            return text
        return f"\033[{code}m{text}\033[0m"

    def cyan(self, text: str) -> str:
        return self.wrap(text, "36")

    def green(self, text: str) -> str:
        return self.wrap(text, "32")

    def yellow(self, text: str) -> str:
        return self.wrap(text, "33")

    def red(self, text: str) -> str:
        return self.wrap(text, "31")

    def dim(self, text: str) -> str:
        return self.wrap(text, "90")

    def bold(self, text: str) -> str:
        return self.wrap(text, "1")


def _print_cli_help(c: _Colors) -> None:
    print(c.bold("\nAvailable Commands:"))
    print(f"  {c.cyan('/help')}                Show this command reference")
    print(f"  {c.cyan('/categories')}          List all FAQ categories")
    print(f"  {c.cyan('/list [category]')}     Browse saved FAQs (optionally filtered)")
    print(f"  {c.cyan('/threshold <0.0-1.0>')} Adjust matching confidence threshold")
    print(f"  {c.cyan('/stats')}               Show current session analytics")
    print(f"  {c.cyan('/clear')}               Clear the terminal screen")
    print(f"  {c.cyan('quit / exit')}          Exit the chatbot\n")


def run_benchmark(active_bot: FAQBot) -> int:
    """Run a deterministic benchmark suite and print an evaluation report."""
    benchmark_cases = [
        ("How do I reset my password?", True, "FAQ-001"),
        ("I forgot my password, what should I do?", True, "FAQ-001"),
        ("Where do I get help?", True, "FAQ-006"),
        ("Can I stop an order?", True, "FAQ-009"),
        ("How can I track my package?", True, "FAQ-010"),
        ("What payment cards are accepted?", True, "FAQ-021"),
        ("My item arrived broken", True, "FAQ-020"),
        ("How long for a refund?", True, "FAQ-018"),
        ("Can I passwrod reset?", True, "FAQ-001"),
        ("What is the weather today in Tokyo?", False, None),
        ("Recipe for homemade pepperoni pizza", False, None),
        ("Who won the 2022 World Cup?", False, None),
    ]

    passed = 0
    total_ms = 0.0
    print("=" * 84)
    print(f"{'Query':<40} | {'Expect':<6} | {'Got':<6} | {'Score':<5} | {'ID':<7} | {'Result'}")
    print("-" * 84)

    for query, expect_match, expect_id in benchmark_cases:
        res = active_bot.get_response(query)
        total_ms += res["latency_ms"]
        ok = (res["is_match"] == expect_match) and (
            not expect_match or res["matched_id"] == expect_id
        )
        if ok:
            passed += 1
        status = "PASS" if ok else "FAIL"
        got_id = res["matched_id"] if res["is_match"] else "-"
        q_short = (query[:37] + "...") if len(query) > 40 else query
        print(
            f"{q_short:<40} | {str(expect_match):<6} | {str(res['is_match']):<6} | "
            f"{res['score']:<5.2f} | {str(got_id):<7} | {status}"
        )

    print("=" * 84)
    avg_ms = total_ms / len(benchmark_cases)
    print(
        f"Summary: {passed}/{len(benchmark_cases)} passed "
        f"({(passed / len(benchmark_cases)) * 100:.1f}%) | Avg latency: {avg_ms:.2f} ms"
    )
    return 0 if passed == len(benchmark_cases) else 1


def start_chat_loop(
    active_bot: Optional[FAQBot] = None,
    use_color: bool = True,
) -> None:
    """Run an interactive CLI chat loop with slash commands and session stats."""
    active_bot = active_bot or bot
    c = _Colors(enabled=use_color)

    queries_asked = 0
    matched_count = 0
    score_sum = 0.0

    print(c.bold("=" * 64))
    print(c.cyan("  FAQ Customer Support Assistant (TF-IDF + Cosine Similarity)"))
    print(c.dim("  Developed by Nisarg Pawar | CodeAlpha Project 2"))
    print(c.dim(f"  Loaded {len(active_bot.faqs)} FAQs across {len(active_bot.get_categories())} categories | Threshold: {active_bot.threshold:.2f}"))
    print(c.dim("  Type a question, '/help' for commands, or 'quit' to exit."))
    print(c.bold("=" * 64))

    while True:
        try:
            user_input = input(c.bold("\nYou: ")).strip()
        except (KeyboardInterrupt, EOFError):
            print("\nBot: Goodbye!")
            break

        if not user_input:
            continue

        lowered = user_input.lower()
        if lowered in {"quit", "exit", "q"}:
            if queries_asked > 0:
                rate = (matched_count / queries_asked) * 100
                print(
                    c.dim(
                        f"\nSession summary: {queries_asked} queries, "
                        f"{matched_count} matched ({rate:.0f}%)."
                    )
                )
            print(c.green("Bot: Goodbye! Have a great day!"))
            break

        if user_input.startswith("/"):
            parts = user_input.split(maxsplit=1)
            cmd = parts[0].lower()
            arg = parts[1].strip() if len(parts) > 1 else ""

            if cmd == "/help":
                _print_cli_help(c)
            elif cmd == "/categories":
                print(c.bold("\nFAQ Categories:"))
                for cat in active_bot.get_categories():
                    count = len(active_bot.list_faqs(cat))
                    print(f"  - {cat} ({count} FAQs)")
            elif cmd in {"/list", "/faqs"}:
                items = active_bot.list_faqs(arg if arg else None)
                if not items:
                    print(c.yellow(f"No FAQs found for category '{arg}'."))
                else:
                    print(c.bold(f"\nShowing {len(items)} FAQ(s):"))
                    for item in items:
                        print(f"  [{c.cyan(item['id'])}] ({item['category']}) {item['question']}")
            elif cmd == "/threshold":
                try:
                    val = float(arg)
                    if not 0.0 <= val <= 1.0:
                        raise ValueError
                    active_bot.threshold = val
                    print(c.green(f"Threshold updated to {val:.2f}."))
                except ValueError:
                    print(c.red("Usage: /threshold <value between 0.0 and 1.0>"))
            elif cmd == "/stats":
                avg = (score_sum / queries_asked) if queries_asked else 0.0
                rate = (matched_count / queries_asked) * 100 if queries_asked else 0.0
                print(c.bold("\nSession Statistics:"))
                print(f"  Queries asked : {queries_asked}")
                print(f"  Matched       : {matched_count} ({rate:.1f}%)")
                print(f"  Avg similarity: {avg:.2f}")
                print(f"  Threshold     : {active_bot.threshold:.2f}")
            elif cmd == "/clear":
                os.system("cls" if os.name == "nt" else "clear")
            else:
                print(c.yellow(f"Unknown command '{cmd}'. Type /help for options."))
            continue

        result = active_bot.get_response(user_input)
        queries_asked += 1
        score_sum += result["score"]

        if result["is_match"]:
            matched_count += 1
            print(f"{c.green('Bot:')} {result['answer']}")
            print(
                c.dim(
                    f"     [{result['matched_id']} | {result['category']} | "
                    f"Matched: \"{result['matched_question']}\" | "
                    f"Score: {result['score']:.2f} ({result['confidence']}) | "
                    f"{result['latency_ms']} ms]"
                )
            )
        else:
            print(f"{c.yellow('Bot:')} {result['answer']}")
            if result["suggestions"]:
                print(c.dim("     Did you mean one of these?"))
                for sug in result["suggestions"]:
                    print(c.dim(f"       - {sug['question']} (score: {sug['score']:.2f})"))


def main() -> int:
    parser = argparse.ArgumentParser(
        description="FAQ Customer Support Chatbot (TF-IDF + Cosine Similarity)"
    )
    parser.add_argument(
        "-q", "--query", type=str, help="Ask a single question and exit."
    )
    parser.add_argument(
        "-t",
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help=f"Cosine similarity threshold (default: {DEFAULT_THRESHOLD}).",
    )
    parser.add_argument(
        "--faqs",
        type=str,
        default=FAQ_FILE,
        help="Path to custom faqs.json file.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output response as JSON (used with --query).",
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Run built-in benchmark evaluation and exit.",
    )
    parser.add_argument(
        "--no-color",
        action="store_true",
        help="Disable ANSI terminal colors.",
    )
    args = parser.parse_args()

    active_bot = (
        bot
        if args.faqs == FAQ_FILE and args.threshold == DEFAULT_THRESHOLD
        else FAQBot(faqs=load_faqs(args.faqs), threshold=args.threshold)
    )

    if args.benchmark:
        return run_benchmark(active_bot)

    if args.query is not None:
        res = active_bot.get_response(args.query)
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            print(res["answer"])
            if res["is_match"]:
                print(
                    f"[{res['matched_id']} | {res['category']} | "
                    f"Score: {res['score']:.2f} ({res['confidence']})]"
                )
        return 0

    start_chat_loop(active_bot=active_bot, use_color=not args.no_color)
    return 0


if __name__ == "__main__":
    sys.exit(main())
