import json
import os
import sys

# Ensure UTF-8 output on Windows terminal
if sys.platform == "win32" and hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Default path to faqs.json in the current script directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FAQ_FILE = os.path.join(BASE_DIR, "faqs.json")

def load_faqs(filepath=FAQ_FILE):
    """Load FAQ dataset from a JSON file."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"FAQ file not found at: {filepath}")
    with open(filepath, "r", encoding="utf-8") as file:
        return json.load(file)

class FAQBot:
    """FAQ Chatbot using TF-IDF vectorization and Cosine Similarity."""
    def __init__(self, faqs=None, threshold=0.2):
        self.threshold = threshold
        self.faqs = faqs if faqs is not None else load_faqs()
        self.questions = [faq["question"] for faq in self.faqs]
        
        # Initialize TF-IDF Vectorizer
        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words="english"
        )
        # Precompute vectors for all FAQ questions
        self.faq_vectors = self.vectorizer.fit_transform(self.questions)

    def get_response(self, user_question, threshold=None):
        """
        Find the most similar FAQ question using cosine similarity.
        Returns a dictionary containing the answer, matched question, score, and status.
        """
        if threshold is None:
            threshold = self.threshold

        clean_question = user_question.strip()
        if not clean_question:
            return {
                "answer": "Please enter a valid question.",
                "matched_question": None,
                "score": 0.0,
                "is_match": False
            }

        # Vectorize the user's question
        user_vector = self.vectorizer.transform([clean_question])
        scores = cosine_similarity(user_vector, self.faq_vectors)[0]

        best_index = int(scores.argmax())
        best_score = float(scores[best_index])

        if best_score < threshold:
            return {
                "answer": "Sorry, I couldn't find a relevant FAQ. Please rephrase or contact support.",
                "matched_question": self.questions[best_index],
                "score": best_score,
                "is_match": False
            }

        return {
            "answer": self.faqs[best_index]["answer"],
            "matched_question": self.questions[best_index],
            "score": best_score,
            "is_match": True
        }

    def get_answer(self, user_question, threshold=None):
        """Standard helper returning the answer string directly."""
        response = self.get_response(user_question, threshold=threshold)
        return response["answer"]


# Global default instance for convenience
bot = FAQBot()

def get_answer(user_question, threshold=None):
    """Module-level function compatible with the assignment specification."""
    return bot.get_answer(user_question, threshold=threshold)


def start_chat_loop():
    """Run an interactive CLI chat loop."""
    print("=" * 60)
    print("Welcome to the FAQ Customer Support Chatbot!")
    print("Type your question below, or type 'quit' / 'exit' to end the session.")
    print("=" * 60)

    while True:
        try:
            user_question = input("\nYou: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nBot: Goodbye!")
            break

        if user_question.lower() in {"quit", "exit", "q"}:
            print("Bot: Goodbye! Have a great day!")
            break

        if not user_question:
            continue

        result = bot.get_response(user_question)
        print(f"Bot: {result['answer']}")
        if result["is_match"]:
            print(f"   [Matched FAQ: \"{result['matched_question']}\" | Similarity: {result['score']:.2f}]")


if __name__ == "__main__":
    start_chat_loop()
