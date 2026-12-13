"""Comprehensive unit and integration test suite for the FAQ Chatbot."""

import json
import threading
import unittest
import urllib.error
import urllib.request

from chatbot import FAQBot, get_answer, load_faqs, preprocess_text
from web_app import FAQRequestHandler, ReusableThreadingHTTPServer


class TestPreprocessing(unittest.TestCase):
    def test_contraction_and_inflection_normalization(self):
        self.assertEqual(preprocess_text("I can't track my orders!"), "i cannot track my order")
        self.assertEqual(preprocess_text("Cancelling my damaged items"), "cancel my damage item")
        self.assertEqual(preprocess_text("2FA security"), "2fa security")


class TestFAQKnowledgeBase(unittest.TestCase):
    def test_faqs_schema_and_uniqueness(self):
        faqs = load_faqs()
        self.assertGreaterEqual(len(faqs), 20)
        ids = [f["id"] for f in faqs]
        self.assertEqual(len(ids), len(set(ids)), "FAQ IDs must be unique")
        for faq in faqs:
            self.assertTrue(faq["question"].strip())
            self.assertTrue(faq["answer"].strip())
            self.assertTrue(faq["category"].strip())


class TestFAQChatbot(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bot = FAQBot(threshold=0.20)

    def test_exact_match(self):
        response = self.bot.get_response("Can I cancel my order?")
        self.assertTrue(response["is_match"])
        self.assertGreater(response["score"], 0.90)
        self.assertEqual(response["matched_id"], "FAQ-009")
        self.assertEqual(response["confidence"], "High")
        self.assertIn("30 minutes", response["answer"])

    def test_paraphrased_password_query(self):
        response = self.bot.get_response("I forgot my password, what should I do?")
        self.assertTrue(response["is_match"])
        self.assertEqual(response["matched_id"], "FAQ-001")
        self.assertEqual(response["matched_question"], "How do I reset my password?")
        self.assertIn("Forgot Password", response["answer"])

    def test_paraphrased_support_query(self):
        response = self.bot.get_response("Where do I get help?")
        self.assertTrue(response["is_match"])
        self.assertEqual(response["matched_id"], "FAQ-006")
        self.assertIn("support@example.com", response["answer"])

    def test_paraphrased_stop_order_query(self):
        response = self.bot.get_response("Can I stop an order?")
        self.assertTrue(response["is_match"])
        self.assertEqual(response["matched_id"], "FAQ-009")

    def test_inflection_and_contraction_query(self):
        response = self.bot.get_response("My package hasn't arrived and I'm cancelling")
        self.assertTrue(response["is_match"])

    def test_minor_typo_resilience(self):
        response = self.bot.get_response("Can I passwrod reset?")
        self.assertTrue(response["is_match"])
        self.assertEqual(response["matched_id"], "FAQ-001")

    def test_out_of_domain_query(self):
        for query in [
            "What is the recipe for homemade pepperoni pizza?",
            "What is the weather today in Tokyo?",
            "Who won the 2022 World Cup?",
        ]:
            response = self.bot.get_response(query)
            self.assertFalse(response["is_match"], f"Unexpected match for: {query}")
            self.assertLess(response["score"], 0.20)
            self.assertEqual(response["confidence"], "None")
            self.assertIn("couldn't find a relevant FAQ", response["answer"])

    def test_empty_and_whitespace_queries(self):
        for q in ["", "   ", "\t\n"]:
            res = self.bot.get_response(q)
            self.assertFalse(res["is_match"])
            self.assertEqual(res["answer"], "Please enter a valid question.")

    def test_special_characters_only(self):
        response = self.bot.get_response("!@#$%^&*()???")
        self.assertFalse(response["is_match"])
        self.assertEqual(response["score"], 0.0)
        self.assertIn("couldn't find a relevant FAQ", response["answer"])

    def test_threshold_sensitivity_and_suggestions(self):
        query = "What payment cards are accepted?"
        res_standard = self.bot.get_response(query, threshold=0.20)
        self.assertTrue(res_standard["is_match"])

        res_strict = self.bot.get_response(query, threshold=0.95)
        self.assertFalse(res_strict["is_match"])
        self.assertGreater(len(res_strict["suggestions"]), 0)

    def test_categories_and_filtering(self):
        cats = self.bot.get_categories()
        self.assertIn("Account & Security", cats)
        filtered = self.bot.list_faqs("Account & Security")
        self.assertGreaterEqual(len(filtered), 3)
        self.assertTrue(all(f["category"] == "Account & Security" for f in filtered))

    def test_module_level_get_answer(self):
        ans = get_answer("Can I cancel my order?")
        self.assertIsInstance(ans, str)
        self.assertIn("30 minutes", ans)


class TestWebAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ReusableThreadingHTTPServer(("127.0.0.1", 0), FAQRequestHandler)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.base_url = f"http://127.0.0.1:{cls.port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def test_health_and_faqs_endpoints(self):
        with urllib.request.urlopen(f"{self.base_url}/api/health") as resp:
            self.assertEqual(resp.status, 200)
            data = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(data["status"], "ok")
            self.assertEqual(data["author"], "Nisarg Pawar")
            self.assertGreaterEqual(data["faq_count"], 20)

        with urllib.request.urlopen(f"{self.base_url}/api/faqs") as resp:
            self.assertEqual(resp.status, 200)
            data = json.loads(resp.read().decode("utf-8"))
            self.assertIn("faqs", data)
            self.assertIn("categories", data)

    def test_chat_and_feedback_endpoints(self):
        payload = json.dumps({"question": "Where do I get help?", "threshold": 0.2}).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req) as resp:
            self.assertEqual(resp.status, 200)
            data = json.loads(resp.read().decode("utf-8"))
            self.assertTrue(data["is_match"])
            self.assertEqual(data["matched_id"], "FAQ-006")

        fb_payload = json.dumps({"query": "Where do I get help?", "matched_id": "FAQ-006", "helpful": True}).encode("utf-8")
        fb_req = urllib.request.Request(
            f"{self.base_url}/api/feedback",
            data=fb_payload,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(fb_req) as resp:
            self.assertEqual(resp.status, 200)
            fb_data = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(fb_data["status"], "recorded")

    def test_root_serves_html(self):
        with urllib.request.urlopen(f"{self.base_url}/") as resp:
            self.assertEqual(resp.status, 200)
            html = resp.read().decode("utf-8")
            self.assertIn("Customer Support FAQ Chatbot", html)

    def test_invalid_chat_payload_returns_400(self):
        req = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=b"{invalid json",
            headers={"Content-Type": "application/json"},
        )
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(req)
        self.assertEqual(ctx.exception.code, 400)
        ctx.exception.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
