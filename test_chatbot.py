import unittest
from chatbot import FAQBot, get_answer

class TestFAQChatbot(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bot = FAQBot(threshold=0.2)

    def test_exact_match(self):
        """Exact question should produce high similarity (>0.9) and correct answer."""
        query = "Can I cancel or stop my order?"
        response = self.bot.get_response(query)
        self.assertTrue(response["is_match"])
        self.assertGreater(response["score"], 0.9)
        self.assertIn("cancel your order within 30 minutes", response["answer"])

    def test_paraphrased_password_query(self):
        """Paraphrased password query should match password reset FAQ."""
        query = "I forgot my password, what should I do?"
        response = self.bot.get_response(query)
        self.assertTrue(response["is_match"])
        self.assertGreater(response["score"], 0.2)
        self.assertEqual(response["matched_question"], "How do I reset or recover my account password?")
        self.assertIn("Forgot Password", response["answer"])

    def test_paraphrased_support_query(self):
        """'Where do I get help?' should match support FAQ."""
        query = "Where do I get help?"
        response = self.bot.get_response(query)
        self.assertTrue(response["is_match"])
        self.assertGreater(response["score"], 0.2)
        self.assertEqual(response["matched_question"], "How can I contact customer support or get help?")
        self.assertIn("support@example.com", response["answer"])

    def test_paraphrased_stop_order_query(self):
        """'Can I stop an order?' should match cancel order FAQ."""
        query = "Can I stop an order?"
        response = self.bot.get_response(query)
        self.assertTrue(response["is_match"])
        self.assertGreater(response["score"], 0.2)
        self.assertEqual(response["matched_question"], "Can I cancel or stop my order?")

    def test_out_of_domain_query(self):
        """Irrelevant query should trigger fallback response."""
        query = "What is the recipe for homemade pepperoni pizza?"
        response = self.bot.get_response(query)
        self.assertFalse(response["is_match"])
        self.assertLess(response["score"], 0.2)
        self.assertIn("couldn't find a relevant FAQ", response["answer"])

    def test_empty_query(self):
        """Empty or whitespace query should prompt the user gracefully."""
        response_empty = self.bot.get_response("")
        response_spaces = self.bot.get_response("   ")
        self.assertFalse(response_empty["is_match"])
        self.assertFalse(response_spaces["is_match"])
        self.assertEqual(response_empty["answer"], "Please enter a valid question.")
        self.assertEqual(response_spaces["answer"], "Please enter a valid question.")

    def test_special_characters(self):
        """Special characters without valid words should not crash."""
        response = self.bot.get_response("!@#$%^&*()???")
        self.assertFalse(response["is_match"])
        self.assertIn("couldn't find a relevant FAQ", response["answer"])

    def test_threshold_sensitivity(self):
        """Adjusting threshold should filter marginal matches."""
        query = "I need some help"
        # At standard threshold 0.2, it matches
        res_standard = self.bot.get_response(query, threshold=0.2)
        self.assertTrue(res_standard["is_match"])
        
        # When threshold is set strictly higher than match score, it should fallback
        strict_threshold = res_standard["score"] + 0.1
        res_strict = self.bot.get_response(query, threshold=strict_threshold)
        self.assertFalse(res_strict["is_match"])

    def test_module_level_get_answer(self):
        """Module get_answer helper should return answer text."""
        ans = get_answer("Can I cancel or stop my order?")
        self.assertIsInstance(ans, str)
        self.assertIn("cancel your order within 30 minutes", ans)


if __name__ == "__main__":
    unittest.main()
