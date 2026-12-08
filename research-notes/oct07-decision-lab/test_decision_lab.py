from fractions import Fraction as F
import unittest

from decision_lab import counterexamples, query_value


class DecisionValueTests(unittest.TestCase):
    def test_irrelevant_entropy_and_destructive_probe_counterexamples(self):
        result = counterexamples()["value_counterexample"]
        self.assertEqual(result["decisive_query_value"], "2/25")
        self.assertEqual(result["irrelevant_query_value"], "-1/50")
        self.assertEqual(result["destructive_decisive_query_value"], "-21/50")

    def test_unobservable_hypotheses_have_no_information_value(self):
        prior = [F(1, 2), F(1, 2)]
        u = [[F(1), F(0)], [F(0), F(1)]]
        channel = [[F(1)], [F(1)]]
        after = [[list(row)] for row in u]
        self.assertEqual(query_value(prior, u, channel, after), 0)
        self.assertEqual(query_value(prior, u, channel, after, F(1, 10)), F(-1, 10))

    def test_perfect_goal_query_does_not_reward_unsupported_model_claims(self):
        prior = [F(1, 2), F(1, 2)]
        u = [[F(1), F(0)], [F(0), F(1)]]
        channel = [[F(1), F(0)], [F(0), F(1)]]
        after = [[list(row), list(row)] for row in u]
        self.assertEqual(query_value(prior, u, channel, after), F(1, 2))
        with self.assertRaises(ValueError):
            query_value([F(1), F(1)], u, channel, after)
        with self.assertRaises(ValueError):
            query_value(prior, u, [[F(0), F(0)], [F(0), F(1)]], after)


if __name__ == "__main__":
    unittest.main()
