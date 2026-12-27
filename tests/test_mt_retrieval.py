import unittest

from organ.mt_retrieval import retrieve_names, retrieve_specs


class RetrievalTests(unittest.TestCase):
    def test_exact_name_ranks_first(self):
        specs = {
            "find": {"name": "find", "description": "Search files.",
                     "parameters": {"properties": {"path": {"type": "string"}}}},
            "send_email": {"name": "send_email", "description": "Send mail.",
                           "parameters": {"properties": {"to": {"type": "string"}}}},
        }
        got = retrieve_names("use find to locate a file", specs, top_k=1)
        self.assertEqual(got, ["find"])

    def test_returns_requested_limit(self):
        specs = {f"tool_{i}": {"name": f"tool_{i}", "description": "x"}
                 for i in range(5)}
        self.assertEqual(len(retrieve_specs("tool 3", specs, top_k=2)), 2)


if __name__ == "__main__":
    unittest.main()
