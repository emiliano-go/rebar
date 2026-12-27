import unittest

from training.generalization_split import (
    eval_ngram_overlap,
    audit_rows,
    load_manifest,
    query_ngrams,
    validate_manifest,
)


class GeneralizationSplitTest(unittest.TestCase):
    def test_manifest_valid_and_frozen(self):
        manifest = load_manifest()
        self.assertEqual(validate_manifest(manifest), [])
        self.assertFalse(manifest["benchmark_probe"]["tuning_allowed"])
        self.assertFalse(manifest["benchmark_probe"]["generation_allowed"])
        self.assertTrue(manifest["schema_docs"]["held_out_domains"])

    def test_train_and_eval_rows_are_strictly_separated(self):
        manifest = load_manifest()
        train_row = {
            "source": "synthetic-schema-open:math_api:single",
            "domain": "math_api", "template_family": "polite",
            "state_pattern": "anaphora", "query": "square root of nine",
            "functions": [{"name": "logarithm"}]}
        ok = audit_rows([train_row], manifest, "train")
        self.assertTrue(ok["ok"])
        bad = dict(train_row, domain="posting_api")
        audit = audit_rows([bad], manifest, "train")
        self.assertFalse(audit["ok"])
        self.assertEqual(audit["domain_violations"], 1)

    def test_ngram_and_tool_leakage_helpers(self):
        train = [{"query": "please create a new file called notes"}]
        eval_rows = [{"query": "please create a new file called notes"}]
        self.assertGreater(eval_ngram_overlap(train, eval_rows, n=3), 0)
        self.assertEqual(query_ngrams("", 5), set())


if __name__ == "__main__":
    unittest.main()
