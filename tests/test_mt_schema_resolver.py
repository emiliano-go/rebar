import unittest

from bfcl_mt_agent import Method
from organ.mt_schema_resolver import (
    extract_named_args, plan_turn, resolve_value, select_method,
)
from organ.mt_values import Value


def _method(name, description, params, required=()):
    return Method({
        "name": name,
        "description": description,
        "parameters": {
            "type": "object",
            "properties": params,
            "required": list(required),
        },
        "response": {"type": "object", "properties": {}},
    })


class _Agent:
    def __init__(self, catalogue, entries):
        self.catalogue = catalogue
        self.values = type("V", (), {"entries": list(entries)})()
        self.calls = []


class SchemaResolverTest(unittest.TestCase):
    def setUp(self):
        self.get_tweet = _method(
            "get_tweet", "Retrieve a specific tweet.",
            {"tweet_id": {"type": "integer"}}, ("tweet_id",))
        self.get_tweet.response = {
            "type": "object",
            "properties": {
                "id": {"type": "integer",
                       "description": "ID of the retrieved tweet."},
                "username": {"type": "string"},
            },
        }
        self.comment = _method(
            "comment", "Comment on a tweet for the authenticated user.",
            {"tweet_id": {"type": "integer",
                          "description": "ID of the tweet to comment on."},
             "comment_content": {"type": "string",
                                 "description": "Content of the comment."}},
            ("tweet_id", "comment_content"))
        self.get_comments = _method(
            "get_tweet_comments",
            "Retrieve all comments for a specific tweet.",
            {"tweet_id": {"type": "integer",
                          "description": "ID of the tweet to retrieve comments for."}},
            ("tweet_id",))
        self.comment.response = {
            "type": "object", "properties": {"comment_status": {"type": "string"}}}
        self.get_comments.response = {
            "type": "object", "properties": {"comments": {"type": "array"}}}
        self.catalogue = {
            "get_tweet": self.get_tweet,
            "comment": self.comment,
            "get_tweet_comments": self.get_comments,
        }

    def test_selector_picks_description_match(self):
        got = select_method(
            "Do: retrieve all comments for a specific tweet. Use tweet_id=2.",
            self.catalogue)
        self.assertIsNotNone(got)
        self.assertEqual(got.name, "get_tweet_comments")

    def test_named_args_preserve_param_values(self):
        args = extract_named_args(
            "Use password='value', username='Carol'.", _method(
                "authenticate_twitter", "Authenticate.",
                {"username": {"type": "string"},
                 "password": {"type": "string"}},
                ("username", "password")))
        self.assertEqual(args, {"username": "Carol", "password": "value"})

    def test_named_args_parse_lists(self):
        method = _method("post_tweet", "Post a tweet.", {
            "content": {"type": "string"},
            "tags": {"type": "array", "items": {"type": "string"}},
            "mentions": {"type": "array", "items": {"type": "string"}},
        }, ("content",))
        args = extract_named_args(
            "Use content='hello', tags=['draft'], mentions=['bob'].", method)
        self.assertEqual(args["tags"], ["draft"])
        self.assertEqual(args["mentions"], ["bob"])

    def test_state_resolves_exact_and_entity_gated_id_alias(self):
        agent = _Agent(self.catalogue, [
            Value(kind="username", value="David", producer="get_tweet",
                  field="username", turn=1, seq=1, source="call"),
            Value(kind="id", value=2, producer="get_tweet", field="id",
                  turn=1, seq=2, source="call"),
        ])
        self.assertEqual(resolve_value(agent, self.comment, "tweet_id"), 2)
        self.assertEqual(resolve_value(agent, self.comment, "comment_content"),
                         None)

    def test_plan_fills_chain_argument_from_state(self):
        agent = _Agent(self.catalogue, [
            Value(kind="id", value=2, producer="get_tweet", field="id",
                  turn=1, seq=1, source="call"),
        ])
        calls = plan_turn(
            agent, "Do: retrieve all comments for a specific tweet.")
        self.assertIsNotNone(calls)
        self.assertEqual(calls[0].name, "get_tweet_comments")
        self.assertEqual(calls[0].args, {"tweet_id": 2})


if __name__ == "__main__":
    unittest.main()
