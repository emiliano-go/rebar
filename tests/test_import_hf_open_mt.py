import unittest

from training.import_hf_open_mt import (
    glaive_to_apigen, hermes_to_apigen, nestful_to_pipeline, normalize_tool,
    seal_to_pipeline, toolace_to_apigen)


class HFOpenImportTest(unittest.TestCase):
    def test_normalize_bare_parameters(self):
        tool = normalize_tool({
            "name": "subtract",
            "description": "subtract two numbers",
            "parameters": {"arg_0": {"type": "int or float"}},
        })
        self.assertEqual(tool["parameters"]["type"], "object")
        self.assertEqual(
            tool["parameters"]["properties"]["arg_0"]["type"], "number")
        self.assertEqual(tool["parameters"]["required"], [])

    def test_normalize_drops_schema_metadata_from_parameters(self):
        tool = normalize_tool({
            "name": "validate_password_strength",
            "description": "validate a password",
            "parameters": {
                "description": "The password to validate",
                "password": {"type": "str"},
            },
        })
        props = tool["parameters"]["properties"]
        self.assertEqual(set(props), {"password"})
        self.assertEqual(props["password"]["type"], "string")

    def test_hermes_calls_interleave_observations(self):
        row = {
            "tools": '[{"type":"function","function":{"name":"a",'
                     '"description":"first","parameters":{"type":"object",'
                     '"properties":{},"required":[]}}},'
                     '{"name":"b","description":"second","parameters":'
                     '{"type":"object","properties":{},"required":[]}}]',
            "conversations": [
                {"from": "human", "value": "do both"},
                {"from": "gpt", "value":
                    '<tool_call>{"name":"a","arguments":{"x":1}}</tool_call>'
                    '<tool_call>{"name":"b","arguments":{"y":2}}</tool_call>'},
                {"from": "tool", "value":
                    '<tool_response>{"name":"a","content":{"ok":1}}</tool_response>'
                    '<tool_response>{"name":"b","content":{"ok":2}}</tool_response>'},
                {"from": "gpt", "value": "done"},
            ],
        }
        out, stats = hermes_to_apigen([row])
        self.assertEqual(stats["calls"], 2)
        self.assertEqual(stats["invalid_calls"], 0)
        conv = out[0]["conversations"]
        self.assertEqual([t["from"] for t in conv],
                         ["human", "function_call", "observation",
                          "function_call", "observation", "gpt"])
        self.assertEqual(conv[2]["value"], '{"ok": 1}')
        self.assertEqual(conv[4]["value"], '{"ok": 2}')

    def test_nestful_dependencies(self):
        row = {
            "input": "compute it",
            "tools": '[{"name":"divide","parameters":{"arg_0":{"type":"int"}}},'
                     '{"name":"add","parameters":{"arg_0":{"type":"int"}}}]',
            "output": '[{"name":"divide","label":"$var_1",'
                      '"arguments":{"arg_0":25,"arg_1":100}},'
                      '{"name":"add","label":"$var_2",'
                      '"arguments":{"arg_0":"$var_1.result$","arg_1":20}}]',
        }
        rows, stats = nestful_to_pipeline([row])
        self.assertEqual(stats["deps"], 1)
        self.assertEqual(rows[0]["plan"],
                         [{"tool": "divide", "deps": []},
                          {"tool": "add", "deps": [0]}])

    def test_glaive_call_and_clarification(self):
        row = {
            "system": 'SYSTEM: You are a helpful assistant. '
                      '{"name":"news","description":"latest news",'
                      '"parameters":{"type":"object","properties":{'
                      '"country":{"type":"string"}},"required":["country"]}}',
            "chat": "USER: What news? <|endoftext|>\n"
                    "ASSISTANT: Which country? <|endoftext|>\n"
                    "USER: France <|endoftext|>\n"
                    "ASSISTANT: <functioncall> "
                    '{"name":"news","arguments":\'{"country":"France"}\'} '
                    "<|endoftext|>\n"
                    'FUNCTION RESPONSE: {"headlines":["x"]} '
                    "<|endoftext|>\n"
                    "ASSISTANT: Here they are <|endoftext|>",
        }
        out, stats = glaive_to_apigen([row])
        self.assertEqual(stats["calls"], 1)
        self.assertEqual(stats["nocall"], 2)
        roles = [t["from"] for t in out[0]["conversations"]]
        self.assertEqual(roles, ["human", "gpt", "human",
                                 "function_call", "observation", "gpt"])

    def test_toolace_parallel_calls_with_names_and_parens(self):
        row = {
            "system": 'You are helpful. Here is a list of functions in '
                      'JSON format that you can invoke:\n'
                      '[{"name":"Ratings","description":"fund rating",'
                      '"parameters":{"type":"object","properties":{'
                      '"symbol":{"type":"string"}},"required":["symbol"]}},'
                      '{"name":"User Feed (Video Posts) V2",'
                      '"description":"videos","parameters":{"type":"object",'
                      '"properties":{"username":{"type":"string"}},'
                      '"required":["username"]}}]. '
                      'Put calls in brackets.',
            "conversations": [
                {"from": "user", "value": "Compare SPY and QQQ, then my feed."},
                {"from": "assistant", "value":
                    '[Ratings(symbol="SPY"), Ratings(symbol="QQQ")]'},
                {"from": "tool", "value":
                    '[{"name":"Ratings","results":{"rating":4.5}},'
                    '{"name":"Ratings","results":{"rating":4.3}}]'},
                {"from": "user", "value": "Now my feed for sunnydays."},
                {"from": "assistant", "value":
                    '[User Feed (Video Posts) V2(username="sunnydays")]'},
                {"from": "tool", "value":
                    '[{"name":"User Feed (Video Posts) V2",'
                    '"results":{"videos":["vid1"]}}]'},
                {"from": "assistant", "value": "Both funds look similar."},
            ],
        }
        out, stats = toolace_to_apigen([row])
        self.assertEqual(stats["calls"], 3)
        self.assertEqual(stats["nocall"], 1)
        conv = out[0]["conversations"]
        self.assertEqual(
            [t["from"] for t in conv],
            ["human", "function_call", "observation",
             "function_call", "observation", "human",
             "function_call", "observation", "gpt"])
        self.assertEqual(
            conv[1]["value"],
            '{"name": "Ratings", "args": {"symbol": "SPY"}}')
        self.assertEqual(
            conv[3]["value"],
            '{"name": "Ratings", "args": {"symbol": "QQQ"}}')
        self.assertEqual(conv[2]["value"], '{"rating": 4.5}')
        self.assertEqual(conv[4]["value"], '{"rating": 4.3}')
        self.assertEqual(
            conv[6]["value"],
            '{"name": "User Feed (Video Posts) V2", '
            '"args": {"username": "sunnydays"}}')

    def test_seal_dependency_plan(self):
        row = {
            "conversations": [
                {"from": "human", "value":
                    "Please choose APIs.\nInput:\n"
                    "api_list = ["
                    "{'api_name':'search','api_description':'search docs',"
                    "'parameters':{'q':{'type':'str'}},'required':['q'],"
                    "'responses':{'hits':{'type':'str'}}},"
                    "{'api_name':'summarize','api_description':'summarize',"
                    "'parameters':{'text':{'type':'str'}},'required':['text'],"
                    "'responses':{'summary':{'type':'str'}}}]"
                    "\ntask_instruction = \"Find docs and summarize.\""
                    "\nOutput:\n"},
                {"from": "gpt", "value":
                    "[{'api':'search','parameters':{'q':'docs'},"
                    "'responses':['API_call_0']},"
                    "{'api':'summarize','parameters':{'text':'API_call_0'},"
                    "'responses':['API_call_1']}]"},
            ],
        }
        rows, stats = seal_to_pipeline([row])
        self.assertEqual(stats["plans"], 1)
        self.assertEqual(stats["deps"], 1)
        self.assertEqual(rows[0]["query"], "Find docs and summarize.")
        self.assertEqual(
            rows[0]["plan"],
            [{"tool": "search", "deps": []},
             {"tool": "summarize", "deps": [0]}])


if __name__ == "__main__":
    unittest.main()
