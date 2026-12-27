import unittest
from types import SimpleNamespace

from organ.mt_arg_bind import bind_args


def method(props):
    return SimpleNamespace(properties=props)


class ArgBindTests(unittest.TestCase):
    def test_quoted_name_and_default_path(self):
        m = method({
            "path": {"type": "string", "default": ".",
                     "description": "Directory path to start the search."},
            "name": {"type": "string",
                     "description": "The name of the file to find."},
        })
        args = bind_args(m, "Gather files that have 'test' in their name "
                            "from any folder in my current directory.", {})
        self.assertEqual(args.get("path"), ".")
        self.assertEqual(args.get("name"), "test")

    def test_boolean_from_description(self):
        m = method({"a": {"type": "boolean",
                          "description": "Show hidden files and directories."}})
        args = bind_args(m, "Display all files including hidden ones.", {})
        self.assertIs(args.get("a"), True)

    def test_source_and_destination_files(self):
        m = method({
            "source": {"type": "string"},
            "destination": {"type": "string"},
        })
        args = bind_args(m, "Move notes.txt to report.txt.", {})
        self.assertEqual(args.get("source"), "notes.txt")
        self.assertEqual(args.get("destination"), "report.txt")


if __name__ == "__main__":
    unittest.main()
