"""Application entry point for the workspace fixture."""
import json
import os

CONFIG = os.path.join(os.path.dirname(__file__), "..", "data", "config.yaml")


def load_config(path=CONFIG):
    """Read the YAML config (TODO: use a real YAML parser)."""
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def main():
    cfg = load_config()
    print(cfg["service"])


if __name__ == "__main__":
    main()
