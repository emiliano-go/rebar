import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "bench"))
from mt_conversation_examples import run_examples


def test_sample_mt_conversations():
    run_examples()
