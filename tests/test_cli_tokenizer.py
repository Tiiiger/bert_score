"""CLI tokenizer selection must agree with the documented Python API."""

import contextlib
import inspect
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

import bert_score
from bert_score_cli.score import main


class TestCLITokenizer(unittest.TestCase):
    def test_flag_selects_tokenizer_for_literal_and_file_inputs(self):
        default = inspect.signature(bert_score.score).parameters["use_fast_tokenizer"].default
        self.assertIs(default, False)
        scores = (torch.tensor([1.0]),) * 3
        with tempfile.TemporaryDirectory() as directory:
            candidate = Path(directory) / "candidate.txt"
            reference = Path(directory) / "reference.txt"
            candidate.write_text("hello world\n", encoding="utf-8")
            reference.write_text("goodbye world\n", encoding="utf-8")

            for ref, cand in [("goodbye world", "hello world"), (str(reference), str(candidate))]:
                for flag in ([], ["--use_fast_tokenizer"]):
                    with self.subTest(inputs=(ref, cand), flag=flag):
                        argv = ["bert-score", "-r", ref, "-c", cand, "--lang", "en"] + flag
                        with patch.object(sys, "argv", argv):
                            with patch("bert_score.score", return_value=(scores, "hash")) as score:
                                with contextlib.redirect_stdout(io.StringIO()):
                                    main()
                        self.assertIs(score.call_args[1]["use_fast_tokenizer"], bool(flag))


if __name__ == "__main__":
    unittest.main()
