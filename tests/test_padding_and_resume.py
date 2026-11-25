"""Offline checks with a tiny T5; no downloaded model or training corpus needed."""
import contextlib
import copy
import io
import os
from pathlib import Path
import runpy
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd
import torch
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transformers import PreTrainedTokenizerFast, T5Config, T5ForConditionalGeneration, Trainer

from _learn import create_optimizer
from kana2kanji.learn import LMDataCollator, _do_trainer


ROOT = Path(__file__).resolve().parents[1]


def tokenizer():
    backend = Tokenizer(models.WordLevel(
        {"<pad>": 0, "</s>": 1, "<unk>": 2, "よ": 3, "み": 4, "漢": 5, "字": 6},
        unk_token="<unk>",
    ))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    backend.post_processor = processors.TemplateProcessing(
        single="$A </s>", special_tokens=[("</s>", 1)],
    )
    return PreTrainedTokenizerFast(
        tokenizer_object=backend, pad_token="<pad>", eos_token="</s>", unk_token="<unk>",
        model_input_names=["input_ids", "attention_mask"],
    )


def tiny_model():
    return T5ForConditionalGeneration(T5Config(
        vocab_size=7, d_model=16, d_kv=4, d_ff=32, num_layers=1,
        num_decoder_layers=1, num_heads=2, dropout_rate=0,
        pad_token_id=0, eos_token_id=1, decoder_start_token_id=0,
    ))


class PaddingAndResumeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_padding_is_ignored_but_eos_and_real_tokens_are_kept(self):
        tok = tokenizer()
        for side, expected in (("right", [[5, 1, -100], [6, 5, 1]]),
                               ("left", [[-100, 5, 1], [6, 5, 1]])):
            with self.subTest(side=side):
                tok.padding_side = side
                batch = LMDataCollator(tok)([
                    {"input_ids": "よ", "label": "漢"},
                    {"input_ids": ["み", " よ"], "label": ["字", " 漢"]},
                ])
                self.assertEqual(batch["labels"].tolist(), expected)
                self.assertEqual(batch["attention_mask"].sum().item(), 5)
                self.assertFalse((batch["input_ids"] == -100).any())
        # A real token with the PAD ID is different from inserted padding.
        batch = LMDataCollator(tok)([{"input_ids": "よ", "label": "<pad> 漢"}])
        self.assertEqual(batch["labels"].tolist(), [[0, 5, 1]])

    def test_t5_loss_has_no_gradient_at_padding_but_trains_eos(self):
        batch = LMDataCollator(tokenizer())([
            {"input_ids": "よ", "label": "漢"},
            {"input_ids": "み よ", "label": "字 漢"},
        ])
        output = tiny_model()(**batch)
        output.logits.retain_grad()
        output.loss.backward()
        self.assertTrue(torch.isfinite(output.loss))
        self.assertEqual(output.logits.grad[0, 2].abs().sum().item(), 0)
        self.assertGreater(output.logits.grad[0, 1].abs().sum().item(), 0)

    def test_shards_restore_accelerate_forward_even_after_failure(self):
        from accelerate.utils.operations import convert_outputs_to_fp32

        model = tiny_model()
        collator = LMDataCollator(tokenizer())
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "data.pkl"
            pd.DataFrame({"input": ["よ"], "target": ["漢"]}).to_pickle(path)
            with patch("kana2kanji.learn.Trainer") as trainer:
                def install_wrapper():
                    model._original_forward = model.forward
                    model.forward = convert_outputs_to_fp32(model.forward)

                trainer.return_value.train.side_effect = install_wrapper
                trainer.return_value.evaluate.side_effect = install_wrapper
                with contextlib.redirect_stdout(io.StringIO()):
                    for i in range(400):
                        _do_trainer(path, model, collator, 1, working_dir=folder,
                                    train_args=(1e-5, (None, None), 1, 0) if i % 2 else None)
                        self.assertNotIn("forward", vars(model))
                        self.assertNotIn("_original_forward", vars(model))

                    previous = model.forward
                    model.forward = model._original_forward = previous

                    def fail():
                        install_wrapper()
                        raise RuntimeError("interrupted")

                    trainer.return_value.evaluate.side_effect = fail
                    with self.assertRaisesRegex(RuntimeError, "interrupted"):
                        _do_trainer(path, model, collator, 1, working_dir=folder)
                    self.assertIs(model.forward, previous)
                    self.assertIs(model._original_forward, previous)

    def test_resume_legacy_epoch_and_split_checkpoints(self):
        for partial in (False, True):
            with self.subTest(partial=partial), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                tok = tokenizer()
                torch.manual_seed(70)
                model = tiny_model()
                optimizer = create_optimizer(model, lr=1e-5, weight_decay=0.1)
                # Produce an old-format checkpoint using the old, unmasked loss.
                batch = tok(["よ", "み よ"], padding=True, return_tensors="pt")
                batch["labels"] = tok(["漢", "字 漢"], padding=True, return_tensors="pt").input_ids
                model(**batch).loss.backward()
                optimizer.step()
                legacy_state = copy.deepcopy(optimizer.state_dict())
                legacy_weight = model.shared.weight.detach().clone()
                series = root / "case_16_-5(0.95)_ep"
                old = Path(str(series) + ("1_s1" if partial else "1"))
                model.save_pretrained(old)
                torch.save(legacy_state, old / "optimizer.pt")
                if partial:
                    torch.save(torch.Generator().manual_seed(70).get_state(), old / "rng.pt")
                for i, source in enumerate(("よ", "み"), 1):
                    pd.DataFrame({"input": [source, source], "target": ["漢", "字 漢"]}).to_pickle(root / f"train_{i}.pkl")
                pd.DataFrame({"input": ["よ", "み"], "target": ["漢", "字 漢"]}).to_pickle(root / "val.pkl")
                seen, restored = [], []

                class RecordingTrainer(Trainer):
                    def __init__(self, *args, **kwargs):
                        if "train_dataset" in kwargs:
                            seen.extend(kwargs["train_dataset"].inputs)
                        super().__init__(*args, **kwargs)

                def restore_optimizer(**kwargs):
                    loaded = create_optimizer(**kwargs)
                    restored.append(copy.deepcopy(loaded.state_dict()))
                    return loaded

                def load_model(model_id, **kwargs):
                    return T5ForConditionalGeneration.from_pretrained(model_id), tok

                epoch = 1 if partial else 2
                argv = [str(ROOT / "kana2kanji/learn.py"), "case", str(epoch), "2", "1e-5",
                        "--train_df", str(root / "train"), "--test_df", str(root / "val"),
                        "--working_dir", str(root), "--checkpoint_batch_size", "16",
                        "--random_seed", "70", "--lr_decay_ratio", "0.95", "--group_by_length"]
                with patch("sys.argv", argv), patch("kana2kanji._model.load_model", load_model), \
                        patch("_learn.create_optimizer", restore_optimizer), \
                        patch("transformers.Trainer", RecordingTrainer), \
                        patch.dict(os.environ, {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}), \
                        contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    runpy.run_path(str(ROOT / "kana2kanji/learn.py"), run_name="__main__")
                # Seed 70 orders train_2 before train_1 in epoch 1.
                self.assertCountEqual(seen, ["よ", "よ"] if partial else ["よ", "よ", "み", "み"])
                self.assertEqual(len(restored), 1)
                for key, state in legacy_state["state"].items():
                    for name, value in state.items():
                        torch.testing.assert_close(restored[0]["state"][key][name], value)
                final = Path(str(series) + str(epoch))
                resumed = T5ForConditionalGeneration.from_pretrained(final)
                self.assertTrue(all(torch.isfinite(p).all() for p in resumed.parameters()))
                self.assertFalse(torch.equal(resumed.shared.weight, legacy_weight))
                saved_optimizer = torch.load(final / "optimizer.pt", weights_only=True)
                self.assertEqual(next(iter(saved_optimizer["state"].values()))["step"].item(), 2 if partial else 3)
                self.assertAlmostEqual(saved_optimizer["param_groups"][0]["lr"], 1e-5 * (0.95 ** (epoch - 1)))
                self.assertIn(f"Epoch {epoch} (grand):", (root / "loss.txt").read_text())


if __name__ == "__main__":
    unittest.main()
