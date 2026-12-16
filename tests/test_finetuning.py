"""Check frozen-prefix equivalence, actual updates, isolation, and configuration."""

import importlib.util
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from nndl.finetuning import load_config

ML_AVAILABLE = all(importlib.util.find_spec(n) for n in ["torch", "transformers", "numpy"])


class ConfigurationTests(unittest.TestCase):
    def test_default_and_invalid_settings(self):
        root = Path(__file__).resolve().parents[1]
        template = root / "configs/finetune_clip.toml"
        paths, settings, names, base, features = load_config(template)
        self.assertEqual(settings["target_novel_prior"], 0.5)
        self.assertNotEqual(paths["output_directory"], base.paths["output_directory"])
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "config.toml"
            text = template.read_text().replace(
                '"train_heads.toml"', '"' + str(root / "configs/train_heads.toml") + '"'
            )
            for old, new in [
                ("epochs = 10", "epochs = 0"),
                ("target_novel_prior = 0.5", "target_novel_prior = 1.0"),
                ("frozen_metrics.json", "metrics.json"),
            ]:
                config.write_text(text.replace(old, new))
                with self.assertRaises(ValueError):
                    load_config(config)
            config.write_text(text + '\n[selection]\ncriterion = "evaluation_accuracy"\n')
            with self.assertRaisesRegex(ValueError, "selection.criterion"):
                load_config(config)

    def test_selection_prioritizes_balance_and_breaks_ties_by_known_loss(self):
        from nndl.finetuning import selection_key

        better_loss = dict(known_calibration_loss=0.1, balanced_accuracy=0.6)
        better_balance = dict(known_calibration_loss=0.2, balanced_accuracy=0.8)
        self.assertLess(
            selection_key(better_balance, "balanced_accuracy"),
            selection_key(better_loss, "balanced_accuracy"),
        )
        self.assertLess(selection_key(better_loss, "known_loss"), selection_key(better_balance, "known_loss"))
        self.assertLess(
            selection_key(dict(known_calibration_loss=0.1, balanced_accuracy=0.8), "balanced_accuracy"),
            selection_key(better_balance, "balanced_accuracy"),
        )


@unittest.skipUnless(ML_AVAILABLE, "Install ml dependencies")
class LastBlockTests(unittest.TestCase):
    def make_model(self):
        import torch
        from transformers import CLIPVisionConfig, CLIPVisionModelWithProjection

        torch.manual_seed(7)
        return CLIPVisionModelWithProjection(
            CLIPVisionConfig(
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=2,
                num_attention_heads=2,
                image_size=8,
                patch_size=4,
                projection_dim=8,
                attention_dropout=0.0,
                attn_implementation="eager",
            )
        )

    def test_cached_prefix_matches_full_forward_and_only_last_block_updates(self):
        import torch
        from torch.nn import functional as F

        from nndl.finetuning import configure_last_block, last_block_features, prefix_tokens

        model = self.make_model()
        configure_last_block(model)
        original = deepcopy(model.state_dict())
        pixels = torch.randn(3, 3, 8, 8)
        with torch.no_grad():
            tokens = prefix_tokens(model, pixels)
            expected = F.normalize(model(pixels).image_embeds, dim=1)
        actual = last_block_features(model, tokens)
        self.assertTrue(torch.allclose(actual, expected, atol=1e-6))
        self.assertTrue(all("encoder.layers.1." in n for n, p in model.named_parameters() if p.requires_grad))
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.001)
        actual[:, 0].sum().backward()
        optimizer.step()
        changed = [n for n, p in model.state_dict().items() if not torch.equal(p, original[n])]
        self.assertTrue(changed)
        self.assertTrue(all("encoder.layers.1." in n for n in changed))
        with torch.no_grad():
            self.assertTrue(torch.equal(tokens, prefix_tokens(model, pixels)))

    @unittest.skipUnless(importlib.util.find_spec("torchvision"), "Install Torchvision")
    def test_resnet_prefix_matches_frozen_features_and_freezes_bn_statistics(self) -> None:
        import torch
        from torch.nn import functional as F
        from torchvision.models import ResNet18_Weights, resnet18
        from torchvision.models.feature_extraction import create_feature_extractor

        from nndl.finetuning import cpu_state, load_resnet_encoder

        torch.manual_seed(7)
        config_path = Path(__file__).resolve().parents[1] / "configs/finetune_resnet18_balanced.toml"
        *_, features = load_config(config_path)
        model = resnet18(weights=None)
        processor = ResNet18_Weights.IMAGENET1K_V1.transforms()
        with patch("nndl.finetuning.load_resnet18_checkpoint", return_value=(model, processor, {})):
            encoder = load_resnet_encoder(features, torch.device("cpu"))

        pixels = torch.randn(2, 3, 32, 32)
        frozen = create_feature_extractor(model, return_nodes={"flatten": "embedding"}).eval()
        with torch.no_grad():
            expected = F.normalize(frozen(pixels)["embedding"], dim=1)
            activations = encoder.prefix(pixels)
        self.assertTrue(torch.allclose(encoder.embed(activations), expected, atol=1e-6))

        before = cpu_state(encoder.model)
        heads = torch.nn.ModuleDict({level: torch.nn.Linear(512, 2) for level in ("superclass", "subclass")})
        old_heads = cpu_state(heads)
        optimizer = torch.optim.SGD([*encoder.block.parameters(), *heads.parameters()], lr=0.01)
        encoder.block.train(encoder.train_block_mode)
        embeddings = encoder.embed(activations)
        targets = torch.tensor([0, 1])
        loss = F.cross_entropy(heads["superclass"](embeddings), targets) + F.cross_entropy(
            heads["subclass"](embeddings), targets
        )
        loss.backward()
        optimizer.step()
        changed = {
            name
            for name, tensor in encoder.model.state_dict().items()
            if not torch.equal(before[name], tensor)
        }
        parameter_names = {name for name, tensor in encoder.model.named_parameters() if tensor.requires_grad}
        # No prefix weights or BatchNorm buffers should have changed.
        self.assertTrue(changed)
        self.assertTrue(changed <= parameter_names)
        self.assertTrue(all(name.startswith("layer4.1.") for name in parameter_names))
        self.assertTrue(
            all(not torch.equal(old_heads[name], tensor) for name, tensor in heads.state_dict().items())
        )

    def test_training_retains_best_checkpoint_including_epoch_zero(self):
        import torch

        from nndl.finetuning import configure_last_block, fit, prefix_tokens, probabilities

        model = self.make_model()
        configure_last_block(model)
        heads = torch.nn.ModuleDict({level: torch.nn.Linear(8, 2) for level in ["superclass", "subclass"]})
        with torch.no_grad():
            tokens = prefix_tokens(model, torch.randn(4, 3, 8, 8))
        rows = [
            {"target_superclass_index": str(i % 2), "target_subclass_index": str(i % 2)} for i in range(4)
        ]
        settings = dict(
            epochs=2,
            patience=2,
            batch_size=2,
            encoder_learning_rate=0.001,
            head_learning_rate=0.001,
            weight_decay=0.001,
        )
        history, epoch = fit(
            model,
            heads,
            tokens,
            rows,
            tokens,
            rows,
            {k: ["0", "1"] for k in heads},
            {"superclass": "3", "subclass": "87"},
            settings,
            dict(seed=42, superclass_loss_weight=1.0, subclass_loss_weight=1.0),
            torch.device("cpu"),
        )
        self.assertEqual(epoch, min(history, key=lambda r: r["known_calibration_loss"])["epoch"])
        output = probabilities(model, heads, tokens, torch.device("cpu"), 2)
        self.assertTrue(all(torch.allclose(v.sum(1), torch.ones(4)) for v in output.values()))

    def test_full_offline_run_saves_reloadable_encoder_and_rejects_overwrite(self):
        import hashlib
        import json

        import torch
        from PIL import Image
        from test_training import make_groups, write_csv
        from transformers import CLIPImageProcessor

        from nndl.finetuning import run, sha

        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            images = base / "images"
            images.mkdir()
            groups, _ = make_groups()
            count = 0
            for rows in groups.values():
                for row in rows:
                    count += 1
                    Image.new("RGB", (8, 8), (count * 20, count * 10, 100)).save(images / row["path"])
                    row["sha256"] = hashlib.sha256((images / row["path"]).read_bytes()).hexdigest()
            audit = [dict(r, width="8", height="8") for rows in groups.values() for r in rows]
            write_csv(base / "audit.csv", audit)
            for key, rows in groups.items():
                write_csv(base / f"{key}.csv", rows)
            feature_text = (root / "configs/features.toml").read_text()
            for old, new in [
                ('"../artifacts/audit/manifest.csv"', '"audit.csv"'),
                ('"../data/raw/train_images"', '"images"'),
            ]:
                feature_text = feature_text.replace(old, new)
            (base / "features.toml").write_text(feature_text)
            baseline_text = (root / "configs/train_heads.toml").read_text()
            for key in groups:
                baseline_text = baseline_text.replace(
                    f'"../data/splits/subclass_seed42/{key}.csv"', f'"{key}.csv"'
                )
            baseline_text = baseline_text.replace(
                '"../artifacts/runs/clip_frozen_seed42"', '"frozen"'
            ).replace('device = "auto"', 'device = "cpu"')
            baseline_path = base / "train_heads.toml"
            baseline_path.write_text(baseline_text)
            _, _, _, config, features = load_config(root / "configs/finetune_clip.toml")
            # Minimal verified baseline artifact, without downloading any weights.
            frozen = base / "frozen"
            frozen.mkdir()
            orders = {"superclass": ["0", "1"], "subclass": ["10", "20"]}
            heads = torch.nn.ModuleDict({level: torch.nn.Linear(8, 2) for level in orders})
            torch.save(
                dict(state_dict=heads.state_dict(), label_order=orders, feature_dimension=8),
                frozen / "heads.pt",
            )
            (frozen / "run_metadata.json").write_text(
                json.dumps(
                    dict(
                        protocol="frozen_linear_heads_subclass_novelty",
                        config_sha256=sha(baseline_path),
                        input_sha256={k: sha(base / f"{k}.csv") for k in groups}
                        | {"features_config": sha(base / "features.toml")},
                        feature_identity=dict(
                            model=features.model_name,
                            revision=features.revision,
                            manifest_sha256=sha(base / "audit.csv"),
                        ),
                    )
                )
            )
            fine_path = base / "fine.toml"
            fine_path.write_text(
                (root / "configs/finetune_clip.toml")
                .read_text()
                .replace('"../artifacts/runs/clip_last_block_seed42"', '"fine"')
                .replace("epochs = 10", "epochs = 1")
            )
            model = self.make_model()
            processor = CLIPImageProcessor(size={"shortest_edge": 8}, crop_size={"height": 8, "width": 8})
            with (
                patch("transformers.CLIPVisionModelWithProjection.from_pretrained", return_value=model),
                patch("transformers.CLIPImageProcessor.from_pretrained", return_value=processor),
            ):
                report = run(fine_path)
            self.assertEqual(report["subclass"]["overall"]["count"], 3)
            saved = torch.load(base / "fine/heads.pt", weights_only=True)
            reloaded = self.make_model()
            reloaded.load_state_dict(saved["encoder_state_dict"])
            self.assertEqual(saved["label_order"], orders)
            self.assertEqual(json.loads((base / "fine/metrics.json").read_text()), report)
            with self.assertRaisesRegex(ValueError, "already exists"):
                run(fine_path)
            balanced_path = base / "balanced.toml"
            balanced_path.write_text(
                fine_path.read_text().replace('"fine"', '"balanced"')
                + '\n[selection]\ncriterion = "balanced_accuracy"\n'
            )
            with (
                patch(
                    "transformers.CLIPVisionModelWithProjection.from_pretrained",
                    return_value=self.make_model(),
                ),
                patch("transformers.CLIPImageProcessor.from_pretrained", return_value=processor),
            ):
                balanced_report = run(balanced_path)
            history = json.loads((base / "balanced/history.json").read_text())
            chosen = torch.load(base / "balanced/heads.pt", weights_only=True)["best_epoch"]
            self.assertEqual(
                chosen,
                min(history, key=lambda r: (-r["balanced_accuracy"], r["known_calibration_loss"]))["epoch"],
            )
            self.assertEqual(balanced_report["subclass"]["novel"]["count"], 1)

            # Real saved views exercise the complete augmented runner without downloads.
            from nndl.augmentation import make_views, view_path
            from nndl.finetuning import training_view_rows

            view_root = base / "views"
            view_root.mkdir()
            indexed = []
            for row in groups["train"]:
                with Image.open(images / row["path"]) as image:
                    views = make_views(image.convert("RGB"), row["path"], 42)
                for variant, view in views.items():
                    relative = view_path(row["path"], variant)
                    destination = view_root / relative
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    view.save(destination)
                    indexed.append(
                        dict(
                            source_path=row["path"],
                            source_sha256=row["sha256"],
                            variant=variant,
                            path=relative,
                            sha256=sha(destination),
                        )
                    )
            write_csv(view_root / "split42.csv", indexed)
            (view_root / "metadata.json").write_text(
                json.dumps(
                    dict(
                        identity=dict(
                            audit_manifest_sha256=sha(base / "audit.csv"),
                            training_manifest_sha256={"split42": sha(base / "train.csv")},
                        ),
                        index_sha256={"split42": sha(view_root / "split42.csv")},
                    )
                )
            )
            (base / "views.toml").write_text(
                feature_text.replace('image_root = "images"', 'image_root = "views"')
                + '\n[augmentation]\nindexes = ["split42"]\n'
            )
            augmented_path = base / "augmented.toml"
            augmented_path.write_text(
                balanced_path.read_text().replace('"balanced"', '"augmented"')
                + '\n[augmentation]\nfeatures_config = "views.toml"\nindex = "split42"\nprobability = 1.0\n'
            )
            with (
                patch(
                    "transformers.CLIPVisionModelWithProjection.from_pretrained",
                    return_value=self.make_model(),
                ),
                patch("transformers.CLIPImageProcessor.from_pretrained", return_value=processor),
            ):
                augmented_report = run(augmented_path)
            meta = json.loads((base / "augmented/run_metadata.json").read_text())
            self.assertEqual(meta["augmentation"]["sampling_seed"], 43)
            self.assertEqual(augmented_report["subclass"]["overall"]["count"], 3)
            _, settings, _, _, raw_config = load_config(augmented_path)
            with self.assertRaisesRegex(ValueError, "training images"):
                training_view_rows(
                    settings["augmentation"], raw_config, base / "train.csv", groups["train"][:1]
                )
            (view_root / indexed[0]["path"]).write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Image changed"):
                training_view_rows(settings["augmentation"], raw_config, base / "train.csv", groups["train"])

    def test_prefix_view_sampling_matches_frozen_head_sampling_and_preserves_originals(self):
        import torch

        from nndl.finetuning import sample_epoch_tokens
        from nndl.training import choose_training_views

        original = torch.arange(8).reshape(4, 2).float()
        variants = torch.arange(100, 124).reshape(4, 3, 2).float()
        rows = [{"path": str(i)} for i in range(12)]
        seen = []

        def encode(selected):
            seen.extend(selected)
            return variants.reshape(12, 2)[[int(r["path"]) for r in selected]]

        actual = sample_epoch_tokens(original, rows, 0.5, torch.Generator().manual_seed(43), encode)
        expected = choose_training_views(original, variants, 0.5, torch.Generator().manual_seed(43))
        self.assertTrue(torch.equal(actual, expected))
        self.assertTrue(torch.equal(original, torch.arange(8).reshape(4, 2).float()))
        self.assertTrue(seen)
        self.assertTrue(
            torch.equal(
                sample_epoch_tokens(original, rows, 0, torch.Generator().manual_seed(43), encode), original
            )
        )

    def test_balanced_validation_scores_known_classification_and_novel_rejection_equally(self):
        import torch

        from nndl.finetuning import balanced_validation_stats

        # Three known examples (two correctly classified) and one rejected novel.
        probs = torch.tensor([[0.99, 0.01], [0.01, 0.99], [0.99, 0.01], [0.50, 0.50]])
        rows = [{"target_subclass_index": label} for label in ["0", "1", "1", "87"]]
        stats = balanced_validation_stats(
            probs, rows, ["0", "1"], "87", dict(steps=200, learning_rate=0.05, weight_decay=0.0001), 0.5
        )
        self.assertAlmostEqual(stats["known_subclass_accuracy"], 2 / 3, places=6)
        self.assertEqual(stats["novel_subclass_detection"], 1)
        self.assertAlmostEqual(stats["balanced_accuracy"], 5 / 6, places=6)
        with self.assertRaisesRegex(ValueError, "both known and novel"):
            balanced_validation_stats(
                probs[:3],
                rows[:3],
                ["0", "1"],
                "87",
                dict(steps=1, learning_rate=0.05, weight_decay=0.0001),
                0.5,
            )

    def test_epoch_zero_restores_original_weights_when_validation_does_not_improve(self):
        import torch

        from nndl.finetuning import configure_last_block, cpu_state, fit, prefix_tokens

        model = self.make_model()
        configure_last_block(model)
        heads = torch.nn.ModuleDict({level: torch.nn.Linear(8, 2) for level in ["superclass", "subclass"]})
        original_model, original_heads = cpu_state(model), cpu_state(heads)
        with torch.no_grad():
            tokens = prefix_tokens(model, torch.randn(2, 3, 8, 8))
        rows = [{"target_superclass_index": str(i), "target_subclass_index": str(i)} for i in range(2)]
        fixed = {level: torch.tensor([[0.8, 0.2], [0.2, 0.8]]) for level in heads}
        with patch("nndl.finetuning.probabilities", return_value=fixed):
            _, epoch = fit(
                model,
                heads,
                tokens,
                rows,
                tokens,
                rows,
                {k: ["0", "1"] for k in heads},
                {"superclass": "3", "subclass": "87"},
                dict(
                    epochs=2,
                    patience=1,
                    batch_size=2,
                    encoder_learning_rate=0.01,
                    head_learning_rate=0.01,
                    weight_decay=0.001,
                ),
                dict(seed=42, superclass_loss_weight=1.0, subclass_loss_weight=1.0),
                torch.device("cpu"),
            )
        self.assertEqual(epoch, 0)
        self.assertTrue(all(torch.equal(v, original_model[k]) for k, v in model.state_dict().items()))
        self.assertTrue(all(torch.equal(v, original_heads[k]) for k, v in heads.state_dict().items()))


if __name__ == "__main__":
    unittest.main()
