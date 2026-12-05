"""Check frozen-prefix equivalence, actual updates, isolation, and configuration."""

from copy import deepcopy
import importlib.util
from pathlib import Path
import tempfile
import unittest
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
            text = template.read_text().replace('"train_heads.toml"', '"'+str(root / 'configs/train_heads.toml')+'"')
            for old, new in [('epochs = 10', 'epochs = 0'), ('target_novel_prior = 0.5', 'target_novel_prior = 1.0'), ('frozen_metrics.json', 'metrics.json')]:
                config.write_text(text.replace(old, new))
                with self.assertRaises(ValueError):
                    load_config(config)


@unittest.skipUnless(ML_AVAILABLE, "Install ml dependencies")
class LastBlockTests(unittest.TestCase):
    def make_model(self):
        import torch
        from transformers import CLIPVisionConfig, CLIPVisionModelWithProjection
        torch.manual_seed(7)
        return CLIPVisionModelWithProjection(CLIPVisionConfig(hidden_size=16, intermediate_size=32,
            num_hidden_layers=2, num_attention_heads=2, image_size=8, patch_size=4, projection_dim=8,
            attention_dropout=0.0, attn_implementation="eager"))

    def test_cached_prefix_matches_full_forward_and_only_last_block_updates(self):
        import torch
        from torch.nn import functional as F
        from nndl.finetuning import configure_last_block, prefix_tokens, last_block_features
        model = self.make_model()
        configure_last_block(model)
        original = deepcopy(model.state_dict())
        pixels = torch.randn(3, 3, 8, 8)
        with torch.no_grad():
            tokens = prefix_tokens(model, pixels)
            expected = F.normalize(model(pixels).image_embeds, dim=1)
        actual = last_block_features(model, tokens)
        self.assertTrue(torch.allclose(actual, expected, atol=1e-6))
        self.assertTrue(all('encoder.layers.1.' in n for n, p in model.named_parameters() if p.requires_grad))
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.001)
        actual[:, 0].sum().backward()
        optimizer.step()
        changed = [n for n, p in model.state_dict().items() if not torch.equal(p, original[n])]
        self.assertTrue(changed)
        self.assertTrue(all('encoder.layers.1.' in n for n in changed))
        with torch.no_grad():
            self.assertTrue(torch.equal(tokens, prefix_tokens(model, pixels)))

    def test_training_retains_best_checkpoint_including_epoch_zero(self):
        import torch
        from nndl.finetuning import configure_last_block, prefix_tokens, fit, probabilities
        model = self.make_model()
        configure_last_block(model)
        heads = torch.nn.ModuleDict({level: torch.nn.Linear(8, 2) for level in ['superclass', 'subclass']})
        with torch.no_grad():
            tokens = prefix_tokens(model, torch.randn(4, 3, 8, 8))
        rows = [{'target_superclass_index': str(i % 2), 'target_subclass_index': str(i % 2)} for i in range(4)]
        settings = dict(epochs=2, patience=2, batch_size=2, encoder_learning_rate=0.001, head_learning_rate=0.001, weight_decay=0.001)
        history, epoch = fit(model, heads, tokens, rows, tokens, rows,
            {k: ['0', '1'] for k in heads}, {'superclass': '3', 'subclass': '87'}, settings,
            dict(seed=42, superclass_loss_weight=1.0, subclass_loss_weight=1.0), torch.device('cpu'))
        self.assertEqual(epoch, min(history, key=lambda r: r['known_calibration_loss'])['epoch'])
        output = probabilities(model, heads, tokens, torch.device('cpu'), 2)
        self.assertTrue(all(torch.allclose(v.sum(1), torch.ones(4)) for v in output.values()))

    def test_full_offline_run_saves_reloadable_encoder_and_rejects_overwrite(self):
        import hashlib
        import json
        import torch
        from PIL import Image
        from transformers import CLIPImageProcessor
        from nndl.finetuning import run, sha
        from test_training import make_groups, write_csv
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            images = base / 'images'
            images.mkdir()
            groups, _ = make_groups()
            count = 0
            for rows in groups.values():
                for row in rows:
                    count += 1
                    Image.new('RGB', (8, 8), (count*20, count*10, 100)).save(images / row['path'])
                    row['sha256'] = hashlib.sha256((images / row['path']).read_bytes()).hexdigest()
            audit = [dict(r, width='8', height='8') for rows in groups.values() for r in rows]
            write_csv(base / 'audit.csv', audit)
            for key, rows in groups.items():
                write_csv(base / f'{key}.csv', rows)
            feature_text = (root / 'configs/features.toml').read_text()
            for old, new in [('"../artifacts/audit/manifest.csv"', '"audit.csv"'), ('"../data/raw/train_images"', '"images"')]:
                feature_text = feature_text.replace(old, new)
            (base / 'features.toml').write_text(feature_text)
            baseline_text = (root / 'configs/train_heads.toml').read_text()
            for key in groups:
                baseline_text = baseline_text.replace(f'"../data/splits/subclass_seed42/{key}.csv"', f'"{key}.csv"')
            baseline_text = baseline_text.replace('"../artifacts/runs/clip_frozen_seed42"', '"frozen"').replace('device = "auto"', 'device = "cpu"')
            baseline_path = base / 'train_heads.toml'
            baseline_path.write_text(baseline_text)
            _, _, _, config, features = load_config(root / 'configs/finetune_clip.toml')
            # Minimal verified baseline artifact, without downloading any weights.
            frozen = base / 'frozen'
            frozen.mkdir()
            orders = {'superclass': ['0', '1'], 'subclass': ['10', '20']}
            heads = torch.nn.ModuleDict({level: torch.nn.Linear(8, 2) for level in orders})
            torch.save(dict(state_dict=heads.state_dict(), label_order=orders, feature_dimension=8), frozen / 'heads.pt')
            (frozen / 'run_metadata.json').write_text(json.dumps(dict(
                protocol='frozen_linear_heads_subclass_novelty', config_sha256=sha(baseline_path),
                input_sha256={k: sha(base / f'{k}.csv') for k in groups} | {'features_config': sha(base / 'features.toml')},
                feature_identity=dict(model=features.model_name, revision=features.revision, manifest_sha256=sha(base / 'audit.csv')))))
            fine_path = base / 'fine.toml'
            fine_path.write_text((root / 'configs/finetune_clip.toml').read_text().replace('"../artifacts/runs/clip_last_block_seed42"', '"fine"').replace('epochs = 10', 'epochs = 1'))
            model = self.make_model()
            processor = CLIPImageProcessor(size={'shortest_edge': 8}, crop_size={'height': 8, 'width': 8})
            with patch('transformers.CLIPVisionModelWithProjection.from_pretrained', return_value=model), patch('transformers.CLIPImageProcessor.from_pretrained', return_value=processor):
                report = run(fine_path)
            self.assertEqual(report['subclass']['overall']['count'], 3)
            saved = torch.load(base / 'fine/heads.pt', weights_only=True)
            reloaded = self.make_model()
            reloaded.load_state_dict(saved['encoder_state_dict'])
            self.assertEqual(saved['label_order'], orders)
            self.assertEqual(json.loads((base / 'fine/metrics.json').read_text()), report)
            with self.assertRaisesRegex(ValueError, 'already exists'):
                run(fine_path)

    def test_epoch_zero_restores_original_weights_when_validation_does_not_improve(self):
        import torch
        from nndl.finetuning import configure_last_block, prefix_tokens, fit, cpu_state
        model = self.make_model()
        configure_last_block(model)
        heads = torch.nn.ModuleDict({level: torch.nn.Linear(8, 2) for level in ['superclass', 'subclass']})
        original_model, original_heads = cpu_state(model), cpu_state(heads)
        with torch.no_grad():
            tokens = prefix_tokens(model, torch.randn(2, 3, 8, 8))
        rows = [{'target_superclass_index': str(i), 'target_subclass_index': str(i)} for i in range(2)]
        fixed = {level: torch.tensor([[0.8, 0.2], [0.2, 0.8]]) for level in heads}
        with patch('nndl.finetuning.probabilities', return_value=fixed):
            _, epoch = fit(model, heads, tokens, rows, tokens, rows,
                {k: ['0', '1'] for k in heads}, {'superclass': '3', 'subclass': '87'},
                dict(epochs=2, patience=1, batch_size=2, encoder_learning_rate=0.01, head_learning_rate=0.01, weight_decay=0.001),
                dict(seed=42, superclass_loss_weight=1.0, subclass_loss_weight=1.0), torch.device('cpu'))
        self.assertEqual(epoch, 0)
        self.assertTrue(all(torch.equal(v, original_model[k]) for k, v in model.state_dict().items()))
        self.assertTrue(all(torch.equal(v, original_heads[k]) for k, v in heads.state_dict().items()))


if __name__ == '__main__':
    unittest.main()
