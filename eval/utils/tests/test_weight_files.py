import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model_size_report import local_weight_bytes, local_weight_files, safetensors_layer_bytes


class WeightFileTests(unittest.TestCase):
    def test_hf_index_excludes_duplicate_native_format(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tensor = {'model.layers.0.self_attn.q_proj.weight': torch.ones(2, 2)}
            save_file(tensor, root / 'model-00001-of-00001.safetensors')
            save_file(tensor, root / 'consolidated.safetensors')
            index = root / 'model.safetensors.index.json'
            index.write_text(json.dumps({'weight_map': {key: 'model-00001-of-00001.safetensors' for key in tensor}}))
            self.assertEqual(local_weight_files(root), [root / 'model-00001-of-00001.safetensors'])
            self.assertEqual(local_weight_bytes(root), (root / 'model-00001-of-00001.safetensors').stat().st_size)
            self.assertEqual(safetensors_layer_bytes(root), {0: 16})
            index.unlink()
            self.assertEqual(safetensors_layer_bytes(root), {0: 32})

    def test_missing_indexed_shard_is_not_silently_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': {'weight': 'missing.safetensors'}}))
            with self.assertRaises(FileNotFoundError):
                local_weight_bytes(root)


if __name__ == '__main__':
    unittest.main()
