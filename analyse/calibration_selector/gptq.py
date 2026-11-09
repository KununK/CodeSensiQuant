from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from safetensors import safe_open

from analyse.selector_training_pipeline.core import Catalog, Key
from analyse.sensitivity_selector.select_aqlm_mixed import tensor_nbytes


def tensor_weight_bytes(directory: str | Path) -> int:
    files = sorted(Path(directory).glob('*.safetensors'))
    if not files:
        raise ValueError(f'No safetensors weights: {directory}')
    total = 0
    seen = set()
    for path in files:
        with safe_open(path, framework='pt', device='cpu') as handle:
            for key in handle.keys():
                if key in seen:
                    raise ValueError(f'Duplicate checkpoint tensor: {key}')
                seen.add(key)
                total += tensor_nbytes(handle, key, path)
    return total


class GPTQCatalog(Catalog):
    @classmethod
    def from_checkpoints(cls, base_dir: str, donor_dir: str) -> 'GPTQCatalog':
        low, high = [json.loads((Path(path) / 'config.json').read_text())
                     for path in (base_dir, donor_dir)]
        for key in ('model_type', 'num_hidden_layers', 'hidden_size', 'intermediate_size',
                    'num_attention_heads', 'num_key_value_heads', 'vocab_size', 'tie_word_embeddings'):
            if low.get(key) != high.get(key):
                raise ValueError(f'GPTQ base/donor architecture mismatch: {key}')
        for config, bits in ((low, 2), (high, 4)):
            q = config['quantization_config']
            if q.get('quant_method') != 'gptq' or q.get('bits') != bits:
                raise ValueError('Expected GPTQ INT2 base / INT4 donor')
        for key in ('group_size', 'desc_act', 'sym', 'checkpoint_format', 'format'):
            if low['quantization_config'].get(key) != high['quantization_config'].get(key):
                raise ValueError(f'GPTQ quantization settings differ: {key}')
        catalog = super().from_checkpoints(base_dir, donor_dir)
        catalog.base_bytes = tensor_weight_bytes(base_dir)
        import torch
        from transformers import AutoConfig, AutoModelForCausalLM

        config = AutoConfig.from_pretrained(base_dir, local_files_only=True)
        del config.quantization_config
        with torch.device('meta'):
            dense = AutoModelForCausalLM.from_config(config)
        catalog.params = sum(parameter.numel() for parameter in dense.parameters())
        # Unselected embedding/head tensors always remain from base. This check
        # catches unexpected non-block storage differences at the all-INT4 endpoint.
        if catalog.weight_bytes(set(catalog.costs)) != tensor_weight_bytes(donor_dir):
            raise ValueError('GPTQ base/donor non-block tensor sizes differ')
        return catalog

    def item(self, selected: set[Key]) -> dict[str, Any]:
        item = super().item(selected)
        if item['model'].startswith('mixed-aqlm:'):
            item['model'] = item['model'].replace('mixed-aqlm:', 'mixed-gptq:', 1) + ';backend=triton'
        else:
            item['model'] = f'mixed-gptq:base={self.base_dir};backend=triton'
        return item
