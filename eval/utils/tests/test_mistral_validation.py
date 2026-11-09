from __future__ import annotations

import json
import random
import subprocess
import unittest
from pathlib import Path

from analyse.sensitivity_selector.select_aqlm_mixed import ALL_LINEAR
from eval.utils.model_loading import parse_mixed_aqlm_spec

ROOT = Path(__file__).resolve().parents[3]
PROFILES = ROOT / 'eval/profiles'
PLANS = ROOT / 'analyse/selector_training_pipeline/plans'


def profile_specs(relative):
    result = subprocess.run([
        'bash', '-eu', '-c', 'source "$1"; printf "%s\\n" "$PROFILE_NAME" "${RUN_SPECS[@]}"',
        'profile-test', str(PROFILES / relative)], cwd='/tmp', text=True, capture_output=True, check=True)
    return result.stdout.splitlines()


def selected_from_spec(text):
    spec = parse_mixed_aqlm_spec(text)
    return {(layer, role) for item in spec['replacements'] for layer in item['layers']
            for role in (item['modules'] or ALL_LINEAR)}


class MistralValidationTests(unittest.TestCase):
    def test_combined_matrix_contains_only_frozen_mlp_random_and_baselines(self):
        name, *specs = profile_specs('sensitivity/mistral7b_v03_aqlm_selector_validation.sh')
        self.assertEqual(name, 'mistral7b_v03_aqlm_selector_validation')
        baseline = profile_specs('mistral7b_v03_aqlm.sh')[1:]
        mlp = profile_specs('sensitivity/mistral7b_v03_aqlm_pipeline_selector.sh')[1:]
        controls = profile_specs('sensitivity/mistral7b_v03_aqlm_random_modules.sh')[1:]
        self.assertEqual(specs, baseline + mlp + controls)
        self.assertEqual(len(specs), 14)
        self.assertEqual(len({item.split('|')[0] for item in specs}), 14)
        self.assertFalse(any('logreg' in item for item in specs))
        self.assertEqual(len(mlp), 5)
        self.assertEqual(len(controls), 6)

    def test_selector_profile_matches_saved_frozen_plan(self):
        plan = json.loads((PLANS / 'mistral7b_v03_aqlm_pipeline_selector.json').read_text())
        self.assertEqual(plan['variants'], ['mlp_rank'])
        self.assertEqual(plan['targets'], [2.17, 2.35, 2.54, 2.66, 2.75])
        specs = profile_specs('sensitivity/mistral7b_v03_aqlm_pipeline_selector.sh')[1:]
        for item, spec in zip(plan['selected'], specs):
            name, model, dtype, quant = spec.split('|')
            self.assertEqual(name, item['run_name'])
            self.assertEqual(model, item['model'])
            self.assertEqual((dtype, quant), ('auto', 'none'))
            self.assertLessEqual(item['bpw'], item['target_bpw'])
            selected = {(m['layer'], m['module']) for m in item['selected_modules']}
            self.assertEqual(selected_from_spec(model), selected)

    def test_random_seeds_are_prespecified_and_regenerate_identical_allocations(self):
        from analyse.selector_training_pipeline.core import Catalog

        plan = json.loads((PLANS / 'mistral7b_v03_aqlm_random_modules.json').read_text())
        self.assertEqual(plan['targets'], [2.35, 2.66])
        self.assertEqual(plan['random_seeds'], [1, 2, 3])
        self.assertEqual(plan['strategies'], ['random_modules'])
        base = ROOT / plan['base_dir']
        donor = ROOT / plan['donor_dir']
        if not (base / 'config.json').exists() or not (donor / 'config.json').exists():
            self.skipTest('Local Mistral checkpoints required for byte-cost audit')
        catalog = Catalog.from_checkpoints(str(base), str(donor))
        # Equal-sized non-linear tensors make the historical random allocator
        # and shared Catalog allocator equivalent for these actual checkpoints.
        self.assertTrue(all(value == 0 for value in catalog.block_extra.values()))
        for item in plan['selected']:
            seed, target = item['random_seed'], item['target_bpw']
            self.assertEqual(item['rng_seed'], f'{seed}:{target:.6f}')
            order = [(layer, role) for layer in range(catalog.depth) for role in ALL_LINEAR]
            random.Random(item['rng_seed']).shuffle(order)
            selected = selected_from_spec(item['model'])
            self.assertEqual(selected, catalog.allocate(order, target))
            self.assertAlmostEqual(item['bpw'], catalog.weight_bytes(selected) * 8 / catalog.params)
            self.assertLessEqual(item['bpw'], target)


if __name__ == '__main__':
    unittest.main()
