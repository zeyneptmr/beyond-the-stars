"""Small offline delivery checks; no torch, network, training or inference."""
import ast
import csv
import hashlib
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src import delivery

ROOT = Path(__file__).resolve().parents[1]


class DeliveryTests(unittest.TestCase):
    def test_csv_index_labels_restored(self):
        expected = {
            'category_summary': (['category', 'reviews', 'products', 'low_share'], 5),
            'auxiliary_label_support': (['split', 'negative_count', 'negative_present_n', 'negative_fraction',
                                         'positive_count', 'positive_present_n', 'positive_fraction'], 3),
            'manual_sample_support': (['partition', 'stratum', 'n'], 4),
        }
        loaded = {}
        for name, (headers, count) in expected.items():
            with (ROOT/f'results/tables/{name}.csv').open() as stream:
                reader = csv.DictReader(stream)
                self.assertEqual(reader.fieldnames, headers)
                self.assertEqual(len(set(reader.fieldnames)), len(reader.fieldnames))
                loaded[name] = list(reader)
            self.assertEqual(len(loaded[name]), count)
            self.assertTrue(all(all(value != '' for value in row.values()) for row in loaded[name]))
        self.assertEqual({r['category'] for r in loaded['category_summary']},
                         {'Aksesuar', 'Elektronik', 'Giyim', 'Kitap', 'Kozmetik & Kişisel Bakım'})
        self.assertEqual({r['split']: int(r['negative_count']) for r in loaded['auxiliary_label_support']},
                         {'train': 2018, 'validation': 166, 'test': 834})
        self.assertEqual({(r['partition'], r['stratum']): int(r['n']) for r in loaded['manual_sample_support']},
                         {('calibration', 'enriched'): 32, ('calibration', 'random'): 48,
                          ('final', 'enriched'): 48, ('final', 'random'): 72})

    def test_review_intro_occurs_once(self):
        notebook = json.loads((ROOT/'notebooks/beyond_the_stars_final.ipynb').read_text())
        self.assertEqual(''.join(notebook['cells'][0]['source']).count('Review without Drive'), 1)

    def test_only_hdi_legend_is_presentationally_changed(self):
        provenance = json.loads((ROOT/'results/export_provenance.json').read_text())
        plots = [record for record in provenance['exports']
                 if record['kind'] in ['original_plot_pixels', 'legend_label_edit']]
        self.assertEqual(len(plots), 19)
        edited = [record for record in plots if record['kind'] == 'legend_label_edit']
        self.assertEqual(len(edited), 1)
        self.assertEqual(edited[0]['name'], 'hdi_time_support')
        self.assertEqual(len(edited[0]['edit_regions']), 6)
        self.assertTrue(edited[0]['pixels_outside_edit_regions_unchanged'])
        for record in plots:
            self.assertEqual(delivery.digest(ROOT/f"results/figures/{record['name']}.png"), record['public_png_sha256'])
            if record['kind'] == 'original_plot_pixels':
                self.assertEqual(record['original_pixel_sha256'], record['public_pixel_sha256'])

    def test_actual_cache_insert_matches_four_column_schema(self):
        tree = ast.parse((ROOT/'src/sentiment.py').read_text())
        statements = [node.value for node in ast.walk(tree)
                      if isinstance(node, ast.Constant) and isinstance(node.value, str)
                      and node.value.startswith('INSERT OR REPLACE INTO scores')]
        self.assertEqual(len(statements), 1)
        with sqlite3.connect(':memory:') as db:
            db.execute('CREATE TABLE scores (fingerprint TEXT, text_id TEXT, negative REAL, positive REAL, PRIMARY KEY(fingerprint,text_id))')
            db.execute('INSERT INTO scores VALUES (?,?,?,?)', ('old', 'text', .3, .7))
            db.executemany(statements[0], [('current', 'text', .8, .2)])
            self.assertEqual(db.execute('SELECT COUNT(*) FROM scores').fetchone()[0], 2)
            self.assertEqual(db.execute('SELECT negative FROM scores WHERE fingerprint=?', ('old',)).fetchone()[0], .3)

    def test_compatibility_accepts_only_known_digests(self):
        registry = json.loads((ROOT/'docs/source_compatibility.json').read_text())
        for name, entry in registry['modules'].items():
            self.assertEqual(delivery.digest(ROOT/f'src/{name}.py'), entry['delivery_sha256'])
            self.assertTrue(delivery.compatible_digest(name, entry['historical_sha256']))
            self.assertTrue(delivery.compatible_digest(name, entry['delivery_sha256']))
            self.assertFalse(delivery.compatible_digest(name, 'unknown-change'))
        with tempfile.TemporaryDirectory() as directory:
            fake = Path(directory)
            (fake/'src').mkdir(); (fake/'docs').mkdir()
            (fake/'src/sentiment.py').write_text('unauthorized source change')
            (fake/'docs/source_compatibility.json').write_text(json.dumps(registry))
            with patch.object(delivery, 'ROOT', fake):
                self.assertFalse(delivery.compatible_digest('sentiment', registry['modules']['sentiment']['historical_sha256']))

    def test_public_summary_removes_text_and_identifiers(self):
        import pandas as pd
        frame = pd.DataFrame({'product_id':['private-1'], 'text':['raw review'],
                              'product_url':['private URL'], 'annotation_id':['private label'], 'hdi':[.2]})
        result = delivery.public_summary(frame)
        self.assertEqual(set(result.columns), {'product_id', 'hdi'})
        self.assertEqual(result.product_id.iloc[0], 'Product 001')
        self.assertEqual(frame['text'].iloc[0], 'raw review')

    def test_final_notebook_structure_and_syntax(self):
        notebook = json.loads((ROOT/'notebooks/beyond_the_stars_final.ipynb').read_text())
        self.assertEqual(notebook['nbformat'], 4)
        ids = [cell['id'] for cell in notebook['cells']]
        self.assertEqual(len(ids), len(set(ids)))
        for cell in notebook['cells']:
            self.assertIn(cell['cell_type'], ['markdown', 'code'])
            if cell['cell_type'] == 'code':
                ast.parse(''.join(cell['source']))
                self.assertIsNone(cell['execution_count'])
                self.assertFalse(any(o['output_type'] == 'error' for o in cell['outputs']))
        self.assertFalse(notebook['metadata']['study_output_provenance']['final_revision_executed'])
        expected = notebook['metadata']['study_output_provenance']['source_notebook_sha256']
        original = ROOT/'notebooks/beyond_the_stars_2.ipynb'
        if original.exists():
            self.assertEqual(hashlib.sha256(original.read_bytes()).hexdigest(), expected)


if __name__ == '__main__':
    unittest.main()
