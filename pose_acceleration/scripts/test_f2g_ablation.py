import unittest

from f2g_ablation import conditions, reference_name, latin_order, summarize, summary_lines


class AblationTests(unittest.TestCase):
    def test_condition_table_and_selection(self):
        table = conditions()
        self.assertEqual([c['id'] for c in table], ['C0', 'C1', 'C2', 'C3', 'C4', 'C5', 'C6'])
        for c in table:
            if c['previous']:
                self.assertIn(c['previous'], [x['id'] for x in table])
        self.assertEqual([c['id'] for c in conditions(['C0', 'C3'])], ['C0', 'C3'])
        for bad in (['C1', 'C2'], ['C0', 'C99']):
            with self.assertRaises(ValueError):
                conditions(bad)

    def test_references_match_validated_runs(self):
        names = {c['id']: reference_name(c) for c in conditions()}
        self.assertEqual(names['C0'], 'preflight/original-capacity-1.npz')
        self.assertEqual(names['C1'], 'preflight/original-capacity-1.npz')
        self.assertEqual(names['C2'], 'preflight/original-capacity-1.npz')
        self.assertEqual(names['C3'], 'batch-check/both-capacity-8.npz')
        self.assertEqual(names['C4'], names['C3'])
        self.assertEqual(names['C6'], 'preflight/moe-capacity-1.npz')

    def test_precision_conditions_are_opt_in(self):
        self.assertNotIn('C7', [c['id'] for c in conditions()])
        table = {c['id']: c for c in conditions(['C0', 'C5', 'C7', 'C8', 'C9'])}
        for cid, mode in (('C7', 'tf32'), ('C8', 'fp16'), ('C9', 'mixed')):
            c = table[cid]
            self.assertEqual((c['moe'], c['capacity'], c['pipeline'], c['depth'], c['previous']),
                             ('batched', 8, 'thread-1', 1, 'C5'))
            self.assertEqual(reference_name(c), f'precision/{mode}-capacity-8.npz')

    def test_parallel_preparation_conditions(self):
        table = {c['id']: c for c in conditions(['C0', 'C9', 'C10', 'C11'])}
        self.assertEqual(table['C10']['pipeline'], 'thread-1+obj-thread-4')
        self.assertEqual(table['C11']['pipeline'], 'thread-1+obj-process-4')
        for cid in ('C10', 'C11'):
            self.assertEqual(reference_name(table[cid]), reference_name(table['C9']))
            self.assertEqual(table[cid]['previous'], 'C9')

    def test_rebuttal_conditions_are_diagnostic(self):
        from f2g_ablation import strict_reference
        table = {c['id']: c for c in conditions(['C0', 'C5', 'C9', 'C12', 'C13'])}
        self.assertNotIn('C12', [c['id'] for c in conditions()])
        self.assertEqual((table['C12']['radio'], table['C12']['moe'], table['C12']['capacity'],
                          table['C12']['pipeline']), ('pytorch-bf16', 'original', 1, 'sequential'))
        self.assertEqual((table['C13']['radio'], table['C13']['moe'], table['C13']['capacity'],
                          table['C13']['pipeline']), ('prec-mixed', 'original', 1, 'sequential'))
        self.assertEqual(reference_name(table['C12']), 'preflight/original-capacity-1.npz')
        self.assertEqual(reference_name(table['C13']), 'precision/mixed-capacity-8.npz')
        self.assertEqual([cid for cid, c in table.items() if not strict_reference(c)], ['C12', 'C13'])
        self.assertEqual(table['C12']['previous'], 'C0')
        self.assertEqual(table['C13']['previous'], 'C0')

    def test_sparse_moe_condition(self):
        from f2g_ablation import strict_reference
        table = {c['id']: c for c in conditions(['C0', 'C9', 'C14'])}
        c = table['C14']
        self.assertEqual((c['radio'], c['moe'], c['capacity'], c['pipeline'], c['depth'], c['previous']),
                         ('prec-mixed', 'sparse', 8, 'thread-1', 1, 'C9'))
        self.assertEqual(reference_name(c), reference_name(table['C9']))
        self.assertTrue(strict_reference(c))

    def test_object_pool_keeps_order_and_values(self):
        from concurrent.futures import ThreadPoolExecutor
        import benchmark_f2g_prefetch as pf
        pf._STATE.clear()
        pf._STATE.update(inputs=[dict(rgb=i, depth=0, K=0, mask=0, seed=i, image_size=1) for i in range(6)],
                         prepare=lambda rgb, depth, K, mask, s, seed, image_size: seed * 10)
        serial = pf.prepare_frame([5, 1, 3])[0]
        with ThreadPoolExecutor(4) as pool:
            pf._STATE['object_pool'] = pool
            parallel = pf.prepare_frame([5, 1, 3])[0]
        pf._STATE.clear()
        self.assertEqual(serial, [50, 10, 30])
        self.assertEqual(parallel, serial)

    def test_latin_square_positions(self):
        ids = ['C0', 'C1', 'C2', 'C3', 'C4', 'C5', 'C6']
        rounds = [latin_order(ids, r) for r in range(len(ids))]
        for r in rounds:
            self.assertEqual(sorted(r), ids)
        for position in range(len(ids)):
            self.assertEqual(sorted(r[position] for r in rounds), ids)

    def test_summary_cumulative_and_incremental_ratios(self):
        table = conditions(['C0', 'C1', 'C2'])
        rates = {'C0': (8.0, 10.0), 'C1': (12.0, 14.0), 'C2': (16.0, 21.0)}
        passes, frames = [], []
        for cid, values in rates.items():
            for r, rate in enumerate(values, 1):
                passes.append(dict(round=r, condition=cid, objects_per_s=rate, peak_allocated_MiB=700.0,
                                   clocks=dict(status='OK')))
                frames.append(dict(round=r, condition=cid, frame_ms=100.0, prep_ms=60.0, queue_ms=0.0,
                                   gpu_ms=40.0, object_done_ms=80.0))
        result = summarize(passes, frames, table)
        self.assertAlmostEqual(result['C2']['speedup_vs_C0']['median'], (2.0 + 2.1) / 2)
        self.assertAlmostEqual(result['C2']['speedup_vs_previous']['median'], (16 / 12 + 21 / 14) / 2)
        self.assertIsNone(result['C0']['speedup_vs_previous'])
        self.assertEqual(len(summary_lines(result)), 4 + 3)


if __name__ == '__main__':
    unittest.main(verbosity=2)
