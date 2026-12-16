import unittest
import numpy as np
from f2g_frame_batches import frame_batches, occupancy, decode_arrays, strict_comparison


class FrameBatchTests(unittest.TestCase):
    def records(self):
        return [dict(frame=f'frame-{f}', object_id=str(i), mask_id=i) for f, n in enumerate((4, 6)) for i in range(n)]

    def test_no_cross_frame_filling_or_duplicate_objects(self):
        records = self.records()
        for capacity in (1, 2, 4, 8, 16):
            batches = frame_batches(records, capacity)
            self.assertEqual(sorted(i for b in batches for i in b), list(range(10)))
            for batch in batches:
                self.assertLessEqual(len(batch), capacity)
                self.assertEqual(len({records[i]['frame'] for i in batch}), 1)
        self.assertEqual([len(b) for b in frame_batches(records, 4)], [4, 4, 2])
        self.assertEqual(occupancy(records, 16)['maximum_actual_batch'], 6)
        self.assertEqual(occupancy(records, 16)['full_capacity_calls'], 0)

    def test_noncontiguous_frames_keep_explicit_original_indices(self):
        records = self.records()
        records = records[::2] + records[1::2]
        batches = frame_batches(records, 16)
        self.assertEqual(batches[0], [0, 1, 5, 6])
        self.assertEqual(batches[1], [2, 3, 4, 7, 8, 9])

    def test_rejects_empty_duplicate_and_invalid_capacity(self):
        for records, capacity in (([], 1), (self.records() * 2, 1), (self.records(), 0),
                                  (self.records(), 1.5), (self.records(), True)):
            with self.assertRaises(ValueError):
                frame_batches(records, capacity)

    def test_each_object_uses_its_own_center_and_invalid_arrays_fail(self):
        rotations = np.tile(np.eye(3), (2, 1, 1))
        centers = np.array([[10, 20, 30], [-1, -2, -3]])
        got = decode_arrays(rotations, np.ones((2, 3)), np.ones((2, 3)), centers)
        np.testing.assert_array_equal(got['pred_affine'][:, :3, 3], centers + 1)
        with self.assertRaises(ValueError):
            decode_arrays(rotations, np.ones((1, 3)), np.ones((2, 3)), centers)
        with self.assertRaises(ValueError):
            decode_arrays(rotations, np.full((2, 3), np.nan), np.ones((2, 3)), centers)

    def test_strict_checks_reject_swapping_objects_scaling_and_nan(self):
        ref = decode_arrays(np.tile(np.eye(3), (2, 1, 1)), np.zeros((2, 3)),
                            np.ones((2, 3)), np.array([[0, 0, 0], [1, 2, 3]]))
        self.assertTrue(strict_comparison(ref, ref)['passed'])
        for altered in ({k: v[::-1] for k, v in ref.items()},
                        {**ref, 'pred_size': ref['pred_size'] * 2},
                        {**ref, 'pred_size': np.full((2, 3), np.nan)}):
            self.assertFalse(strict_comparison(ref, altered)['passed'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
