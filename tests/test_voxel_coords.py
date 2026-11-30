import unittest

import torch

from voxhammer.voxel_coords import subtract_voxel_coords


class TestSubtractVoxelCoords(unittest.TestCase):
    def assert_crossed_coordinates_preserved(self, device):
        src = torch.tensor(
            [[1, 2, 3], [3, 1, 2], [1, 2, 4], [5, 6, 7]], dtype=torch.int32, device=device
        )
        delete = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=src.dtype, device=device)
        torch.testing.assert_close(subtract_voxel_coords(src, delete), src[1:])

    def test_crossed_coordinates_are_not_a_match(self):
        self.assert_crossed_coordinates_preserved("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
    def test_crossed_coordinates_on_cuda(self):
        self.assert_crossed_coordinates_preserved("cuda")

    def test_empty_deletion(self):
        src = torch.tensor([[0, 0, 0], [63, 63, 63]], dtype=torch.int32)
        torch.testing.assert_close(subtract_voxel_coords(src, src[:0]), src)

    def test_empty_source(self):
        delete = torch.tensor([[0, 0, 0]], dtype=torch.int32)
        src = delete[:0]
        torch.testing.assert_close(subtract_voxel_coords(src, delete), src)

    def test_all_source_rows_deleted(self):
        src = torch.tensor([[63, 63, 63], [0, 0, 0]], dtype=torch.int32)
        torch.testing.assert_close(subtract_voxel_coords(src, src.flip(0)), src[:0])

    def test_duplicate_deletions_and_source_order(self):
        src = torch.tensor(
            [[63, 63, 63], [0, 0, 0], [1, 2, 3], [0, 0, 0], [63, 63, 63]],
            dtype=torch.int32,
        )
        delete = src[[0, 4]]
        torch.testing.assert_close(subtract_voxel_coords(src, delete), src[1:4])

    def test_coordinates_are_not_packed_into_fixed_grid_keys(self):
        src = torch.tensor([[0, 0, 64], [0, 1, 0], [-1, 0, 0]], dtype=torch.int32)
        torch.testing.assert_close(subtract_voxel_coords(src, src[1:2]), src[[0, 2]])


if __name__ == "__main__":
    unittest.main()
