"""Operations on voxel coordinates that do not require the editing pipeline."""

import torch


def subtract_voxel_coords(coords_src: torch.Tensor, coords_delete: torch.Tensor) -> torch.Tensor:
    """Return source XYZ rows absent from the deletion set, in source order."""
    if coords_src.shape[0] == 0 or coords_delete.shape[0] == 0:
        return coords_src

    # Assign every distinct XYZ row a shared ID without assuming coordinate
    # bounds or building a pairwise source-by-deletion comparison.
    rows, inverse = torch.unique(
        torch.cat((coords_src, coords_delete), dim=0), dim=0, return_inverse=True
    )
    src_ids, delete_ids = inverse.split((coords_src.shape[0], coords_delete.shape[0]))
    deleted = torch.zeros(rows.shape[0], dtype=torch.bool, device=inverse.device)
    deleted.index_fill_(0, delete_ids, True)
    return coords_src[~deleted[src_ids]]
