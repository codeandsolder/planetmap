//! Exact closed patch-grid topology on the warped cubed sphere.
//!
//! The separable face warp preserves edge parameterization under the
//! signed face permutations. A grid vertex therefore has an exact
//! unwarped cube address, and adjacent LODs can interpolate by integer
//! subdivision rather than inverting floating-point directions.

use crate::{Chunk, cubemap::Edge};

/// Exact unwarped cube lattice identity for a uniform patch grid.
///
/// Keys from different patch-grid resolutions are deliberately distinct.
/// For the same grid, equal keys identify the same direction across
/// chunk depths and cube faces, including all three-face corners.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GridKey {
    xyz: [i64; 3],
    cells: u16,
}

/// A closed, uniformly subdivided square patch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PatchGrid {
    cells: u16,
}

/// One fine edge vertex and the two coarse vertices that interpolate it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SeamVertex {
    /// Row-major fine patch vertex.
    pub vertex: usize,
    /// Row-major first coarse patch vertex.
    pub first: usize,
    /// Row-major second coarse patch vertex.
    pub last: usize,
    /// Exact dyadic interpolation weight of the last coarse vertex.
    pub weight: f64,
}

impl PatchGrid {
    /// Create a grid with at least one cell and a sample count fitting u32.
    #[must_use = "Use the grid or handle invalid dimensions"]
    pub const fn new(cells: u16) -> Option<Self> {
        if cells == 0 || cells == u16::MAX {
            None
        } else {
            Some(Self { cells })
        }
    }

    /// Number of cells along an edge.
    #[must_use = "Use the grid dimensions to address samples"]
    pub const fn cells(self) -> u16 {
        self.cells
    }

    /// Number of samples in the closed square grid.
    #[must_use = "Use the sample count to size patch buffers"]
    pub const fn points(self) -> usize {
        let side = self.cells as usize + 1;
        side * side
    }

    const fn vertex(self, row: u16, col: u16) -> usize {
        row as usize * (self.cells as usize + 1) + col as usize
    }

    /// Stable exact direction identity at a closed sample-grid vertex.
    #[must_use = "Use the lattice key to identify shared vertices"]
    pub fn key(self, chunk: Chunk, row: u16, col: u16) -> Option<GridKey> {
        if row > self.cells || col > self.cells {
            return None;
        }
        Some(self.key_at(chunk, row, col))
    }

    fn key_at(self, chunk: Chunk, row: u16, col: u16) -> GridKey {
        let cells = i64::from(self.cells);
        let extent = cells << Chunk::MAX_DEPTH;
        let shift = Chunk::MAX_DEPTH - chunk.depth();
        let coords = chunk.coords();
        let axis = |cell: u32, index: u16| {
            (2 * (i64::from(cell) * cells + i64::from(index))
                - i64::from(chunk.resolution()) * cells)
                << shift
        };
        GridKey {
            xyz: coords
                .face()
                .orient([axis(coords.x(), col), axis(coords.y(), row), extent]),
            cells: self.cells,
        }
    }

    /// All boundary vertices in deterministic row-major order, without
    /// evaluating interior points or counting corners twice.
    #[must_use = "Consume the boundary identities for coincident samples"]
    pub fn boundary(self, chunk: Chunk) -> impl Iterator<Item = (usize, GridKey)> {
        let cells = self.cells;
        (0..=cells)
            .map(|col| (0, col))
            .chain((1..cells).flat_map(move |row| [(row, 0), (row, cells)]))
            .chain((0..=cells).map(move |col| (cells, col)))
            .map(move |(row, col)| (self.vertex(row, col), self.key_at(chunk, row, col)))
    }

    /// Map an entire fine edge to the piecewise-linear edge of its visible
    /// coarse neighbor. Returns None if the chunks do not share that edge
    /// or the source is not strictly coarser.
    ///
    /// The integer numerator is measured in fine-grid cells within the
    /// coarse patch. Its denominator is the power-of-two resolution ratio;
    /// all coordinates and weights are exact up to the maximum chunk depth.
    #[must_use = "Consume the mapping to stitch all fine edge vertices"]
    pub fn seam(
        self,
        fine: Chunk,
        edge: Edge,
        coarse: Chunk,
    ) -> Option<impl ExactSizeIterator<Item = SeamVertex>> {
        let delta = fine.depth().checked_sub(coarse.depth())?;
        if delta == 0 {
            return None;
        }
        let neighbor = fine.neighbors()[edge as usize];
        if !neighbor.path().any(|ancestor| ancestor == coarse) {
            return None;
        }
        let ratio = 1_u32 << delta;
        let fine_face = fine.coords().face();
        let (source_edge, parallel) = if fine_face == neighbor.coords().face() {
            (-edge, true)
        } else {
            let (_, source, parallel) = fine_face.neighbors()[edge as usize];
            (source, parallel)
        };
        let coords = neighbor.coords();
        let (across, along) = match source_edge {
            Edge::Nx | Edge::Px => (coords.x() % ratio, coords.y() % ratio),
            Edge::Ny | Edge::Py => (coords.y() % ratio, coords.x() % ratio),
        };
        // A visible coarse ancestor must have the fine edge on its own
        // exterior, rather than overlapping the fine tile's interior.
        let expected = match source_edge {
            Edge::Nx | Edge::Ny => 0,
            Edge::Px | Edge::Py => ratio - 1,
        };
        if across != expected {
            return None;
        }
        let cells = self.cells;
        let base = u64::from(along) * u64::from(cells);
        let denom = u64::from(ratio);
        Some((0..=cells).map(move |index| {
            let (row, col) = edge_point(edge, cells, index);
            let aligned = if parallel { index } else { cells - index };
            let numerator = base + u64::from(aligned);
            // Quotient is bounded by the validated u16 grid dimension;
            // the remainder is less than the u32 power-of-two ratio.
            #[expect(
                clippy::cast_possible_truncation,
                reason = "coarse sample indices lie in the closed u16 grid"
            )]
            let first = (numerator / denom) as u16;
            let last = first.saturating_add(1).min(cells);
            #[expect(
                clippy::cast_possible_truncation,
                reason = "remainder is bounded by the u32 resolution ratio"
            )]
            let remainder = (numerator % denom) as u32;
            let (first_row, first_col) = edge_point(source_edge, cells, first);
            let (last_row, last_col) = edge_point(source_edge, cells, last);
            SeamVertex {
                vertex: self.vertex(row, col),
                first: self.vertex(first_row, first_col),
                last: self.vertex(last_row, last_col),
                weight: f64::from(remainder) / f64::from(ratio),
            }
        }))
    }
}

const fn edge_point(edge: Edge, cells: u16, index: u16) -> (u16, u16) {
    match edge {
        Edge::Nx => (index, 0),
        Edge::Ny => (0, index),
        Edge::Px => (index, cells),
        Edge::Py => (cells, index),
    }
}

/// Visible strictly coarser neighbors in local edge order.
///
/// A visible neighbor at equal depth never requires stitching. The caller
/// supplies membership of its current nonoverlapping visible cut.
#[must_use = "Use the coarse dependencies for seam generation"]
pub fn coarse_neighbors(chunk: Chunk, visible: impl Fn(Chunk) -> bool) -> [Option<Chunk>; 4] {
    chunk.neighbors().map(|neighbor| {
        neighbor
            .path()
            .find(|&candidate| visible(candidate))
            .filter(|candidate| candidate.depth() < chunk.depth())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cubemap::Face;
    use std::collections::{HashMap, HashSet};

    #[test]
    fn exact_keys_match_all_shared_face_edges_and_corners() {
        for cells in [1, 3, 8, 17] {
            let grid = PatchGrid::new(cells).expect("valid grid");
            let mut keys = HashMap::<GridKey, usize>::new();
            for face in Face::iter() {
                let root = Chunk::root(face);
                for row in 0..=cells {
                    for col in 0..=cells {
                        if row == 0 || col == 0 || row == cells || col == cells {
                            *keys
                                .entry(grid.key(root, row, col).expect("valid boundary"))
                                .or_default() += 1;
                        }
                    }
                }
            }
            assert_eq!(
                keys.len(),
                12 * usize::from(cells - 1) + 8,
                "all twelve edges and eight corners"
            );
            assert_eq!(
                keys.values().filter(|&&count| count == 3).count(),
                8,
                "three faces meet at each cube corner"
            );
            assert!(
                keys.values().all(|&count| count == 2 || count == 3),
                "no unmatched edge vertex"
            );
        }
    }

    #[test]
    fn deepest_keys_never_alias_distinct_samples() {
        let grid = PatchGrid::new(8).expect("valid grid");
        let depth = Chunk::MAX_DEPTH;
        let last = (1_u32 << depth) - 1;
        for face in Face::iter() {
            for (x, y) in [(0, 0), (last, last), (last / 2, last / 2)] {
                let chunk = Chunk::try_new(depth, face, x, y).expect("deepest chunk");
                let mut keys = HashSet::new();
                for row in 0..=8 {
                    for col in 0..=8 {
                        assert!(
                            keys.insert(grid.key(chunk, row, col).expect("valid sample")),
                            "distinct samples must not alias"
                        );
                    }
                }
                assert_eq!(keys.len(), grid.points(), "full grid preserved");
            }
        }
    }

    #[test]
    fn seam_interpolates_exact_cube_addresses_at_every_face_and_depth() {
        for cells in [1, 3, 8, 17] {
            let grid = PatchGrid::new(cells).expect("valid grid");
            for depth in [1, 2, 7, 31] {
                let last = (1_u32 << depth) - 1;
                for face in Face::iter() {
                    for (x, y) in [
                        (0, 0),
                        (last, last),
                        (0, last),
                        (last, 0),
                        (last / 2, last / 2),
                    ] {
                        let fine = Chunk::try_new(depth, face, x, y).expect("valid fine");
                        for edge in Edge::iter() {
                            let adjacent = fine.neighbors()[edge as usize];
                            for coarse in adjacent.path().skip(1) {
                                let Some(seam) = grid.seam(fine, edge, coarse) else {
                                    continue;
                                };
                                assert_eq!(seam.len(), usize::from(cells) + 1, "complete edge");
                                let key = |chunk, vertex: usize| {
                                    let side = usize::from(cells) + 1;
                                    grid.key(
                                        chunk,
                                        u16::try_from(vertex / side).expect("row"),
                                        u16::try_from(vertex % side).expect("col"),
                                    )
                                    .expect("grid key")
                                    .xyz
                                };
                                for sample in seam {
                                    let target = key(fine, sample.vertex);
                                    let first = key(coarse, sample.first);
                                    let last = key(coarse, sample.last);
                                    assert!(
                                        (0.0..=1.0).contains(&sample.weight),
                                        "bounded edge parameter"
                                    );
                                    for axis in 0..3 {
                                        // Coordinates are at most 2^47; all integer terms and
                                        // dyadic interpolation results are representable in f64.
                                        #[expect(
                                            clippy::cast_precision_loss,
                                            reason = "lattice coordinates fit below 2^53"
                                        )]
                                        let actual = (last[axis] - first[axis]) as f64
                                            * sample.weight
                                            + first[axis] as f64;
                                        #[expect(
                                            clippy::cast_precision_loss,
                                            reason = "lattice coordinates fit below 2^53"
                                        )]
                                        let expected = target[axis] as f64;
                                        assert_eq!(
                                            actual, expected,
                                            "exact shared edge at {face:?}/{depth}/{edge:?}"
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn rejects_overlapping_and_unrelated_sources() {
        let grid = PatchGrid::new(8).expect("valid grid");
        let root = Chunk::root(Face::Px);
        let fine = root.children().expect("children")[0];
        assert!(
            grid.seam(fine, Edge::Px, root).is_none(),
            "overlapping ancestor is not a seam"
        );
        assert!(
            grid.seam(fine, Edge::Nx, Chunk::root(Face::Nx)).is_none(),
            "unrelated face is not a seam"
        );
        assert!(
            grid.seam(fine, Edge::Px, fine.neighbors()[Edge::Px as usize])
                .is_none(),
            "equal depth is not a seam"
        );
        assert!(PatchGrid::new(0).is_none(), "zero cells invalid");
        assert!(
            PatchGrid::new(u16::MAX).is_none(),
            "overflowing point count invalid"
        );
    }
}
