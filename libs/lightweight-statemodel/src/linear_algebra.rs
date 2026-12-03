use nalgebra::{Matrix, RawStorageMut, Dim, Dyn};
use crate::lightweight_filter::FilterError;

pub struct InPlaceLUP;

impl InPlaceLUP {
    /// ## High-Performance Cache Blocked LUP Factorization
    /// 
    /// Combines scalar unrolling for localized panels with Level-3 BLAS matrix-matrix 
    /// multiplications to completely bypass memory bus bottlenecks on larger horizons.
    #[inline(always)]
    pub fn factorize(
        scratch: &mut Matrix<f64, Dyn, Dyn, nalgebra::VecStorage<f64, Dyn, Dyn>>, 
        pivots: &mut [usize], 
        dim: usize
    ) -> Result<(), FilterError> {
        if pivots.len() < dim || scratch.nrows() < dim || scratch.ncols() < dim {
            return Err(FilterError::DimensionMismatch);
        }

        // Optimal cache blocking tile threshold width (standard L1/L2 cache)
        let block_size = 16;

        if dim <= block_size {
            // Tiny matrices bypass blocking logic entirely to dodge initialization overhead
            return Self::factorize_unblocked_panel(scratch, pivots, 0, dim, dim);
        }

        // Block-tiled Gaussian Elimination loop
        let mut k = 0;
        while k < dim {
            let active_block = (dim - k).min(block_size);

            // Factorize the active vertical panel [k .. k + active_block]
            // This automatically handles full-row permutations across all matrix columns natively
            Self::factorize_unblocked_panel(scratch, pivots, k, k + active_block, dim)?;

            let block_end = k + active_block;
            if block_end < dim {

                // Forward solve L_panel * X = Trailing_Columns to update the upper triangular matrix
                for i in 0..active_block {
                    for j in 0..i {
                        unsafe {
                            let l_factor = *scratch.get_unchecked((k + i, k + j));
                            for col in block_end..dim {
                                let u_val = *scratch.get_unchecked((k + j, col));
                                *scratch.get_unchecked_mut((k + i, col)) -= l_factor * u_val;
                            }
                        }
                    }
                }

                // Compute trailing submatrix rank-K update using Level-3 BLAS view steps: 
                // A_rem[(block_end..dim, block_end..dim)] -= L_panel * U_block
                unsafe {
                    let scratch_ptr = scratch.as_mut_ptr();
                    let stride = scratch.strides();
                    
                    let rows_l = dim - block_end;
                    let cols_l = active_block;
                    let len_l = (rows_l - 1) * stride.0 + (cols_l - 1) * stride.1 + 1;

                    let active_l_panel: nalgebra::MatrixView<'_, f64, nalgebra::Dyn, nalgebra::Dyn, nalgebra::Dyn, nalgebra::Dyn> = 
                        nalgebra::MatrixView::from_slice_with_strides_generic(
                            std::slice::from_raw_parts(scratch_ptr.add(block_end * stride.0 + k * stride.1), len_l),
                            nalgebra::Dyn(rows_l), nalgebra::Dyn(cols_l),
                            nalgebra::Dyn(stride.0), nalgebra::Dyn(stride.1)
                        );
                    
                    let rows_u = active_block;
                    let cols_u = dim - block_end;
                    let len_u = (rows_u - 1) * stride.0 + (cols_u - 1) * stride.1 + 1;

                    let trailing_u_block: nalgebra::MatrixView<'_, f64, nalgebra::Dyn, nalgebra::Dyn, nalgebra::Dyn, nalgebra::Dyn> = 
                        nalgebra::MatrixView::from_slice_with_strides_generic(
                            std::slice::from_raw_parts(scratch_ptr.add(k * stride.0 + block_end * stride.1), len_u),
                            nalgebra::Dyn(rows_u), nalgebra::Dyn(cols_u),
                            nalgebra::Dyn(stride.0), nalgebra::Dyn(stride.1)
                        );

                    let rows_rem = dim - block_end;
                    let cols_rem = dim - block_end;
                    let len_rem = (rows_rem - 1) * stride.0 + (cols_rem - 1) * stride.1 + 1;

                    let mut remainder_view: nalgebra::MatrixViewMut<'_, f64, nalgebra::Dyn, nalgebra::Dyn, nalgebra::Dyn, nalgebra::Dyn> = 
                        nalgebra::MatrixViewMut::from_slice_with_strides_generic(
                            std::slice::from_raw_parts_mut(scratch_ptr.add(block_end * stride.0 + block_end * stride.1), len_rem),
                            nalgebra::Dyn(rows_rem), nalgebra::Dyn(cols_rem),
                            nalgebra::Dyn(stride.0), nalgebra::Dyn(stride.1)
                        );

                    // Execute cache-tiled, register-blocked Level-3 BLAS rank-K update
                    InPlaceGemm::gemm(&mut remainder_view, -1.0, &active_l_panel, &trailing_u_block, 1.0);
                }
            }

            k += block_size;
        }

        Ok(())
    }

    /// ## Private Panel Factorization Sub-Kernel
    /// Factors an unrolled localized sub-panel window using your explicit unrolled scalar logic
    #[inline(always)]
    fn factorize_unblocked_panel(
        scratch: &mut Matrix<f64, Dyn, Dyn, nalgebra::VecStorage<f64, Dyn, Dyn>>,
        pivots: &mut [usize],
        start: usize,
        end: usize,
        dim: usize,
    ) -> Result<(), FilterError> {
        for j in start..end {
            let mut max_val = 0.0;
            let mut pivot_row = j;
            
            for i in j..dim {
                let val = unsafe { scratch.get_unchecked((i, j)) }.abs();
                if val > max_val {
                    max_val = val;
                    pivot_row = i;
                }
            }

            if max_val < 1e-12 {
                return Err(FilterError::SingularMatrix);
            }

            pivots[j] = pivot_row;

            if pivot_row != j {
                scratch.swap_rows(j, pivot_row);
            }

            let pivot_element = unsafe { *scratch.get_unchecked((j, j)) };
            let inv_pivot = 1.0 / pivot_element; 
            
            for i in (j + 1)..dim {
                unsafe {
                    *scratch.get_unchecked_mut((i, j)) *= inv_pivot;
                }
            }

            // 4-Way unrolled Rank-1 panel update stride
            for k in (j + 1)..end {
                let scratch_j_k = unsafe { *scratch.get_unchecked((j, k)) };
                let mut i = j + 1;
                
                while i + 3 < dim {
                    unsafe {
                        let scale0 = *scratch.get_unchecked((i, j));
                        let scale1 = *scratch.get_unchecked((i + 1, j));
                        let scale2 = *scratch.get_unchecked((i + 2, j));
                        let scale3 = *scratch.get_unchecked((i + 3, j));
                        
                        *scratch.get_unchecked_mut((i, k)) -= scale0 * scratch_j_k;
                        *scratch.get_unchecked_mut((i + 1, k)) -= scale1 * scratch_j_k;
                        *scratch.get_unchecked_mut((i + 2, k)) -= scale2 * scratch_j_k;
                        *scratch.get_unchecked_mut((i + 3, k)) -= scale3 * scratch_j_k;
                    }
                    i += 4;
                }

                while i < dim {
                    unsafe {
                        let scale = *scratch.get_unchecked((i, j));
                        *scratch.get_unchecked_mut((i, k)) -= scale * scratch_j_k;
                    }
                    i += 1;
                }
            }
        }
        Ok(())
    }

    /// ## In-Place Vector Solver (4-Way Unrolled Dot Products)
    #[inline(always)]
    pub fn solve_vector<R, C, S>(
        scratch: &Matrix<f64, Dyn, Dyn, nalgebra::VecStorage<f64, Dyn, Dyn>>, 
        pivots: &[usize], 
        dim: usize, 
        rhs_vector: &mut Matrix<f64, R, C, S>
    ) where
        R: Dim,
        C: Dim,
        S: RawStorageMut<f64, R, C>,
    {
        // Replay sequential row swaps
        for j in 0..dim {
            let p_row = pivots[j];
            if p_row != j {
                rhs_vector.swap_rows(j, p_row);
            }
        }

        // Forward substitution (L * y = b)
        for i in 0..dim {
            let mut sum = 0.0;
            let mut j = 0;
            
            while j + 3 < i {
                unsafe {
                    sum += *scratch.get_unchecked((i, j)) * *rhs_vector.get_unchecked((j, 0));
                    sum += *scratch.get_unchecked((i, j + 1)) * *rhs_vector.get_unchecked((j + 1, 0));
                    sum += *scratch.get_unchecked((i, j + 2)) * *rhs_vector.get_unchecked((j + 2, 0));
                    sum += *scratch.get_unchecked((i, j + 3)) * *rhs_vector.get_unchecked((j + 3, 0));
                }
                j += 4;
            }
            while j < i {
                unsafe {
                    sum += *scratch.get_unchecked((i, j)) * *rhs_vector.get_unchecked((j, 0));
                }
                j += 1;
            }
            unsafe {
                *rhs_vector.get_unchecked_mut((i, 0)) -= sum;
            }
        }

        // Backward substitution (U * x = y)
        for i in (0..dim).rev() {
            let mut sum = 0.0;
            let mut j = i + 1;
            
            while j + 3 < dim {
                unsafe {
                    sum += *scratch.get_unchecked((i, j)) * *rhs_vector.get_unchecked((j, 0));
                    sum += *scratch.get_unchecked((i, j + 1)) * *rhs_vector.get_unchecked((j + 1, 0));
                    sum += *scratch.get_unchecked((i, j + 2)) * *rhs_vector.get_unchecked((j + 2, 0));
                    sum += *scratch.get_unchecked((i, j + 3)) * *rhs_vector.get_unchecked((j + 3, 0));
                }
                j += 4;
            }
            while j < dim {
                unsafe {
                    sum += *scratch.get_unchecked((i, j)) * *rhs_vector.get_unchecked((j, 0));
                }
                j += 1;
            }
            unsafe {
                *rhs_vector.get_unchecked_mut((i, 0)) -= sum;
                *rhs_vector.get_unchecked_mut((i, 0)) /= *scratch.get_unchecked((i, i));
            }
        }
    }

    /// ## Generic In-Place Matrix Equation Solver
    #[inline(always)]
    pub fn solve_matrix<R, C, S>(
        scratch: &Matrix<f64, Dyn, Dyn, nalgebra::VecStorage<f64, Dyn, Dyn>>, 
        pivots: &[usize], 
        dim: usize, 
        rhs_matrix: &mut Matrix<f64, R, C, S>
    ) where
        R: Dim,
        C: Dim,
        S: RawStorageMut<f64, R, C>,
    {
        let n_cols = rhs_matrix.ncols();
        for col in 0..n_cols {
            let mut col_view = rhs_matrix.column_mut(col);
            Self::solve_vector(scratch, pivots, dim, &mut col_view);
        }
    }
}

pub struct InPlaceDeterminant;

impl InPlaceDeterminant {
    /// ## Zero-Allocation In-Place Log-Determinant (`ln(|det(A)|)`)
    #[inline(always)]
    pub fn log_abs_determinant(
        scratch: &mut Matrix<f64, Dyn, Dyn, nalgebra::VecStorage<f64, Dyn, Dyn>>,
        pivots: &mut [usize],
        dim: usize,
    ) -> Result<f64, FilterError> {
        InPlaceLUP::factorize(scratch, pivots, dim)?;

        let mut log_det = 0.0;
        for i in 0..dim {
            let diag = unsafe { scratch.get_unchecked((i, i)) }.abs();
            if diag <= 1e-15 {
                return Err(FilterError::SingularMatrix);
            }
            log_det += diag.ln();
        }
        Ok(log_det)
    }

    /// ## Zero-Allocation In-Place Signed Determinant (`det(A)`)
    /// Factorizes `scratch[0..dim, 0..dim]` in-place via `InPlaceLUP`, accounting for row permutation parity.
    #[inline(always)]
    pub fn determinant(
        scratch: &mut Matrix<f64, Dyn, Dyn, nalgebra::VecStorage<f64, Dyn, Dyn>>,
        pivots: &mut [usize],
        dim: usize,
    ) -> Result<f64, FilterError> {
        InPlaceLUP::factorize(scratch, pivots, dim)?;

        let mut det = 1.0;
        for i in 0..dim {
            if pivots[i] != i {
                det = -det;
            }
            det *= unsafe { *scratch.get_unchecked((i, i)) };
        }
        Ok(det)
    }
}

pub struct InPlaceGemm;

impl InPlaceGemm {
    /// ## Core Raw-Pointer 4x4 Register-Blocked GEMM Engine (`C = alpha * A * B + beta * C`)
    /// Keeps all 16 f64 accumulators (4 AVX2 YMM registers) locked in hardware registers.
    #[inline(always)]
    unsafe fn gemm_raw(
        m: usize,
        k_dim: usize,
        n: usize,
        alpha: f64,
        a_ptr: *const f64,
        a_rs: usize,
        a_cs: usize,
        b_ptr: *const f64,
        b_rs: usize,
        b_cs: usize,
        beta: f64,
        c_ptr: *mut f64,
        c_rs: usize,
        c_cs: usize,
    ) {
        if m == 0 || n == 0 {
            return;
        }

        if alpha == 0.0 || k_dim == 0 {
            unsafe {
                for col in 0..n {
                    let c_col = c_ptr.add(col * c_cs);
                    if beta == 0.0 {
                        for row in 0..m {
                            *c_col.add(row * c_rs) = 0.0;
                        }
                    } else if beta != 1.0 {
                        for row in 0..m {
                            *c_col.add(row * c_rs) *= beta;
                        }
                    }
                }
            }
            return;
        }

        if a_rs == 1 && c_rs == 1 {
            unsafe {
                let mut col = 0;

                // 4x4 Register-blocked micro-kernel
                while col + 3 < n {
                    let b_col0 = b_ptr.add(col * b_cs);
                    let b_col1 = b_ptr.add((col + 1) * b_cs);
                    let b_col2 = b_ptr.add((col + 2) * b_cs);
                    let b_col3 = b_ptr.add((col + 3) * b_cs);

                    let c_col0 = c_ptr.add(col * c_cs);
                    let c_col1 = c_ptr.add((col + 1) * c_cs);
                    let c_col2 = c_ptr.add((col + 2) * c_cs);
                    let c_col3 = c_ptr.add((col + 3) * c_cs);

                    let mut row = 0;
                    while row + 3 < m {
                        let mut c00 = 0.0; let mut c10 = 0.0; let mut c20 = 0.0; let mut c30 = 0.0;
                        let mut c01 = 0.0; let mut c11 = 0.0; let mut c21 = 0.0; let mut c31 = 0.0;
                        let mut c02 = 0.0; let mut c12 = 0.0; let mut c22 = 0.0; let mut c32 = 0.0;
                        let mut c03 = 0.0; let mut c13 = 0.0; let mut c23 = 0.0; let mut c33 = 0.0;

                        for k in 0..k_dim {
                            let a_k = a_ptr.add(k * a_cs + row);
                            let a0 = *a_k; let a1 = *a_k.add(1); let a2 = *a_k.add(2); let a3 = *a_k.add(3);
                            let k_off = k * b_rs;
                            let b0 = *b_col0.add(k_off); let b1 = *b_col1.add(k_off);
                            let b2 = *b_col2.add(k_off); let b3 = *b_col3.add(k_off);

                            c00 += a0 * b0; c10 += a1 * b0; c20 += a2 * b0; c30 += a3 * b0;
                            c01 += a0 * b1; c11 += a1 * b1; c21 += a2 * b1; c31 += a3 * b1;
                            c02 += a0 * b2; c12 += a1 * b2; c22 += a2 * b2; c32 += a3 * b2;
                            c03 += a0 * b3; c13 += a1 * b3; c23 += a2 * b3; c33 += a3 * b3;
                        }

                        if beta == 0.0 {
                            *c_col0.add(row) = alpha * c00; *c_col0.add(row + 1) = alpha * c10;
                            *c_col0.add(row + 2) = alpha * c20; *c_col0.add(row + 3) = alpha * c30;
                            *c_col1.add(row) = alpha * c01; *c_col1.add(row + 1) = alpha * c11;
                            *c_col1.add(row + 2) = alpha * c21; *c_col1.add(row + 3) = alpha * c31;
                            *c_col2.add(row) = alpha * c02; *c_col2.add(row + 1) = alpha * c12;
                            *c_col2.add(row + 2) = alpha * c22; *c_col2.add(row + 3) = alpha * c32;
                            *c_col3.add(row) = alpha * c03; *c_col3.add(row + 1) = alpha * c13;
                            *c_col3.add(row + 2) = alpha * c23; *c_col3.add(row + 3) = alpha * c33;
                        } else {
                            *c_col0.add(row) = alpha * c00 + beta * *c_col0.add(row);
                            *c_col0.add(row + 1) = alpha * c10 + beta * *c_col0.add(row + 1);
                            *c_col0.add(row + 2) = alpha * c20 + beta * *c_col0.add(row + 2);
                            *c_col0.add(row + 3) = alpha * c30 + beta * *c_col0.add(row + 3);
                            *c_col1.add(row) = alpha * c01 + beta * *c_col1.add(row);
                            *c_col1.add(row + 1) = alpha * c11 + beta * *c_col1.add(row + 1);
                            *c_col1.add(row + 2) = alpha * c21 + beta * *c_col1.add(row + 2);
                            *c_col1.add(row + 3) = alpha * c31 + beta * *c_col1.add(row + 3);
                            *c_col2.add(row) = alpha * c02 + beta * *c_col2.add(row);
                            *c_col2.add(row + 1) = alpha * c12 + beta * *c_col2.add(row + 1);
                            *c_col2.add(row + 2) = alpha * c22 + beta * *c_col2.add(row + 2);
                            *c_col2.add(row + 3) = alpha * c32 + beta * *c_col2.add(row + 3);
                            *c_col3.add(row) = alpha * c03 + beta * *c_col3.add(row);
                            *c_col3.add(row + 1) = alpha * c13 + beta * *c_col3.add(row + 1);
                            *c_col3.add(row + 2) = alpha * c23 + beta * *c_col3.add(row + 2);
                            *c_col3.add(row + 3) = alpha * c33 + beta * *c_col3.add(row + 3);
                        }
                        row += 4;
                    }

                    while row < m {
                        let mut c0 = 0.0; let mut c1 = 0.0; let mut c2 = 0.0; let mut c3 = 0.0;
                        for k in 0..k_dim {
                            let a_val = *a_ptr.add(k * a_cs + row);
                            let k_off = k * b_rs;
                            c0 += a_val * *b_col0.add(k_off);
                            c1 += a_val * *b_col1.add(k_off);
                            c2 += a_val * *b_col2.add(k_off);
                            c3 += a_val * *b_col3.add(k_off);
                        }
                        if beta == 0.0 {
                            *c_col0.add(row) = alpha * c0; *c_col1.add(row) = alpha * c1;
                            *c_col2.add(row) = alpha * c2; *c_col3.add(row) = alpha * c3;
                        } else {
                            *c_col0.add(row) = alpha * c0 + beta * *c_col0.add(row);
                            *c_col1.add(row) = alpha * c1 + beta * *c_col1.add(row);
                            *c_col2.add(row) = alpha * c2 + beta * *c_col2.add(row);
                            *c_col3.add(row) = alpha * c3 + beta * *c_col3.add(row);
                        }
                        row += 1;
                    }

                    col += 4;
                }

                // Remaining columns (n % 4) using 4-Row register strip
                while col < n {
                    let b_col = b_ptr.add(col * b_cs);
                    let c_col = c_ptr.add(col * c_cs);

                    let mut row = 0;
                    while row + 3 < m {
                        let mut c0 = 0.0; let mut c1 = 0.0; let mut c2 = 0.0; let mut c3 = 0.0;
                        for k in 0..k_dim {
                            let a_k = a_ptr.add(k * a_cs + row);
                            let b_val = *b_col.add(k * b_rs);
                            c0 += *a_k * b_val;        c1 += *a_k.add(1) * b_val;
                            c2 += *a_k.add(2) * b_val; c3 += *a_k.add(3) * b_val;
                        }
                        if beta == 0.0 {
                            *c_col.add(row) = alpha * c0; *c_col.add(row + 1) = alpha * c1;
                            *c_col.add(row + 2) = alpha * c2; *c_col.add(row + 3) = alpha * c3;
                        } else {
                            *c_col.add(row) = alpha * c0 + beta * *c_col.add(row);
                            *c_col.add(row + 1) = alpha * c1 + beta * *c_col.add(row + 1);
                            *c_col.add(row + 2) = alpha * c2 + beta * *c_col.add(row + 2);
                            *c_col.add(row + 3) = alpha * c3 + beta * *c_col.add(row + 3);
                        }
                        row += 4;
                    }

                    while row < m {
                        let mut sum = 0.0;
                        for k in 0..k_dim {
                            sum += *a_ptr.add(k * a_cs + row) * *b_col.add(k * b_rs);
                        }
                        if beta == 0.0 {
                            *c_col.add(row) = alpha * sum;
                        } else {
                            *c_col.add(row) = alpha * sum + beta * *c_col.add(row);
                        }
                        row += 1;
                    }

                    col += 1;
                }
            }
        } else {
            unsafe {
                for col in 0..n {
                    let b_col = b_ptr.add(col * b_cs);
                    let c_col = c_ptr.add(col * c_cs);
                    for row in 0..m {
                        let a_row = a_ptr.add(row * a_rs);
                        let mut sum = 0.0;
                        for k in 0..k_dim {
                            sum += *a_row.add(k * a_cs) * *b_col.add(k * b_rs);
                        }
                        let c_elem = c_col.add(row * c_rs);
                        if beta == 0.0 {
                            *c_elem = alpha * sum;
                        } else {
                            *c_elem = alpha * sum + beta * *c_elem;
                        }
                    }
                }
            }
        }
    }

    /// ## Zero-Allocation GEMM (`C = alpha * A * B + beta * C`)
    #[inline(always)]
    pub fn gemm<R1, C1, S1, R2, C2, S2, R3, C3, S3>(
        c: &mut Matrix<f64, R3, C3, S3>,
        alpha: f64,
        a: &Matrix<f64, R1, C1, S1>,
        b: &Matrix<f64, R2, C2, S2>,
        beta: f64,
    ) where
        R1: Dim, C1: Dim, S1: nalgebra::RawStorage<f64, R1, C1>,
        R2: Dim, C2: Dim, S2: nalgebra::RawStorage<f64, R2, C2>,
        R3: Dim, C3: Dim, S3: RawStorageMut<f64, R3, C3>,
    {
        debug_assert_eq!(b.nrows(), a.ncols(), "InPlaceGemm inner dimension mismatch");
        debug_assert_eq!(c.nrows(), a.nrows(), "InPlaceGemm output row dimension mismatch");
        debug_assert_eq!(c.ncols(), b.ncols(), "InPlaceGemm output col dimension mismatch");

        let (a_rs, a_cs) = a.strides();
        let (b_rs, b_cs) = b.strides();
        let (c_rs, c_cs) = c.strides();

        unsafe {
            Self::gemm_raw(
                a.nrows(), a.ncols(), b.ncols(),
                alpha, a.as_ptr(), a_rs, a_cs,
                b.as_ptr(), b_rs, b_cs,
                beta, c.as_mut_ptr(), c_rs, c_cs,
            );
        }
    }

    /// ## Zero-Allocation Fused Transpose GEMM (`C = alpha * A * B^T + beta * C`)
    #[inline(always)]
    pub fn gemm_bt<R1, C1, S1, R2, C2, S2, R3, C3, S3>(
        c: &mut Matrix<f64, R3, C3, S3>,
        alpha: f64,
        a: &Matrix<f64, R1, C1, S1>,
        b: &Matrix<f64, R2, C2, S2>,
        beta: f64,
    ) where
        R1: Dim, C1: Dim, S1: nalgebra::RawStorage<f64, R1, C1>,
        R2: Dim, C2: Dim, S2: nalgebra::RawStorage<f64, R2, C2>,
        R3: Dim, C3: Dim, S3: RawStorageMut<f64, R3, C3>,
    {
        debug_assert_eq!(b.ncols(), a.ncols(), "InPlaceGemm::gemm_bt inner dimension mismatch");
        debug_assert_eq!(c.nrows(), a.nrows(), "InPlaceGemm::gemm_bt output row dimension mismatch");
        debug_assert_eq!(c.ncols(), b.nrows(), "InPlaceGemm::gemm_bt output col dimension mismatch");

        let (a_rs, a_cs) = a.strides();
        let (b_rs, b_cs) = b.strides();
        let (c_rs, c_cs) = c.strides();

        unsafe {
            Self::gemm_raw(
                a.nrows(), a.ncols(), b.nrows(),
                alpha, a.as_ptr(), a_rs, a_cs,
                b.as_ptr(), b_cs, b_rs,
                beta, c.as_mut_ptr(), c_rs, c_cs,
            );
        }
    }

    #[inline(always)]
    pub fn gemm_bt_sym<R1, C1, S1, R2, C2, S2, R3, C3, S3>(
        c: &mut Matrix<f64, R3, C3, S3>,
        alpha: f64,
        a: &Matrix<f64, R1, C1, S1>,
        b: &Matrix<f64, R2, C2, S2>,
        beta: f64,
    ) where
        R1: Dim, C1: Dim, S1: nalgebra::RawStorage<f64, R1, C1>,
        R2: Dim, C2: Dim, S2: nalgebra::RawStorage<f64, R2, C2>,
        R3: Dim, C3: Dim, S3: RawStorageMut<f64, R3, C3>,
    {
        let n = a.nrows();
        let k_dim = a.ncols();

        debug_assert_eq!(b.nrows(), n, "InPlaceGemm::gemm_bt_sym square dimension mismatch");
        debug_assert_eq!(b.ncols(), k_dim, "InPlaceGemm::gemm_bt_sym inner dimension mismatch");
        debug_assert_eq!(c.nrows(), n, "InPlaceGemm::gemm_bt_sym output row mismatch");
        debug_assert_eq!(c.ncols(), n, "InPlaceGemm::gemm_bt_sym output col mismatch");

        if n == 0 {
            return;
        }

        let (a_rs, a_cs) = a.strides();
        let (b_rs, b_cs) = b.strides();
        let (c_rs, c_cs) = c.strides();

        let a_ptr = a.as_ptr();
        let b_ptr = b.as_ptr();
        let c_ptr = c.as_mut_ptr();

        // B^T has row_stride = b_cs, col_stride = b_rs
        let bt_rs = b_cs;
        let bt_cs = b_rs;

        unsafe {
            let mut col = 0;

            // Process 4 columns at a time strictly on and below the diagonal (`row >= col`)
            while col + 3 < n {
                let bt_col0 = b_ptr.add(col * bt_cs);
                let bt_col1 = b_ptr.add((col + 1) * bt_cs);
                let bt_col2 = b_ptr.add((col + 2) * bt_cs);
                let bt_col3 = b_ptr.add((col + 3) * bt_cs);

                let c_col0 = c_ptr.add(col * c_cs);
                let c_col1 = c_ptr.add((col + 1) * c_cs);
                let c_col2 = c_ptr.add((col + 2) * c_cs);
                let c_col3 = c_ptr.add((col + 3) * c_cs);

                // 4x4 diagonal corner block (`row` in `col..col+4`)
                for r_off in 0..4 {
                    let row = col + r_off;
                    let a_row = a_ptr.add(row * a_rs);
                    for c_off in 0..=r_off {
                        let target_col = col + c_off;
                        let bt_target = b_ptr.add(target_col * bt_cs);
                        let mut sum = 0.0;
                        for k in 0..k_dim {
                            sum += *a_row.add(k * a_cs) * *bt_target.add(k * bt_rs);
                        }
                        let val = if beta == 0.0 {
                            alpha * sum
                        } else {
                            alpha * sum + beta * *c_ptr.add(row * c_rs + target_col * c_cs)
                        };
                        *c_ptr.add(row * c_rs + target_col * c_cs) = val;
                        *c_ptr.add(target_col * c_rs + row * c_cs) = val;
                    }
                }

                // Below the diagonal (`row >= col + 4`) in 4-row register tiles
                let mut row = col + 4;
                if a_rs == 1 && c_rs == 1 {
                    while row + 3 < n {
                        let mut c00 = 0.0; let mut c10 = 0.0; let mut c20 = 0.0; let mut c30 = 0.0;
                        let mut c01 = 0.0; let mut c11 = 0.0; let mut c21 = 0.0; let mut c31 = 0.0;
                        let mut c02 = 0.0; let mut c12 = 0.0; let mut c22 = 0.0; let mut c32 = 0.0;
                        let mut c03 = 0.0; let mut c13 = 0.0; let mut c23 = 0.0; let mut c33 = 0.0;

                        for k in 0..k_dim {
                            let a_k = a_ptr.add(k * a_cs + row);
                            let a0 = *a_k; let a1 = *a_k.add(1); let a2 = *a_k.add(2); let a3 = *a_k.add(3);
                            let k_off = k * bt_rs;
                            let b0 = *bt_col0.add(k_off); let b1 = *bt_col1.add(k_off);
                            let b2 = *bt_col2.add(k_off); let b3 = *bt_col3.add(k_off);

                            c00 += a0 * b0; c10 += a1 * b0; c20 += a2 * b0; c30 += a3 * b0;
                            c01 += a0 * b1; c11 += a1 * b1; c21 += a2 * b1; c31 += a3 * b1;
                            c02 += a0 * b2; c12 += a1 * b2; c22 += a2 * b2; c32 += a3 * b2;
                            c03 += a0 * b3; c13 += a1 * b3; c23 += a2 * b3; c33 += a3 * b3;
                        }

                        let vals0 = [c00, c10, c20, c30];
                        let vals1 = [c01, c11, c21, c31];
                        let vals2 = [c02, c12, c22, c32];
                        let vals3 = [c03, c13, c23, c33];

                        for i in 0..4 {
                            let r = row + i;
                            let v0 = if beta == 0.0 { alpha * vals0[i] } else { alpha * vals0[i] + beta * *c_col0.add(r) };
                            let v1 = if beta == 0.0 { alpha * vals1[i] } else { alpha * vals1[i] + beta * *c_col1.add(r) };
                            let v2 = if beta == 0.0 { alpha * vals2[i] } else { alpha * vals2[i] + beta * *c_col2.add(r) };
                            let v3 = if beta == 0.0 { alpha * vals3[i] } else { alpha * vals3[i] + beta * *c_col3.add(r) };

                            *c_col0.add(r) = v0; *c_ptr.add(col + r * c_cs) = v0;
                            *c_col1.add(r) = v1; *c_ptr.add((col + 1) + r * c_cs) = v1;
                            *c_col2.add(r) = v2; *c_ptr.add((col + 2) + r * c_cs) = v2;
                            *c_col3.add(r) = v3; *c_ptr.add((col + 3) + r * c_cs) = v3;
                        }

                        row += 4;
                    }
                }

                // Remaining rows (`row < n`) for the 4 active columns
                while row < n {
                    let a_row = a_ptr.add(row * a_rs);
                    let mut c0 = 0.0; let mut c1 = 0.0; let mut c2 = 0.0; let mut c3 = 0.0;
                    for k in 0..k_dim {
                        let a_val = *a_row.add(k * a_cs);
                        let k_off = k * bt_rs;
                        c0 += a_val * *bt_col0.add(k_off);
                        c1 += a_val * *bt_col1.add(k_off);
                        c2 += a_val * *bt_col2.add(k_off);
                        c3 += a_val * *bt_col3.add(k_off);
                    }
                    let v0 = if beta == 0.0 { alpha * c0 } else { alpha * c0 + beta * *c_ptr.add(row * c_rs + col * c_cs) };
                    let v1 = if beta == 0.0 { alpha * c1 } else { alpha * c1 + beta * *c_ptr.add(row * c_rs + (col + 1) * c_cs) };
                    let v2 = if beta == 0.0 { alpha * c2 } else { alpha * c2 + beta * *c_ptr.add(row * c_rs + (col + 2) * c_cs) };
                    let v3 = if beta == 0.0 { alpha * c3 } else { alpha * c3 + beta * *c_ptr.add(row * c_rs + (col + 3) * c_cs) };

                    *c_ptr.add(row * c_rs + col * c_cs) = v0;       *c_ptr.add(col * c_rs + row * c_cs) = v0;
                    *c_ptr.add(row * c_rs + (col + 1) * c_cs) = v1; *c_ptr.add((col + 1) * c_rs + row * c_cs) = v1;
                    *c_ptr.add(row * c_rs + (col + 2) * c_cs) = v2; *c_ptr.add((col + 2) * c_rs + row * c_cs) = v2;
                    *c_ptr.add(row * c_rs + (col + 3) * c_cs) = v3; *c_ptr.add((col + 3) * c_rs + row * c_cs) = v3;

                    row += 1;
                }

                col += 4;
            }

            // Trailing columns (`n % 4`) on and below diagonal (`row >= col`)
            while col < n {
                let bt_col = b_ptr.add(col * bt_cs);
                for row in col..n {
                    let a_row = a_ptr.add(row * a_rs);
                    let mut sum = 0.0;
                    for k in 0..k_dim {
                        sum += *a_row.add(k * a_cs) * *bt_col.add(k * bt_rs);
                    }
                    let val = if beta == 0.0 {
                        alpha * sum
                    } else {
                        alpha * sum + beta * *c_ptr.add(row * c_rs + col * c_cs)
                    };
                    *c_ptr.add(row * c_rs + col * c_cs) = val;
                    *c_ptr.add(col * c_rs + row * c_cs) = val;
                }
                col += 1;
            }
        }
    }
}

pub struct InPlaceSymmetricEigen;

impl InPlaceSymmetricEigen {
    /// ## Zero-Allocation Maximum Eigenvalue of a Symmetric Matrix (`lambda_max`)
    /// Diagonalizes `scratch[0..dim, 0..dim]` in-place via cyclic Jacobi rotations
    /// and returns the maximum diagonal eigenvalue with zero heap allocations.
    #[inline]
    pub fn max_eigenvalue(
        scratch: &mut Matrix<f64, Dyn, Dyn, nalgebra::VecStorage<f64, Dyn, Dyn>>,
        dim: usize,
    ) -> Result<f64, FilterError> {
        if scratch.nrows() < dim || scratch.ncols() < dim {
            return Err(FilterError::DimensionMismatch);
        }
        if dim == 0 {
            return Ok(0.0);
        }

        let ptr = scratch.as_mut_ptr();
        let (rs, cs) = scratch.strides();

        unsafe {
            if dim == 1 {
                return Ok(*ptr);
            }
            if dim == 2 {
                let a00 = *ptr;
                let a11 = *ptr.add(rs + cs);
                let a01 = *ptr.add(cs);
                let half_trace = 0.5 * (a00 + a11);
                let radius = 0.5 * (a00 - a11).hypot(2.0 * a01);
                return Ok(half_trace + radius);
            }

            const MAX_SWEEPS: usize = 32;
            const EPSILON: f64 = 1e-12;

            // Fast contiguous column-major path (rs == 1)
            if rs == 1 {
                for sweep in 0..MAX_SWEEPS {
                    // Sum upper-triangular off-diagonal squares
                    let mut off_diag_sq = 0.0;
                    for q in 1..dim {
                        let col_q = ptr.add(q * cs);
                        for p in 0..q {
                            let val = *col_q.add(p);
                            off_diag_sq += val * val;
                        }
                    }

                    let off_norm = off_diag_sq.sqrt();
                    if off_norm <= EPSILON {
                        break;
                    }

                    // Dynamic Rutishauser threshold skips negligible rotations early
                    let threshold = if sweep < 3 {
                        0.2 * off_norm / ((dim * dim) as f64)
                    } else {
                        0.0
                    };

                    for p in 0..(dim - 1) {
                        let col_p = ptr.add(p * cs);
                        let mut a_pp = *col_p.add(p);

                        for q in (p + 1)..dim {
                            let col_q = ptr.add(q * cs);
                            let a_pq = *col_q.add(p);

                            if a_pq.abs() <= threshold || a_pq.abs() <= 1e-15 {
                                continue;
                            }

                            let a_qq = *col_q.add(q);
                            let tau = (a_qq - a_pp) / (2.0 * a_pq);
                            let t = if tau >= 0.0 {
                                1.0 / (tau + (1.0 + tau * tau).sqrt())
                            } else {
                                -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                            };

                            let c = 1.0 / (1.0 + t * t).sqrt();
                            let s = t * c;

                            a_pp -= t * a_pq;
                            *col_p.add(p) = a_pp;
                            *col_q.add(q) = a_qq + t * a_pq;
                            *col_q.add(p) = 0.0;

                            // k in 0..p: both (k, p) and (k, q) are contiguous column slices
                            for k in 0..p {
                                let a_kp = *col_p.add(k);
                                let a_kq = *col_q.add(k);
                                *col_p.add(k) = c * a_kp - s * a_kq;
                                *col_q.add(k) = s * a_kp + c * a_kq;
                            }

                            // k in (p + 1)..q: upper-triangular entries are (p, k) and (k, q)
                            for k in (p + 1)..q {
                                let col_k = ptr.add(k * cs);
                                let a_pk = *col_k.add(p);
                                let a_kq = *col_q.add(k);
                                *col_k.add(p) = c * a_pk - s * a_kq;
                                *col_q.add(k) = s * a_pk + c * a_kq;
                            }

                            // k in (q + 1)..dim: upper-triangular entries are (p, k) and (q, k)
                            for k in (q + 1)..dim {
                                let col_k = ptr.add(k * cs);
                                let a_pk = *col_k.add(p);
                                let a_qk = *col_k.add(q);
                                *col_k.add(p) = c * a_pk - s * a_qk;
                                *col_k.add(q) = s * a_pk + c * a_qk;
                            }
                        }
                    }
                }
            } else {
                // General strided fallback
                for _sweep in 0..MAX_SWEEPS {
                    let mut off_diag_sq = 0.0;
                    for q in 1..dim {
                        for p in 0..q {
                            let val = *ptr.add(p * rs + q * cs);
                            off_diag_sq += val * val;
                        }
                    }
                    if off_diag_sq.sqrt() <= EPSILON {
                        break;
                    }
                    for p in 0..(dim - 1) {
                        for q in (p + 1)..dim {
                            let a_pq = *ptr.add(p * rs + q * cs);
                            if a_pq.abs() <= 1e-15 {
                                continue;
                            }
                            let a_pp = *ptr.add(p * rs + p * cs);
                            let a_qq = *ptr.add(q * rs + q * cs);
                            let tau = (a_qq - a_pp) / (2.0 * a_pq);
                            let t = if tau >= 0.0 {
                                1.0 / (tau + (1.0 + tau * tau).sqrt())
                            } else {
                                -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                            };
                            let c = 1.0 / (1.0 + t * t).sqrt();
                            let s = t * c;

                            *ptr.add(p * rs + p * cs) = a_pp - t * a_pq;
                            *ptr.add(q * rs + q * cs) = a_qq + t * a_pq;
                            *ptr.add(p * rs + q * cs) = 0.0;

                            for k in 0..p {
                                let a_kp = *ptr.add(k * rs + p * cs);
                                let a_kq = *ptr.add(k * rs + q * cs);
                                *ptr.add(k * rs + p * cs) = c * a_kp - s * a_kq;
                                *ptr.add(k * rs + q * cs) = s * a_kp + c * a_kq;
                            }
                            for k in (p + 1)..q {
                                let a_pk = *ptr.add(p * rs + k * cs);
                                let a_kq = *ptr.add(k * rs + q * cs);
                                *ptr.add(p * rs + k * cs) = c * a_pk - s * a_kq;
                                *ptr.add(k * rs + q * cs) = s * a_pk + c * a_kq;
                            }
                            for k in (q + 1)..dim {
                                let a_pk = *ptr.add(p * rs + k * cs);
                                let a_qk = *ptr.add(q * rs + k * cs);
                                *ptr.add(p * rs + k * cs) = c * a_pk - s * a_qk;
                                *ptr.add(q * rs + k * cs) = s * a_pk + c * a_qk;
                            }
                        }
                    }
                }
            }

            let mut max_eig = *ptr;
            for i in 1..dim {
                let val = *ptr.add(i * (rs + cs));
                if val > max_eig {
                    max_eig = val;
                }
            }
            Ok(max_eig)
        }
    }
}


// OLDER STRAIGHT LINE VERSION 

// use nalgebra::{Matrix, RawStorageMut, Dim, Dyn};
// use crate::lightweight_filter::FilterError;

// pub struct InPlaceLUP;

// impl InPlaceLUP {
//     #[inline(always)]
//     pub fn factorize(
//         scratch: &mut Matrix<f64, Dyn, Dyn, nalgebra::VecStorage<f64, Dyn, Dyn>>, 
//         pivots: &mut [usize], 
//         dim: usize
//     ) -> Result<(), FilterError> {
//         if pivots.len() < dim || scratch.nrows() < dim || scratch.ncols() < dim {
//             return Err(FilterError::DimensionMismatch);
//         }

//         for j in 0..dim {
//             let mut max_val = 0.0;
//             let mut pivot_row = j;
            
//             for i in j..dim {
//                 let val = unsafe { scratch.get_unchecked((i, j)) }.abs();
//                 if val > max_val {
//                     max_val = val;
//                     pivot_row = i;
//                 }
//             }

//             if max_val < 1e-12 {
//                 return Err(FilterError::SingularMatrix);
//             }

//             pivots[j] = pivot_row;

//             if pivot_row != j {
//                 scratch.swap_rows(j, pivot_row);
//             }

//             let pivot_element = unsafe { *scratch.get_unchecked((j, j)) };
//             let inv_pivot = 1.0 / pivot_element; 
            
//             for i in (j + 1)..dim {
//                 unsafe {
//                     *scratch.get_unchecked_mut((i, j)) *= inv_pivot;
//                 }
//             }

//             for k in (j + 1)..dim {
//                 let scratch_j_k = unsafe { *scratch.get_unchecked((j, k)) };
//                 let mut i = j + 1;
                
//                 while i + 3 < dim {
//                     unsafe {
//                         let scale0 = *scratch.get_unchecked((i, j));
//                         let scale1 = *scratch.get_unchecked((i + 1, j));
//                         let scale2 = *scratch.get_unchecked((i + 2, j));
//                         let scale3 = *scratch.get_unchecked((i + 3, j));
                        
//                         *scratch.get_unchecked_mut((i, k)) -= scale0 * scratch_j_k;
//                         *scratch.get_unchecked_mut((i + 1, k)) -= scale1 * scratch_j_k;
//                         *scratch.get_unchecked_mut((i + 2, k)) -= scale2 * scratch_j_k;
//                         *scratch.get_unchecked_mut((i + 3, k)) -= scale3 * scratch_j_k;
//                     }
//                     i += 4;
//                 }

//                 while i < dim {
//                     unsafe {
//                         let scale = *scratch.get_unchecked((i, j));
//                         *scratch.get_unchecked_mut((i, k)) -= scale * scratch_j_k;
//                     }
//                     i += 1;
//                 }
//             }
//         }
//         Ok(())
//     }

//     #[inline(always)]
//     pub fn solve_vector<R, C, S>(
//         scratch: &Matrix<f64, Dyn, Dyn, nalgebra::VecStorage<f64, Dyn, Dyn>>, 
//         pivots: &[usize], 
//         dim: usize, 
//         rhs_vector: &mut Matrix<f64, R, C, S>
//     ) where
//         R: Dim,
//         C: Dim,
//         S: RawStorageMut<f64, R, C>,
//     {
//         for j in 0..dim {
//             let p_row = pivots[j];
//             if p_row != j {
//                 rhs_vector.swap_rows(j, p_row);
//             }
//         }

//         for i in 0..dim {
//             let mut sum = 0.0;
//             let mut j = 0;
            
//             while j + 3 < i {
//                 unsafe {
//                     sum += *scratch.get_unchecked((i, j)) * *rhs_vector.get_unchecked((j, 0));
//                     sum += *scratch.get_unchecked((i, j + 1)) * *rhs_vector.get_unchecked((j + 1, 0));
//                     sum += *scratch.get_unchecked((i, j + 2)) * *rhs_vector.get_unchecked((j + 2, 0));
//                     sum += *scratch.get_unchecked((i, j + 3)) * *rhs_vector.get_unchecked((j + 3, 0));
//                 }
//                 j += 4;
//             }
//             while j < i {
//                 unsafe {
//                     sum += *scratch.get_unchecked((i, j)) * *rhs_vector.get_unchecked((j, 0));
//                 }
//                 j += 1;
//             }
//             unsafe {
//                 *rhs_vector.get_unchecked_mut((i, 0)) -= sum;
//             }
//         }

//         for i in (0..dim).rev() {
//             let mut sum = 0.0;
//             let mut j = i + 1;
            
//             while j + 3 < dim {
//                 unsafe {
//                     sum += *scratch.get_unchecked((i, j)) * *rhs_vector.get_unchecked((j, 0));
//                     sum += *scratch.get_unchecked((i, j + 1)) * *rhs_vector.get_unchecked((j + 1, 0));
//                     sum += *scratch.get_unchecked((i, j + 2)) * *rhs_vector.get_unchecked((j + 2, 0));
//                     sum += *scratch.get_unchecked((i, j + 3)) * *rhs_vector.get_unchecked((j + 3, 0));
//                 }
//                 j += 4;
//             }
//             while j < dim {
//                 unsafe {
//                     sum += *scratch.get_unchecked((i, j)) * *rhs_vector.get_unchecked((j, 0));
//                 }
//                 j += 1;
//             }
//             unsafe {
//                 *rhs_vector.get_unchecked_mut((i, 0)) -= sum;
//                 *rhs_vector.get_unchecked_mut((i, 0)) /= *scratch.get_unchecked((i, i));
//             }
//         }
//     }

//     #[inline(always)]
//     pub fn solve_matrix<R, C, S>(
//         scratch: &Matrix<f64, Dyn, Dyn, nalgebra::VecStorage<f64, Dyn, Dyn>>, 
//         pivots: &[usize], 
//         dim: usize, 
//         rhs_matrix: &mut Matrix<f64, R, C, S>
//     ) where
//         R: Dim,
//         C: Dim,
//         S: RawStorageMut<f64, R, C>,
//     {
//         let n_cols = rhs_matrix.ncols();
//         for col in 0..n_cols {
//             let mut col_view = rhs_matrix.column_mut(col);
//             Self::solve_vector(scratch, pivots, dim, &mut col_view);
//         }
//     }
// }
