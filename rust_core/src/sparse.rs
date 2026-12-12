//! Sparse direct solver for power-flow Jacobians / state-estimation gain matrices: reverse Cuthill-McKee ordering followed by a
//! left-looking (Gilbert-Peierls style) LU with partial pivoting. Transmission networks are near-planar and sparse, so fill-in stays
//! small and 100,000-bus Jacobians (200,000 unknowns) factor in well under a second. Dense meshes with huge fill are NOT its target:
//! use the BiCGSTAB solver (or SuiteSparse/KLU) there.
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::cmp::Reverse;
use std::collections::BinaryHeap;

fn rcm(n: usize, rp: &[usize], ci: &[usize]) -> Vec<usize> {
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for r in 0..n {
        for &c in &ci[rp[r]..rp[r + 1]] {
            if c != r {
                adj[r].push(c);
                adj[c].push(r);
            }
        }
    }
    for a in adj.iter_mut() {
        a.sort_unstable();
        a.dedup();
    }
    let deg: Vec<usize> = adj.iter().map(|a| a.len()).collect();
    let mut seen = vec![false; n];
    let mut order = Vec::with_capacity(n);
    let mut starts: Vec<usize> = (0..n).collect();
    starts.sort_by_key(|&i| deg[i]);
    for s in starts {
        if seen[s] {
            continue;
        }
        seen[s] = true;
        let mut head = order.len();
        order.push(s);
        while head < order.len() {
            let u = order[head];
            head += 1;
            let mut nb: Vec<usize> = adj[u].iter().copied().filter(|&v| !seen[v]).collect();
            nb.sort_by_key(|&v| deg[v]);
            for v in nb {
                seen[v] = true;
                order.push(v);
            }
        }
    }
    order.reverse();
    order
}

#[pyfunction]
pub fn solve_csr_lu(
    values: Vec<f64>,
    cols: Vec<i64>,
    row_ptr: Vec<i64>,
    rhs: Vec<f64>,
) -> PyResult<Vec<f64>> {
    let n = rhs.len();
    if n == 0
        || row_ptr.len() != n + 1
        || values.len() != cols.len()
        || row_ptr[0] != 0
        || row_ptr[n] as usize != values.len()
    {
        return Err(PyValueError::new_err("invalid CSR dimensions"));
    }
    if row_ptr.windows(2).any(|w| w[0] > w[1]) || cols.iter().any(|&c| c < 0 || c as usize >= n) {
        return Err(PyValueError::new_err("invalid CSR indices"));
    }
    if values.iter().chain(rhs.iter()).any(|x| !x.is_finite()) {
        return Err(PyValueError::new_err("CSR matrix and rhs must be finite"));
    }
    let rp: Vec<usize> = row_ptr.iter().map(|&x| x as usize).collect();
    let ci: Vec<usize> = cols.iter().map(|&x| x as usize).collect();
    lu_solve(n, &rp, &ci, &values, &rhs, 1e-300).map_err(PyValueError::new_err)
}

/// Solve A x = b for a square CSR matrix (already validated). `pivot_tol` is the absolute pivot magnitude below which the
/// matrix is declared singular (the Newton/WLS callers pass a tolerance relative to the matrix scale).
pub fn lu_solve(
    n: usize,
    rp: &[usize],
    ci: &[usize],
    values: &[f64],
    rhs: &[f64],
    pivot_tol: f64,
) -> Result<Vec<f64>, String> {
    let perm = rcm(n, rp, ci);
    let mut inv = vec![0usize; n];
    for (k, &p) in perm.iter().enumerate() {
        inv[p] = k;
    }
    // B = A[perm][:, perm] in CSC: column j of B = column perm[j] of A with rows mapped through inv.
    let mut cnt = vec![0usize; n + 1];
    for &c in ci {
        cnt[inv[c] + 1] += 1;
    }
    for j in 0..n {
        cnt[j + 1] += cnt[j];
    }
    let mut fill = cnt.clone();
    let mut brow = vec![0usize; ci.len()];
    let mut bval = vec![0.0f64; ci.len()];
    for r in 0..n {
        for k in rp[r]..rp[r + 1] {
            let j = inv[ci[k]];
            brow[fill[j]] = inv[r];
            bval[fill[j]] = values[k];
            fill[j] += 1;
        }
    }
    // LU
    let mut pinv = vec![usize::MAX; n];
    let mut prow = vec![0usize; n];
    let mut lcol: Vec<Vec<(usize, f64)>> = Vec::with_capacity(n);
    let mut ucol: Vec<Vec<(usize, f64)>> = Vec::with_capacity(n);
    let mut udiag = vec![0.0f64; n];
    let mut x = vec![0.0f64; n];
    let mut touched = vec![false; n];
    let mut inheap = vec![false; n];
    for j in 0..n {
        let mut pat: Vec<usize> = Vec::new();
        let mut heap: BinaryHeap<Reverse<usize>> = BinaryHeap::new();
        for k in cnt[j]..cnt[j + 1] {
            let r = brow[k];
            x[r] += bval[k];
            if !touched[r] {
                touched[r] = true;
                pat.push(r);
                if pinv[r] != usize::MAX && !inheap[pinv[r]] {
                    inheap[pinv[r]] = true;
                    heap.push(Reverse(pinv[r]));
                }
            }
        }
        let mut ucj: Vec<(usize, f64)> = Vec::new();
        while let Some(Reverse(k)) = heap.pop() {
            inheap[k] = false;
            let xk = x[prow[k]];
            ucj.push((k, xk));
            if xk != 0.0 {
                for &(i, l) in &lcol[k] {
                    x[i] -= l * xk;
                    if !touched[i] {
                        touched[i] = true;
                        pat.push(i);
                        if pinv[i] != usize::MAX && !inheap[pinv[i]] {
                            inheap[pinv[i]] = true;
                            heap.push(Reverse(pinv[i]));
                        }
                    }
                }
            }
        }
        let (mut best, mut bv) = (usize::MAX, 0.0f64);
        for &r in &pat {
            if pinv[r] == usize::MAX && x[r].abs() > bv {
                bv = x[r].abs();
                best = r;
            }
        }
        if best == usize::MAX || bv < pivot_tol.max(1e-300) {
            return Err("singular matrix".to_string());
        }
        let piv = x[best];
        pinv[best] = j;
        prow[j] = best;
        udiag[j] = piv;
        let mut lcj = Vec::new();
        for &r in &pat {
            if pinv[r] == usize::MAX && x[r] != 0.0 {
                lcj.push((r, x[r] / piv));
            }
        }
        lcol.push(lcj);
        ucol.push(ucj);
        for &r in &pat {
            x[r] = 0.0;
            touched[r] = false;
        }
    }
    // solve B z = b_perm
    let mut y: Vec<f64> = (0..n).map(|i| rhs[perm[i]]).collect();
    let mut z = vec![0.0f64; n];
    for k in 0..n {
        let xk = y[prow[k]];
        z[k] = xk;
        if xk != 0.0 {
            for &(i, l) in &lcol[k] {
                y[i] -= l * xk;
            }
        }
    }
    for k in (0..n).rev() {
        z[k] /= udiag[k];
        let zk = z[k];
        if zk != 0.0 {
            for &(r, u) in &ucol[k] {
                z[r] -= u * zk;
            }
        }
    }
    let mut out = vec![0.0f64; n];
    for j in 0..n {
        out[perm[j]] = z[j];
    }
    if out.iter().any(|v| !v.is_finite()) {
        return Err("non-finite solution".to_string());
    }
    Ok(out)
}
