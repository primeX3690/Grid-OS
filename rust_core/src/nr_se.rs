//! Newton-Raphson Jacobian assembly and weighted-least-squares state estimation in polar coordinates (pure Rust, no Python objects).
//!
//! Formulation (identical to `gridos.l1_twin.powerflow_sparse` / `gridos.l4_ai.state_estimation`):
//!   S = diag(V) conj(Y V)
//!   dS/dθ = j diag(V) conj(diag(I) - Y diag(V))          dS/d|V| = diag(V) conj(Y diag(V/|V|)) + conj(diag(I)) diag(V/|V|)
//! The same element formula gives the branch-flow derivatives with Yf/Yt rows and the from/to bus voltage.
//! J11 = Re dP/dθ, J12 = Re dP/d|V|, J21 = Im dQ/dθ, J22 = Im dQ/d|V| are assembled straight into CSR (no dense n x n anywhere),
//! the Newton step and the WLS gain-matrix step are solved with the RCM + left-looking LU in `sparse.rs`.
use crate::sparse::lu_solve;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct C {
    pub re: f64,
    pub im: f64,
}

impl C {
    pub const fn new(re: f64, im: f64) -> Self {
        C { re, im }
    }
    fn conj(self) -> Self {
        C::new(self.re, -self.im)
    }
    fn mul(self, o: C) -> Self {
        C::new(
            self.re * o.re - self.im * o.im,
            self.re * o.im + self.im * o.re,
        )
    }
    fn add(self, o: C) -> Self {
        C::new(self.re + o.re, self.im + o.im)
    }
    fn sub(self, o: C) -> Self {
        C::new(self.re - o.re, self.im - o.im)
    }
    /// multiply by j
    fn j(self) -> Self {
        C::new(-self.im, self.re)
    }
    pub fn abs(self) -> f64 {
        self.re.hypot(self.im)
    }
    pub fn arg(self) -> f64 {
        self.im.atan2(self.re)
    }
    fn polar(m: f64, a: f64) -> Self {
        C::new(m * a.cos(), m * a.sin())
    }
}

/// Complex CSR matrix borrowed from the caller (scipy layout, split into real/imag value arrays).
pub struct Csr<'a> {
    pub rows: usize,
    pub cols: usize,
    pub re: &'a [f64],
    pub im: &'a [f64],
    pub idx: &'a [usize],
    pub ptr: &'a [usize],
}

impl Csr<'_> {
    pub fn matvec(&self, v: &[C]) -> Vec<C> {
        (0..self.rows)
            .map(|r| {
                let mut s = C::default();
                for p in self.ptr[r]..self.ptr[r + 1] {
                    s = s.add(C::new(self.re[p], self.im[p]).mul(v[self.idx[p]]));
                }
                s
            })
            .collect()
    }
}

/// Validate and convert a complex CSR given as (re, im, indices, indptr).
pub fn check_csr(
    rows: usize,
    cols: usize,
    re: &[f64],
    im: &[f64],
    idx: &[i64],
    ptr: &[i64],
) -> Result<(Vec<usize>, Vec<usize>), String> {
    if ptr.len() != rows + 1
        || re.len() != im.len()
        || re.len() != idx.len()
        || ptr[0] != 0
        || ptr[rows] as usize != re.len()
    {
        return Err("invalid complex CSR dimensions".into());
    }
    if ptr.windows(2).any(|w| w[0] < 0 || w[0] > w[1])
        || idx.iter().any(|&c| c < 0 || c as usize >= cols)
    {
        return Err("invalid complex CSR indices".into());
    }
    if re.iter().chain(im.iter()).any(|x| !x.is_finite()) {
        return Err("admittance values must be finite".into());
    }
    Ok((
        idx.iter().map(|&x| x as usize).collect(),
        ptr.iter().map(|&x| x as usize).collect(),
    ))
}

/// Partial derivatives of one complex power term S_r = V_a conj(I_r), I_r = sum_k M_rk V_k, w.r.t. every bus angle and magnitude.
/// `a` is the bus whose voltage multiplies (the bus itself for an injection, the from/to bus for a branch flow).
/// Writes (bus k, dS/dθ_k, dS/d|V|_k) into `out`, sorted by k, duplicates summed.
fn ds_row(m: &Csr, r: usize, a: usize, v: &[C], vn: &[C], i_r: C, out: &mut Vec<(usize, C, C)>) {
    out.clear();
    let mut self_seen = false;
    for p in m.ptr[r]..m.ptr[r + 1] {
        let k = m.idx[p];
        let y = C::new(m.re[p], m.im[p]);
        let mut d_a = v[a].mul(y.mul(v[k]).conj()).j();
        d_a = C::new(-d_a.re, -d_a.im); // -j V_a conj(M_rk V_k)
        let mut d_m = v[a].mul(y.mul(vn[k]).conj());
        if k == a {
            d_a = d_a.add(v[a].mul(i_r.conj()).j());
            d_m = d_m.add(i_r.conj().mul(vn[a]));
            self_seen = true;
        }
        out.push((k, d_a, d_m));
    }
    if !self_seen {
        out.push((a, v[a].mul(i_r.conj()).j(), i_r.conj().mul(vn[a])));
    }
    out.sort_unstable_by_key(|e| e.0);
    let mut w = 0usize;
    for q in 0..out.len() {
        if w > 0 && out[w - 1].0 == out[q].0 {
            out[w - 1].1 = out[w - 1].1.add(out[q].1);
            out[w - 1].2 = out[w - 1].2.add(out[q].2);
        } else {
            out[w] = out[q];
            w += 1;
        }
    }
    out.truncate(w);
}

fn unit(v: &[C]) -> Vec<C> {
    v.iter()
        .map(|x| {
            let m = x.abs();
            if m > 0.0 {
                C::new(x.re / m, x.im / m)
            } else {
                C::new(1.0, 0.0)
            }
        })
        .collect()
}

/// Real CSR matrix built row by row.
#[derive(Default)]
pub struct RealCsr {
    pub vals: Vec<f64>,
    pub cols: Vec<usize>,
    pub ptr: Vec<usize>,
}

impl RealCsr {
    fn push_row(&mut self, row: &mut [(usize, f64)]) {
        row.sort_unstable_by_key(|e| e.0);
        let mut last = usize::MAX;
        for &(c, x) in row.iter() {
            if c == last {
                *self.vals.last_mut().expect("pushed") += x;
            } else {
                self.cols.push(c);
                self.vals.push(x);
                last = c;
            }
        }
        self.ptr.push(self.cols.len());
    }
}

/// NR Jacobian [[J11, J12], [J21, J22]] in CSR plus the mismatch vector F = [ΔP(pvpq), ΔQ(pq)].
pub fn nr_jacobian(
    y: &Csr,
    v: &[C],
    sspec: &[C],
    pv: &[usize],
    pq: &[usize],
) -> (RealCsr, Vec<f64>) {
    let n = y.rows;
    let pvpq: Vec<usize> = pv.iter().chain(pq.iter()).copied().collect();
    let npvpq = pvpq.len();
    let mut pos_a = vec![usize::MAX; n];
    let mut pos_m = vec![usize::MAX; n];
    for (r, &b) in pvpq.iter().enumerate() {
        pos_a[b] = r;
    }
    for (r, &b) in pq.iter().enumerate() {
        pos_m[b] = r;
    }
    let vn = unit(v);
    let ibus = y.matvec(v);
    let mut jac = RealCsr {
        ptr: vec![0],
        ..Default::default()
    };
    let mut ds = Vec::new();
    let mut row: Vec<(usize, f64)> = Vec::new();
    for imag in [false, true] {
        let buses: &[usize] = if imag { pq } else { &pvpq };
        for &i in buses {
            ds_row(y, i, i, v, &vn, ibus[i], &mut ds);
            row.clear();
            for &(k, da, dm) in &ds {
                let (xa, xm) = if imag { (da.im, dm.im) } else { (da.re, dm.re) };
                if pos_a[k] != usize::MAX {
                    row.push((pos_a[k], xa));
                }
                if pos_m[k] != usize::MAX {
                    row.push((npvpq + pos_m[k], xm));
                }
            }
            jac.push_row(&mut row);
        }
    }
    let mut f = Vec::with_capacity(npvpq + pq.len());
    for &i in &pvpq {
        f.push(v[i].mul(ibus[i].conj()).sub(sspec[i]).re);
    }
    for &i in pq {
        f.push(v[i].mul(ibus[i].conj()).sub(sspec[i]).im);
    }
    (jac, f)
}

pub struct NrOut {
    pub v: Vec<C>,
    pub iterations: usize,
    pub converged: bool,
    pub max_mismatch: f64,
}

/// Full Newton-Raphson inner loop (fixed bus types): same convergence test, update and iteration count as the Python loop.
pub fn nr_solve(
    y: &Csr,
    sspec: &[C],
    v0: &[C],
    pv: &[usize],
    pq: &[usize],
    tol: f64,
    max_iter: usize,
) -> Result<NrOut, String> {
    let npvpq = pv.len() + pq.len();
    let mut v = v0.to_vec();
    for it in 0..=max_iter {
        let iterations = it;
        let (jac, f) = nr_jacobian(y, &v, sspec, pv, pq);
        let max_mis = f.iter().fold(0.0f64, |m, x| m.max(x.abs()));
        if !max_mis.is_finite() {
            return Err("NR diverged (non-finite mismatch)".into());
        }
        if max_mis < tol {
            return Ok(NrOut {
                v,
                iterations,
                converged: true,
                max_mismatch: max_mis,
            });
        }
        if it == max_iter || npvpq == 0 {
            return Ok(NrOut {
                v,
                iterations,
                converged: false,
                max_mismatch: max_mis,
            });
        }
        let rhs: Vec<f64> = f.iter().map(|x| -x).collect();
        let dx = lu_solve(rhs.len(), &jac.ptr, &jac.cols, &jac.vals, &rhs, 1e-300)
            .map_err(|e| format!("singular Jacobian: {e}"))?;
        for (r, &b) in pv.iter().chain(pq.iter()).enumerate() {
            let (m, a) = (v[b].abs(), v[b].arg() + dx[r]);
            v[b] = C::polar(m, a);
        }
        for (r, &b) in pq.iter().enumerate() {
            let (m, a) = (v[b].abs() + dx[npvpq + r], v[b].arg());
            v[b] = C::polar(m, a);
        }
    }
    unreachable!("loop returns on its last iteration")
}

// ------------------------------------------------------------------------------------------------ WLS state estimation
pub const VM: u8 = 0;
pub const VA: u8 = 1;
pub const P: u8 = 2;
pub const Q: u8 = 3;
pub const PF: u8 = 4;
pub const QF: u8 = 5;
pub const PT: u8 = 6;
pub const QT: u8 = 7;

pub struct SeModel<'a> {
    pub y: Csr<'a>,
    pub yf: Csr<'a>,
    pub yt: Csr<'a>,
    pub f: &'a [usize],
    pub t: &'a [usize],
    pub ref_bus: usize,
}

pub struct Meas<'a> {
    pub kind: &'a [u8],
    pub idx: &'a [usize],
    pub z: &'a [f64],
    pub sigma: &'a [f64],
}

impl SeModel<'_> {
    fn n(&self) -> usize {
        self.y.rows
    }
    fn theta_col(&self, bus: usize) -> Option<usize> {
        match bus.cmp(&self.ref_bus) {
            std::cmp::Ordering::Less => Some(bus),
            std::cmp::Ordering::Equal => None,
            std::cmp::Ordering::Greater => Some(bus - 1),
        }
    }

    pub fn check(&self, m: &Meas) -> Result<(), String> {
        let (n, nb) = (self.n(), self.f.len());
        if self.y.cols != n
            || self.yf.rows != nb
            || self.yt.rows != nb
            || self.yf.cols != n
            || self.yt.cols != n
            || self.t.len() != nb
        {
            return Err("inconsistent network dimensions".into());
        }
        if self.ref_bus >= n || self.f.iter().chain(self.t.iter()).any(|&b| b >= n) {
            return Err("bus index out of range".into());
        }
        let k = m.kind.len();
        if m.idx.len() != k || m.z.len() != k || m.sigma.len() != k {
            return Err("measurement arrays differ in length".into());
        }
        for q in 0..k {
            let lim = match m.kind[q] {
                VM | VA | P | Q => n,
                PF | QF | PT | QT => nb,
                _ => return Err(format!("unknown measurement kind code {}", m.kind[q])),
            };
            if m.idx[q] >= lim
                || !m.z[q].is_finite()
                || !m.sigma[q].is_finite()
                || m.sigma[q] <= 0.0
            {
                return Err(format!(
                    "measurement {q} is out of range or has a non-positive sigma"
                ));
            }
        }
        Ok(())
    }

    /// Measurement function h(x) and its Jacobian H (CSR, columns = [θ of non-reference buses, |V| of all buses]).
    pub fn h_and_jac(&self, m: &Meas, v: &[C]) -> (Vec<f64>, RealCsr) {
        let n = self.n();
        let vn = unit(v);
        let ibus = self.y.matvec(v);
        let i_f = self.yf.matvec(v);
        let i_t = self.yt.matvec(v);
        let mut h = Vec::with_capacity(m.kind.len());
        let mut jac = RealCsr {
            ptr: vec![0],
            ..Default::default()
        };
        let mut ds = Vec::new();
        let mut row: Vec<(usize, f64)> = Vec::new();
        for q in 0..m.kind.len() {
            let i = m.idx[q];
            row.clear();
            match m.kind[q] {
                VM => {
                    h.push(v[i].abs());
                    row.push((n - 1 + i, 1.0));
                }
                VA => {
                    h.push(v[i].arg());
                    if let Some(c) = self.theta_col(i) {
                        row.push((c, 1.0));
                    }
                }
                kind => {
                    let (mat, a, cur) = match kind {
                        P | Q => (&self.y, i, ibus[i]),
                        PF | QF => (&self.yf, self.f[i], i_f[i]),
                        _ => (&self.yt, self.t[i], i_t[i]),
                    };
                    let s = v[a].mul(cur.conj());
                    let imag = matches!(kind, Q | QF | QT);
                    h.push(if imag { s.im } else { s.re });
                    ds_row(mat, i, a, v, &vn, cur, &mut ds);
                    for &(k, da, dm) in &ds {
                        let (xa, xm) = if imag { (da.im, dm.im) } else { (da.re, dm.re) };
                        if let Some(c) = self.theta_col(k) {
                            row.push((c, xa));
                        }
                        row.push((n - 1 + k, xm));
                    }
                }
            }
            jac.push_row(&mut row);
        }
        (h, jac)
    }
}

/// Gain matrix G = Hᵀ W H (CSR, symmetric) and gradient Hᵀ W r, via a column-indexed sparse product (no dense nx x nx).
fn gain(hj: &RealCsr, w: &[f64], r: &[f64], nx: usize) -> (RealCsr, Vec<f64>) {
    let nm = w.len();
    // Hᵀ in CSR (= H in CSC)
    let mut cnt = vec![0usize; nx + 1];
    for &c in &hj.cols {
        cnt[c + 1] += 1;
    }
    for c in 0..nx {
        cnt[c + 1] += cnt[c];
    }
    let mut fill = cnt.clone();
    let mut trow = vec![0usize; hj.cols.len()];
    let mut tval = vec![0.0f64; hj.cols.len()];
    let mut grad = vec![0.0f64; nx];
    for k in 0..nm {
        for p in hj.ptr[k]..hj.ptr[k + 1] {
            let c = hj.cols[p];
            trow[fill[c]] = k;
            tval[fill[c]] = hj.vals[p];
            fill[c] += 1;
            grad[c] += hj.vals[p] * w[k] * r[k];
        }
    }
    let mut g = RealCsr {
        ptr: vec![0],
        ..Default::default()
    };
    let mut acc = vec![0.0f64; nx];
    let mut mark = vec![usize::MAX; nx];
    let mut pat: Vec<usize> = Vec::new();
    for a in 0..nx {
        pat.clear();
        for p in cnt[a]..cnt[a + 1] {
            let (k, hka) = (trow[p], tval[p]);
            let s = w[k] * hka;
            for q in hj.ptr[k]..hj.ptr[k + 1] {
                let b = hj.cols[q];
                if mark[b] != a {
                    mark[b] = a;
                    acc[b] = 0.0;
                    pat.push(b);
                }
                acc[b] += s * hj.vals[q];
            }
        }
        pat.sort_unstable();
        for &b in &pat {
            g.cols.push(b);
            g.vals.push(acc[b]);
        }
        g.ptr.push(g.cols.len());
    }
    (g, grad)
}

pub struct SeOut {
    pub v: Vec<C>,
    pub converged: bool,
    pub iterations: usize,
}

/// Gauss-Newton WLS from a flat start. Err("unobservable: ...") when the gain matrix is (numerically) singular.
pub fn wls_solve(model: &SeModel, m: &Meas, max_iter: usize, tol: f64) -> Result<SeOut, String> {
    model.check(m)?;
    let n = model.n();
    let nx = 2 * n - 1;
    if m.kind.len() < nx {
        return Err(format!(
            "unobservable: {} measurements for {} states",
            m.kind.len(),
            nx
        ));
    }
    let w: Vec<f64> = m.sigma.iter().map(|s| 1.0 / (s * s)).collect();
    let mut va = vec![0.0f64; n];
    let mut vm = vec![1.0f64; n];
    let build =
        |va: &[f64], vm: &[f64]| -> Vec<C> { (0..n).map(|i| C::polar(vm[i], va[i])).collect() };
    for it in 1..=max_iter {
        let v = build(&va, &vm);
        let (h, hj) = model.h_and_jac(m, &v);
        let r: Vec<f64> = m.z.iter().zip(&h).map(|(z, hv)| z - hv).collect();
        let (g, grad) = gain(&hj, &w, &r, nx);
        let mut scale = 0.0f64;
        for row in 0..nx {
            let mut diag = 0.0;
            for p in g.ptr[row]..g.ptr[row + 1] {
                scale = scale.max(g.vals[p].abs());
                if g.cols[p] == row {
                    diag = g.vals[p];
                }
            }
            if diag <= 0.0 {
                return Err(format!(
                    "unobservable: state {row} has no measurement sensitivity"
                ));
            }
        }
        let dx = lu_solve(nx, &g.ptr, &g.cols, &g.vals, &grad, 1e-11 * scale)
            .map_err(|e| format!("unobservable: gain matrix {e}"))?;
        let mut step = 0.0f64;
        for (b, va_b) in va.iter_mut().enumerate() {
            if let Some(c) = model.theta_col(b) {
                *va_b += dx[c];
                step = step.max(dx[c].abs());
            }
        }
        for (b, vm_b) in vm.iter_mut().enumerate() {
            *vm_b += dx[n - 1 + b];
            step = step.max(dx[n - 1 + b].abs());
        }
        if !step.is_finite() {
            return Err("WLS diverged (non-finite step)".into());
        }
        if step < tol {
            return Ok(SeOut {
                v: build(&va, &vm),
                converged: true,
                iterations: it,
            });
        }
    }
    Ok(SeOut {
        v: build(&va, &vm),
        converged: false,
        iterations: max_iter,
    })
}
