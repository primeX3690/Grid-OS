use numpy::{PyArrayMethods, PyReadonlyArray1};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

mod edge;
mod license;
mod protocols;
mod sparse;
mod thermal;

fn validate_csr(values: &[f64], col_indices: &[i64], row_ptr: &[i64], rhs: &[f64]) -> PyResult<usize> {
    let n = rhs.len();
    if row_ptr.len() != n + 1
        || row_ptr.first() != Some(&0)
        || row_ptr.last().copied() != Some(values.len() as i64)
        || values.len() != col_indices.len()
    {
        return Err(PyValueError::new_err("invalid CSR dimensions"));
    }
    if row_ptr.windows(2).any(|w| w[0] < 0 || w[0] > w[1])
        || col_indices.iter().any(|&col| col < 0 || col as usize >= n)
    {
        return Err(PyValueError::new_err("invalid CSR indices"));
    }
    if values.iter().chain(rhs.iter()).any(|x| !x.is_finite()) {
        return Err(PyValueError::new_err("CSR matrix and rhs must be finite"));
    }
    Ok(n)
}

fn csr_matvec(values: &[f64], cols: &[i64], row_ptr: &[i64], x: &[f64], out: &mut [f64]) {
    for row in 0..x.len() {
        let start = row_ptr[row] as usize;
        let end = row_ptr[row + 1] as usize;
        let mut sum = 0.0;
        for idx in start..end {
            sum += values[idx] * x[cols[idx] as usize];
        }
        out[row] = sum;
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

#[pyfunction]
fn solve_csr_bicgstab<'py>(
    values: PyReadonlyArray1<'py, f64>,
    col_indices: PyReadonlyArray1<'py, i64>,
    row_ptr: PyReadonlyArray1<'py, i64>,
    rhs: PyReadonlyArray1<'py, f64>,
    tolerance: f64,
    max_iter: usize,
) -> PyResult<Vec<f64>> {
    let values = values.as_slice()?;
    let cols = col_indices.as_slice()?;
    let row_ptr = row_ptr.as_slice()?;
    let rhs = rhs.as_slice()?;
    let n = validate_csr(values, cols, row_ptr, rhs)?;
    if n == 0 || !tolerance.is_finite() || tolerance <= 0.0 || max_iter == 0 {
        return Err(PyValueError::new_err("invalid iterative solver settings"));
    }

    let mut diagonal = vec![0.0; n];
    for row in 0..n {
        for idx in row_ptr[row] as usize..row_ptr[row + 1] as usize {
            if cols[idx] as usize == row {
                diagonal[row] += values[idx];
            }
        }
        if diagonal[row].abs() <= f64::EPSILON {
            return Err(PyValueError::new_err("CSR matrix has a zero diagonal"));
        }
    }

    let mut x = vec![0.0; n];
    let mut r = rhs.to_vec();
    let r_hat = r.clone();
    let mut p = vec![0.0; n];
    let mut v = vec![0.0; n];
    let mut s = vec![0.0; n];
    let mut t = vec![0.0; n];
    let mut p_hat = vec![0.0; n];
    let mut s_hat = vec![0.0; n];
    let mut rho_old = 1.0;
    let mut alpha = 1.0;
    let mut omega = 1.0;
    let rhs_norm = dot(rhs, rhs).sqrt().max(1.0);
    if dot(&r, &r).sqrt() <= tolerance * rhs_norm {
        return Ok(x);
    }

    for iteration in 0..max_iter {
        let rho = dot(&r_hat, &r);
        if rho.abs() <= f64::MIN_POSITIVE {
            break;
        }
        let beta = if iteration == 0 {
            0.0
        } else {
            (rho / rho_old) * (alpha / omega)
        };
        for i in 0..n {
            p[i] = r[i] + beta * (p[i] - omega * v[i]);
            p_hat[i] = p[i] / diagonal[i];
        }
        csr_matvec(values, cols, row_ptr, &p_hat, &mut v);
        let denom = dot(&r_hat, &v);
        if denom.abs() <= f64::MIN_POSITIVE {
            break;
        }
        alpha = rho / denom;
        for i in 0..n {
            s[i] = r[i] - alpha * v[i];
        }
        if dot(&s, &s).sqrt() <= tolerance * rhs_norm {
            for i in 0..n {
                x[i] += alpha * p_hat[i];
            }
            return Ok(x);
        }
        for i in 0..n {
            s_hat[i] = s[i] / diagonal[i];
        }
        csr_matvec(values, cols, row_ptr, &s_hat, &mut t);
        let tt = dot(&t, &t);
        if tt <= f64::MIN_POSITIVE {
            break;
        }
        omega = dot(&t, &s) / tt;
        if omega.abs() <= f64::MIN_POSITIVE {
            break;
        }
        for i in 0..n {
            x[i] += alpha * p_hat[i] + omega * s_hat[i];
            r[i] = s[i] - omega * t[i];
        }
        if dot(&r, &r).sqrt() <= tolerance * rhs_norm {
            return Ok(x);
        }
        rho_old = rho;
    }
    Err(PyRuntimeError::new_err("BiCGSTAB did not converge; use the Python sparse LU fallback"))
}

#[pyfunction]
fn swinging_door_trend<'py>(
    timestamps: PyReadonlyArray1<'py, f64>,
    values: PyReadonlyArray1<'py, f64>,
    max_error: f64,
) -> PyResult<(Vec<f64>, Vec<f64>)> {
    let ts = timestamps.as_slice()?;
    let ys = values.as_slice()?;
    if ts.len() != ys.len() || !max_error.is_finite() || max_error < 0.0 {
        return Err(PyValueError::new_err("invalid Swinging Door input"));
    }
    if ts.iter().chain(ys.iter()).any(|x| !x.is_finite())
        || ts.windows(2).any(|w| w[0] >= w[1])
    {
        return Err(PyValueError::new_err("timestamps must increase and all values must be finite"));
    }
    if ts.len() < 3 || max_error == 0.0 {
        return Ok((ts.to_vec(), ys.to_vec()));
    }

    let mut out_t = vec![ts[0]];
    let mut out_y = vec![ys[0]];
    let mut anchor = 0usize;
    let mut lower = f64::NEG_INFINITY;
    let mut upper = f64::INFINITY;
    let mut idx = 1usize;
    while idx + 1 < ts.len() {
        let dt = ts[idx] - ts[anchor];
        let low = (ys[idx] - max_error - ys[anchor]) / dt;
        let high = (ys[idx] + max_error - ys[anchor]) / dt;
        if low > upper || high < lower {
            let retained = idx - 1;
            if out_t.last() != Some(&ts[retained]) {
                out_t.push(ts[retained]);
                out_y.push(ys[retained]);
            }
            anchor = retained;
            lower = f64::NEG_INFINITY;
            upper = f64::INFINITY;
            continue;
        }
        lower = lower.max(low);
        upper = upper.min(high);
        idx += 1;
    }
    if out_t.last() != ts.last() {
        out_t.push(*ts.last().expect("non-empty checked by comparison"));
        out_y.push(*ys.last().expect("non-empty checked by comparison"));
    }
    Ok((out_t, out_y))
}

#[pyfunction]
fn interpolate_many<'py>(
    left: PyReadonlyArray1<'py, f64>,
    right: PyReadonlyArray1<'py, f64>,
    ratio: f64,
) -> PyResult<Vec<f64>> {
    let left = left.as_slice()?;
    let right = right.as_slice()?;
    if left.len() != right.len() || !ratio.is_finite() || !(0.0..=1.0).contains(&ratio) {
        return Err(PyValueError::new_err("invalid interpolation inputs"));
    }
    Ok(left.iter().zip(right).map(|(a, b)| a + ratio * (b - a)).collect())
}

#[pyfunction]
fn idmt_trip_time(current_a: f64, pickup_a: f64, tms: f64, curve: &str) -> PyResult<f64> {
    if !current_a.is_finite() || !pickup_a.is_finite() || !tms.is_finite()
        || current_a < 0.0 || pickup_a <= 0.0 || tms <= 0.0
    {
        return Err(PyValueError::new_err("invalid IDMT input"));
    }
    let multiple = current_a / pickup_a;
    if multiple <= 1.0 {
        return Ok(f64::INFINITY);
    }
    let (constant, exponent) = match curve.to_ascii_lowercase().as_str() {
        "standard_inverse" | "si" => (0.14, 0.02),
        "very_inverse" | "vi" => (13.5, 1.0),
        "extremely_inverse" | "ei" => (80.0, 2.0),
        "long_time_inverse" | "li" => (120.0, 1.0),
        _ => return Err(PyValueError::new_err("unsupported IEC inverse curve")),
    };
    Ok(tms * constant / (multiple.powf(exponent) - 1.0))
}

#[pyfunction]
fn breaker_failure_step(
    primary_trip: bool,
    breaker_open: bool,
    current_persists: bool,
    elapsed_s: f64,
    dt: f64,
    failure_time_s: f64,
) -> PyResult<(f64, bool)> {
    if !elapsed_s.is_finite() || !dt.is_finite() || !failure_time_s.is_finite()
        || elapsed_s < 0.0 || dt <= 0.0 || failure_time_s <= 0.0
    {
        return Err(PyValueError::new_err("invalid breaker-failure timing"));
    }
    if !primary_trip || breaker_open || !current_persists {
        return Ok((0.0, false));
    }
    let elapsed = elapsed_s + dt;
    Ok((elapsed, elapsed >= failure_time_s))
}

#[pymodule]
fn gridos_native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(solve_csr_bicgstab, module)?)?;
    module.add_function(wrap_pyfunction!(swinging_door_trend, module)?)?;
    module.add_function(wrap_pyfunction!(interpolate_many, module)?)?;
    module.add_function(wrap_pyfunction!(idmt_trip_time, module)?)?;
    module.add_function(wrap_pyfunction!(breaker_failure_step, module)?)?;
    module.add_function(wrap_pyfunction!(protocols::modbus_decode_frames, module)?)?;
    module.add_function(wrap_pyfunction!(protocols::modbus_encode, module)?)?;
    module.add_function(wrap_pyfunction!(protocols::modbus_registers, module)?)?;
    module.add_function(wrap_pyfunction!(protocols::iec104_split, module)?)?;
    module.add_function(wrap_pyfunction!(protocols::iec104_apci, module)?)?;
    module.add_function(wrap_pyfunction!(protocols::iec104_asdu, module)?)?;
    module.add_function(wrap_pyfunction!(protocols::dnp3_crc, module)?)?;
    module.add_function(wrap_pyfunction!(protocols::dnp3_parse_link, module)?)?;
    module.add_function(wrap_pyfunction!(protocols::c37118_crc, module)?)?;
    module.add_function(wrap_pyfunction!(protocols::c37118_data, module)?)?;
    module.add_function(wrap_pyfunction!(protocols::dlms_decode_data, module)?)?;
    module.add_function(wrap_pyfunction!(thermal::ieee738_ampacity, module)?)?;
    module.add_function(wrap_pyfunction!(thermal::ieee738_conductor_temp, module)?)?;
    module.add_function(wrap_pyfunction!(license::license_verify, module)?)?;
    module.add_function(wrap_pyfunction!(sparse::solve_csr_lu, module)?)?;
    module.add_class::<edge::EdgeRing>()?;
    module.add_class::<edge::StoreForward>()?;
    Ok(())
}
