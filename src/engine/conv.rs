//! Depthwise causal convolution. Each row reads the unmodified projection
//! and the state at chunk entry. Only the final three samples need saving.
use super::*;
pub(super) fn run(
    x: &[f32],
    w: &[f32],
    state: &mut [f32],
    y: &mut [f32],
    c: usize,
    k: usize,
    stride: usize,
) {
    let n = y.len() / c;
    assert!(n > 0 && stride >= c && n * stride == x.len() && n * c == y.len());
    if k != 4 {
        for (input, out) in x.chunks_exact(stride).zip(y.chunks_exact_mut(c)) {
            ops::ssm_conv_silu(&input[..c], w, state, out, c, k);
        }
        return;
    }
    let hist = state.as_chunks_mut::<3>().0;
    let weights = w.as_chunks::<4>().0;
    assert_eq!(hist.len(), c);
    assert_eq!(weights.len(), c);
    let single =
        |s: &[f32; 3], w: &[f32; 4], a: f32| s[0] * w[0] + s[1] * w[1] + s[2] * w[2] + a * w[3];
    if n == 1 {
        for i in 0..c {
            let s = &mut hist[i];
            y[i] = single(s, &weights[i], x[i]);
            *s = [s[1], s[2], x[i]];
        }
        activate(y);
        return;
    }
    let row = |(t, out): (usize, &mut [f32])| {
        let off = t * stride;
        if t >= 3 {
            let (a, b, d, e) = (
                &x[off - stride * 3..][..c],
                &x[off - stride * 2..][..c],
                &x[off - stride..][..c],
                &x[off..off + c],
            );
            for i in 0..c {
                let z = weights[i];
                out[i] = a[i] * z[0] + b[i] * z[1] + d[i] * z[2] + e[i] * z[3];
            }
        } else {
            for i in 0..c {
                let s = match t {
                    0 => hist[i],
                    1 => [hist[i][1], hist[i][2], x[i]],
                    _ => [hist[i][2], x[i], x[i + stride]],
                };
                out[i] = single(&s, &weights[i], x[i + off]);
            }
        }
        activate(out);
    };
    y.par_chunks_exact_mut(c).enumerate().for_each(row);
    let off = (n - 1) * stride;
    for (i, s) in hist.iter_mut().enumerate() {
        *s = [
            if n == 2 {
                s[2]
            } else {
                x[off + i - 2 * stride]
            },
            x[off + i - stride],
            x[off + i],
        ];
    }
}

#[inline]
fn activate(row: &mut [f32]) {
    for v in row {
        *v /= 1. + activation::exp(-*v);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn conv4_over_chunk_boundaries_matches_scalar() {
        let c = 33;
        let stride = 45;
        let w: Vec<_> = (0..c * 4).map(|i| (i as f32 * 0.07).cos()).collect();
        let mut state = vec![0.; c * 3];
        let mut reference = state.clone();
        for n in [1, 2, 1, 3, 4, 37, 128, 2, 1] {
            let x: Vec<_> = (0..stride * n)
                .map(|i| ((i + 11 * n) as f32 * 0.013).sin())
                .collect();
            let mut y = vec![0.; n * c];
            let mut expected = y.clone();
            run(&x, &w, &mut state, &mut y, c, 4, stride);
            for (a, b) in x.chunks_exact(stride).zip(expected.chunks_exact_mut(c)) {
                ops::ssm_conv_silu(&a[..c], &w, &mut reference, b, c, 4);
            }
            for (a, b) in y.iter().zip(expected) {
                assert!((a - b).abs() <= 3e-7 * b.abs() + 1e-8);
            }
            assert_eq!(state, reference);
        }
    }
}
