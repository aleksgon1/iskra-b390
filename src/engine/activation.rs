//! Range-reduced exp for gates. Evaluate in f64 so the error of the
//! polynomial on [-ln(2)/2, ln(2)/2] stays far below one f32 ulp.
//! Attention scores, router probabilities and state decays keep libm.
#[inline(always)]
pub(super) fn exp(x: f32) -> f32 {
    const SHIFT: f64 = 6755399441055744.; // 1.5 * 2^52
    let x = (x as f64).clamp(-104., 89.);
    let bits = x.mul_add(std::f64::consts::LOG2_E, SHIFT);
    let n = bits - SHIFT;
    let scale = f64::from_bits(bits.to_bits().wrapping_add(1023) << 52);
    let r = n.mul_add(-std::f64::consts::LN_2, x);
    let z = r * r;
    // Split the two dependency chains for superscalar execution.
    let ev = (1f64 / 3628800.)
        .mul_add(z, 1. / 40320.)
        .mul_add(z, 1. / 720.)
        .mul_add(z, 1. / 24.)
        .mul_add(z, 0.5)
        .mul_add(z, 1.);
    let odd = (1f64 / 39916800.)
        .mul_add(z, 1. / 362880.)
        .mul_add(z, 1. / 5040.)
        .mul_add(z, 1. / 120.)
        .mul_add(z, 1. / 6.)
        .mul_add(z, 1.);
    (r.mul_add(odd, ev) * scale) as f32
}

#[inline]
pub(super) fn swiglu(gate: &[f32], up: &[f32], out: &mut [f32]) {
    for ((o, &g), &u) in out.iter_mut().zip(gate).zip(up) {
        *o = g / (1. + exp(-g)) * u;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exp_rounded_to_f32() {
        for i in -110000..96000 {
            let x = i as f32 / 1000.;
            let reference = (x as f64).exp() as f32;
            let result = exp(x);
            assert!(
                reference.to_bits().abs_diff(result.to_bits()) <= 1,
                "{x} {result} {reference}"
            );
        }
        assert!(exp(f32::NAN).is_nan());
        assert_eq!(exp(f32::NEG_INFINITY), 0.);
        assert_eq!(exp(f32::INFINITY), f32::INFINITY);
    }
}
