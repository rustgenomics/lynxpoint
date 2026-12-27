//! Pure-Rust numerical special functions used by Lynxpoint (`erfc_pos`).

/// Accurate complementary error function `erfc(x)` for `x >= 0`, preserving full exponent
/// range down to `~1e-300` without underflow to `0.0` below `1e-16`.
///
/// Uses an exact Taylor series for `x < 2.2`, Lentz's continued fraction for `2.2 <= x <= 26.5`,
/// and the asymptotic expansion for `x > 26.5`.
pub fn erfc_pos(x: f64) -> f64 {
    if x <= 0.0 {
        return 1.0;
    }
    if x > 26.5 {
        // Asymptotic expansion: `erfc(x) ~ exp(-x^2) / (sqrt(pi) * x) * (1 - 1/(2x^2) + ...)`.
        let inv_2x2 = 0.5 / (x * x);
        let series = 1.0 - inv_2x2 * (1.0 - 3.0 * inv_2x2 * (1.0 - 5.0 * inv_2x2));
        return (-x * x).exp() * series / (std::f64::consts::PI.sqrt() * x);
    }
    if x < 2.2 {
        // Exact Taylor series for `erf(x)` (`x < 2.2` avoids `1 - erf(x)` cancellation, `< 1e-13` rel error):
        // `erf(x) = (2/sqrt(pi)) * exp(-x^2) * sum_{n>=0} (2^n x^{2n+1}) / (1*3*...*(2n+1))`.
        let x2 = x * x;
        let mut term = x;
        let mut sum = term;
        for n in 1..120 {
            term *= 2.0 * x2 / ((2 * n + 1) as f64);
            sum += term;
            if term <= sum * 1e-16 {
                break;
            }
        }
        let erf = (2.0 / std::f64::consts::PI.sqrt()) * (-x2).exp() * sum;
        (1.0 - erf).max(0.0)
    } else {
        // Lentz continued fraction for `erfc(x) = (exp(-x^2) / sqrt(pi)) * 1 / (x + (1/2)/(x + 1/(x + (3/2)/...)))`.
        let tiny = 1e-300;
        let mut c = 1.0 / tiny;
        let mut d = 1.0 / x;
        let mut f = d;
        for n in 1..200 {
            let an = 0.5 * (n as f64);
            d = x + an * d;
            if d.abs() < tiny {
                d = tiny;
            }
            c = x + an / c;
            if c.abs() < tiny {
                c = tiny;
            }
            d = 1.0 / d;
            let delta = c * d;
            f *= delta;
            if (delta - 1.0).abs() < 1e-15 {
                break;
            }
        }
        ((-x * x).exp() / std::f64::consts::PI.sqrt()) * f
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn erfc_pos_known_values_and_continuity() {
        assert_eq!(erfc_pos(0.0), 1.0);
        assert_eq!(erfc_pos(-1.0), 1.0);
        assert!((erfc_pos(1.0) - 0.157_299_207_050_285_13).abs() < 1e-12);
        assert!((erfc_pos(2.1999) - erfc_pos(2.2001)).abs() < 1e-5);
        assert!((erfc_pos(5.0) - 1.537_459_794_428_035e-12).abs() < 1e-22);
        assert!(erfc_pos(20.0) > 0.0 && erfc_pos(20.0) < 1e-170);
    }
}
