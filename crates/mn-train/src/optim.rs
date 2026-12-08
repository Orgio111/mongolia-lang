//! Deterministic parameter initialization and transactional optimizer updates.
const BETA1: f64 = 0.9;
const BETA2: f64 = 0.999;
const EPSILON: f64 = 1.0e-8;
const DECAY: f64 = 0.01;
pub(crate) const MAX_STEPS: u64 = 1_000_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Algorithm {
    Sgd,
    Adam,
    AdamW,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct State {
    pub(crate) algorithm: Algorithm,
    pub(crate) rate: f64,
    pub(crate) step: u64,
    pub(crate) seed: u64,
    pub(crate) weights: [f64; 7],
    pub(crate) m: [f64; 7],
    pub(crate) v: [f64; 7],
}

fn draw(counter: &mut u64) -> f64 {
    *counter = counter.wrapping_add(0x9e3779b97f4a7c15);
    let mut z = *counter;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    let bits = (z ^ (z >> 31)) >> 11;
    bits as f64 / ((1_u64 << 53) as f64)
}

impl State {
    pub(crate) fn new(algorithm: Algorithm, rate: f64, seed: u64) -> Result<Self, String> {
        let mut counter = seed;
        let weights = [
            0.25 + 0.5 * draw(&mut counter),
            0.05 + 0.2 * draw(&mut counter),
            -(0.25 + 0.5 * draw(&mut counter)),
            0.05 + 0.2 * draw(&mut counter),
            0.25 + 0.5 * draw(&mut counter),
            -(0.25 + 0.5 * draw(&mut counter)),
            0.0,
        ];
        let state = Self {
            algorithm,
            rate,
            seed,
            weights,
            step: 0,
            m: [0.0; 7],
            v: [0.0; 7],
        };
        state.validate()?;
        Ok(state)
    }

    pub(crate) fn validate(&self) -> Result<(), String> {
        if !(self.rate > 0.0 && self.rate <= 1.0) {
            return Err("learning rate must be finite and in (0, 1]".into());
        }
        if self.step > MAX_STEPS {
            return Err("optimizer step limit exceeded".into());
        }
        if self
            .weights
            .iter()
            .chain(&self.m)
            .chain(&self.v)
            .any(|x| !x.is_finite())
        {
            return Err("nonfinite parameter or optimizer moment".into());
        }
        if self.v.iter().any(|&x| x < 0.0) {
            return Err("second moments must be nonnegative".into());
        }
        if (self.step == 0 || self.algorithm == Algorithm::Sgd)
            && self.m.iter().chain(&self.v).any(|&x| x != 0.0)
        {
            return Err("nonzero moments in initial or SGD state".into());
        }
        Ok(())
    }

    pub(crate) fn update(&mut self, gradient: &[f64; 7]) -> Result<(), String> {
        self.validate()?;
        if self.step == MAX_STEPS {
            return Err("optimizer step limit reached".into());
        }
        if gradient.iter().any(|x| !x.is_finite()) {
            return Err("nonfinite gradient".into());
        }
        let mut next = self.clone();
        next.step += 1;
        match self.algorithm {
            Algorithm::Sgd => {
                for (weight, g) in next.weights.iter_mut().zip(gradient) {
                    *weight -= self.rate * g;
                }
            }
            Algorithm::Adam | Algorithm::AdamW => {
                // MAX_STEPS fits i32, including the final admitted update.
                let t = next.step as i32;
                let correction1 = 1.0 - BETA1.powi(t);
                let correction2 = 1.0 - BETA2.powi(t);
                for (i, &g) in gradient.iter().enumerate() {
                    next.m[i] = BETA1 * self.m[i] + (1.0 - BETA1) * g;
                    next.v[i] = BETA2 * self.v[i] + (1.0 - BETA2) * (g * g);
                    let m_hat = next.m[i] / correction1;
                    let v_hat = next.v[i] / correction2;
                    if !m_hat.is_finite() || !v_hat.is_finite() {
                        return Err("Adam moment overflow".into());
                    }
                    let update = m_hat / (v_hat.sqrt() + EPSILON);
                    if self.algorithm == Algorithm::AdamW {
                        next.weights[i] *= 1.0 - self.rate * DECAY;
                    }
                    next.weights[i] -= self.rate * update;
                }
            }
        }
        next.validate()?;
        *self = next;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx(actual: f64, expected: f64) {
        assert!((actual - expected).abs() < 3e-14, "{actual} != {expected}");
    }

    #[test]
    fn initialization_is_reproducible_and_asymmetric() {
        let mut counter = 0;
        let expected = (0xe220a8397b1dcdaf_u64 >> 11) as f64 / ((1_u64 << 53) as f64);
        assert_eq!(draw(&mut counter), expected);
        for seed in [0, 1, 42, u64::MAX] {
            let state = State::new(Algorithm::Adam, 0.01, seed).unwrap();
            assert_eq!(state, State::new(Algorithm::Adam, 0.01, seed).unwrap());
            assert!(state.weights[0] > 0.0 && state.weights[2] < 0.0);
            assert_eq!(state.v, [0.0; 7]);
        }
    }

    #[test]
    fn sgd_updates_all_parameters_using_the_old_weights() {
        let mut state = State::new(Algorithm::Sgd, 0.125, 42).unwrap();
        let gradient = [-3., -2., -1., 0., 1., 2., 3.];
        let before = state.weights;
        state.update(&gradient).unwrap();
        for (i, actual) in state.weights.iter().enumerate() {
            assert_eq!(*actual, before[i] - gradient[i] / 8.0);
        }
        assert_eq!(state.step, 1);
        assert_eq!(state.m, [0.0; 7]);
    }

    #[test]
    fn two_step_adam_matches_closed_form_and_decoupled_decay() {
        // Gradients 2, -1: corrected m2 = (2*b1-1)/(1+b1),
        // v2 = (4*b2+1)/(1+b2). Compare against the closed-form updates.
        for algorithm in [Algorithm::Adam, Algorithm::AdamW] {
            let mut state = State::new(algorithm, 0.1, 10).unwrap();
            let decay = if algorithm == Algorithm::AdamW {
                0.999
            } else {
                1.0
            };
            let original = state.weights;
            state.update(&[2.0; 7]).unwrap();
            state.update(&[-1.0; 7]).unwrap();
            let direction = (0.8 / 1.9) / ((4.996_f64 / 1.999).sqrt() + 1e-8);
            for (i, old) in original.iter().enumerate() {
                let first = decay * old - 0.1 * (2.0 / (2.0 + 1e-8));
                approx(state.weights[i], decay * first - 0.1 * direction);
                approx(state.m[i], 0.08);
                approx(state.v[i], 0.004996);
            }
        }
    }

    #[test]
    fn zero_and_small_gradients_place_epsilon_outside_the_root() {
        let mut state = State::new(Algorithm::Adam, 0.5, 10).unwrap();
        let original = state.weights;
        state.update(&[0.0; 7]).unwrap();
        assert_eq!(state.weights, original);

        let mut state = State::new(Algorithm::Adam, 0.5, 10).unwrap();
        state.update(&[1.0e-10; 7]).unwrap();
        for (old, new) in original.into_iter().zip(state.weights) {
            approx(old - new, 0.5 / 101.0);
        }

        let mut state = State::new(Algorithm::AdamW, 0.5, 10).unwrap();
        state.update(&[0.0; 7]).unwrap();
        for (old, new) in original.into_iter().zip(state.weights) {
            approx(new, old * 0.995);
        }
    }

    #[test]
    fn rejects_bad_state_rate_gradient_and_counter_atomically() {
        for rate in [f64::NAN, f64::INFINITY, -1.0, 0.0, 1.001] {
            assert!(State::new(Algorithm::Adam, rate, 1).is_err());
        }
        for algorithm in [Algorithm::Sgd, Algorithm::Adam, Algorithm::AdamW] {
            let mut state = State::new(algorithm, 1.0, 9).unwrap();
            for invalid in [f64::NAN, f64::INFINITY] {
                let saved = state.clone();
                let mut grad = [1.0; 7];
                grad[6] = invalid;
                assert!(state.update(&grad).is_err());
                assert_eq!(state, saved);
            }
            state.weights[6] = -f64::MAX;
            let saved = state.clone();
            assert!(state.update(&[f64::MAX; 7]).is_err());
            assert_eq!(state, saved);
            state.step = MAX_STEPS;
            assert!(state.validate().is_ok());
            assert!(state.update(&[0.0; 7]).is_err());
            assert_eq!(state.step, MAX_STEPS);
            state.step = u64::MAX;
            assert!(state.validate().is_err());
        }
        let mut state = State::new(Algorithm::Adam, 0.01, 5).unwrap();
        state.m[0] = 1.0;
        assert!(state.validate().is_err());
        state.step = 1;
        state.v[0] = -1.0;
        assert!(state.validate().is_err());
    }
}
