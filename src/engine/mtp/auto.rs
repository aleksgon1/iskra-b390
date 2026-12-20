//! Optional online policy for resident Arc verification. All estimates are
//! reset between answers. Only the width changes, never the target verdict.
use super::MAX_ARC_DRAFT;

// Initial milliseconds at each width (suite-graph12/13). Index zero means
// evaluating only the already selected token. Adapt to local timing below.
const TARGET: [f64; MAX_ARC_DRAFT + 1] = [36., 42., 50., 58., 65., 74., 84., 92.];
// Warm B390 measurements, single chat, SIMD16 and grouped experts.
// Incremental rows cost much less than a separate pass over the weights.
const B390: [f64; MAX_ARC_DRAFT + 1] = [32., 35.7, 40.1, 44.8, 50.7, 56.8, 63.6, 70.0];

pub(super) fn enabled() -> bool {
    std::env::var_os("ISKRA_MTP_AUTO").is_none_or(|value| value == "1")
}

#[derive(Debug, PartialEq, Eq)]
pub(super) enum Action {
    Omit,
    Verify,
    Extend,
}

#[derive(Clone, Copy, Default)]
struct History {
    trials: f64,
    hits: f64,
}

impl History {
    fn estimate(self, prior: f64) -> f64 {
        (self.hits + 6. * prior) / (self.trials + 6.)
    }

    fn observe(&mut self, hit: bool) {
        self.trials = self.trials * 0.92 + 1.;
        self.hits = self.hits * 0.92 + u8::from(hit) as f64;
    }
}

// Value of a token in milliseconds, and the distribution of future gaps
// after a correct prefix. These are local to one answer. Separate the first
// prediction (true target state) from links that consume a draft state.
struct Horizon {
    elapsed_ms: f64,
    tokens: f64,
    gap_mass: [f64; 5],
    later_gap: [History; 5],
    observed: usize,
}

impl Default for Horizon {
    fn default() -> Self {
        Self {
            // A weak prior of 1.5 times the single-row throughput.
            elapsed_ms: 4. * B390[0],
            tokens: 6.,
            gap_mass: [1.; 5],
            later_gap: [History::default(); 5],
            observed: 0,
        }
    }
}

impl Horizon {
    fn observe(
        &mut self,
        gaps: &[usize],
        accepted: usize,
        checked: usize,
        elapsed_ms: f64,
        serial_ms: f64,
    ) {
        // Never count rejected rows in the output rate. Limit the impact of
        // first-use stalls, but include every attempted draft in elapsed_ms.
        self.elapsed_ms = 0.9 * self.elapsed_ms + elapsed_ms.min(4. * serial_ms);
        self.tokens = 0.9 * self.tokens + (accepted + 1) as f64;
        // A deliberately discarded link still tells us which gap occurred.
        // Only a verified link contributes a hit/miss training label.
        let end = self.observed.min(accepted + 1);
        for (i, &bucket) in gaps.iter().take(end).enumerate().skip(1) {
            for mass in &mut self.gap_mass {
                *mass *= 0.95;
            }
            self.gap_mass[bucket] += 1.;
            if i < checked {
                self.later_gap[bucket].observe(i < accepted);
            }
        }
        self.observed = 0;
    }

    fn decide(&self, policy: &Policy, i: usize, budget: usize) -> Action {
        let price = (self.elapsed_ms / self.tokens).min(policy.target_ms(0));
        let value = policy.reach * price;
        // This draft has been computed already. Only the extra target row
        // is avoidable. A future link additionally costs a draft submit.
        if value <= policy.extra_ms(i) {
            return Action::Omit;
        }
        let n = i + 1;
        if n == budget {
            return Action::Verify;
        }
        // Integrate over confidence before paying for the next step. For
        // each possible gap the decoder may still decline to submit that
        // candidate. Look ahead at most two steps (5 + 25 outcomes).
        let mass = self.gap_mass.iter().sum::<f64>();
        let outcomes = [0.25, 0.875, 1.875, 3.5, 6.0].map(gap_prior);
        let gain = |v: f64, cost: f64, extra: &dyn Fn(f64) -> f64| {
            let mut reward = 0.;
            for (j, &prior) in outcomes.iter().enumerate() {
                let next = v * self.later_gap[j].estimate(prior);
                if next > cost {
                    reward += self.gap_mass[j] * (next - cost + extra(next));
                }
            }
            (reward / mass - policy.draft_ms).max(0.)
        };
        let second = (n + 1 < budget).then(|| policy.extra_ms(n + 1));
        let improvement = gain(value, policy.extra_ms(n), &|v| {
            second.map_or(0., |cost| gain(v, cost, &|_| 0.))
        });
        if improvement > 0. {
            Action::Extend
        } else {
            Action::Verify
        }
    }
}

fn gap_prior(margin: f64) -> f64 {
    0.98 - 0.8 * (-margin / 1.85).exp()
}

// One answer only. The cost of extending a draft and the price of a
// committed token vary with QSA, the number of cached experts and AC mode.
// Count only target-checked links. A wrong parent invalidates its children.
#[derive(Default)]
pub(super) struct Adaptive231 {
    verified: [usize; MAX_ARC_DRAFT],
    accepted: [usize; MAX_ARC_DRAFT],
    rates: [History; MAX_ARC_DRAFT],
    cost_ms: f64,
    tokens: f64,
    extensions: usize,
    saved: usize,
}

impl Adaptive231 {
    fn observe(&mut self, checked: usize, hits: usize, elapsed: f64, base: f64) {
        for i in 0..checked {
            self.verified[i] += 1;
            self.accepted[i] += usize::from(i < hits);
            self.rates[i].observe(i < hits);
        }
        self.cost_ms = 0.94 * self.cost_ms + elapsed.min(4. * base);
        self.tokens = 0.94 * self.tokens + (1 + hits) as f64;
    }
    fn price(&self, base: f64) -> f64 {
        // A weak throughput prior until the graph has seen several widths.
        ((self.cost_ms + 3. * base) / (self.tokens + 4.)).clamp(0.3 * base, 1.15 * base)
    }
    pub(super) fn metrics(&self) -> serde_json::Value {
        serde_json::json!({
            "verified":self.verified, "accepted":self.accepted,
            "extra_extensions":self.extensions,"avoided_extensions":self.saved,
            "ms_per_committed":(self.tokens>0.).then(||self.cost_ms/self.tokens),
        })
    }
}

pub(super) struct Policy {
    pub(super) reach_limit: Option<f64>,
    pub(super) staged: bool,
    horizon: Option<Horizon>,
    base_ms: &'static [f64; MAX_ARC_DRAFT + 1],
    scale: f64,
    width_scale: [f64; MAX_ARC_DRAFT + 1],
    pub(super) draft_ms: f64,
    // Conditional on all preceding proposals having been accepted.
    by_gap: [History; 5],
    later: History,
    gaps: [usize; MAX_ARC_DRAFT],
    reach: f64,
    reward: f64,
    gain_ms: f64,
    pub(super) checked: usize,
    pub(super) pauses: usize,
    // Long-context tuning applies only while the full sparse graph is live.
    requested228: u8,
    sparse228: u8,
    misses228: usize,
    pub(super) rounds228: usize,
    pub(super) suppressed228: usize,
    pub(super) slow_samples228: usize,
    pub(super) adaptive231: Option<Adaptive231>,
}

impl Default for Policy {
    fn default() -> Self {
        Self {
            reach_limit: None,
            staged: false,
            horizon: None,
            base_ms: &TARGET,
            scale: 1.,
            width_scale: [1.; MAX_ARC_DRAFT + 1],
            draft_ms: 2.5,
            by_gap: [History::default(); 5],
            later: History::default(),
            gaps: [0; MAX_ARC_DRAFT],
            reach: 1.,
            reward: 1.,
            gain_ms: 0.,
            checked: 0,
            pauses: 0,
            requested228: 0,
            sparse228: 0,
            misses228: 0,
            rounds228: 0,
            suppressed228: 0,
            slow_samples228: 0,
            adaptive231: None,
        }
    }
}

impl Policy {
    pub(super) fn request228(&mut self, long: bool, value: Option<&str>) {
        self.requested228 = match (long, value) {
            (true, Some("1")) => 1,
            (true, Some("2")) => 2,
            _ => 0,
        };
    }

    pub(super) fn mode228(&self) -> u8 {
        self.requested228
    }

    pub(super) fn enter228(&mut self, sparse: bool) {
        let mode = if sparse { self.requested228 } else { 0 };
        if self.sparse228 != mode {
            self.sparse228 = mode;
            self.gain_ms = 0.;
            self.scale = 1.;
            self.width_scale.fill(1.);
            self.misses228 = 0;
        }
    }

    pub(super) fn runtime() -> Self {
        if let Some(minimum) = crate::tuning::setting("ISKRA_MTP_REACH")
            .and_then(|v| v.parse::<u8>().ok())
            .filter(|v| (25..=95).contains(v))
        {
            return Self {
                reach_limit: Some(f64::from(minimum) / 100.),
                staged: crate::tuning::setting("ISKRA_MTP_STAGED").as_deref() == Some("1"),
                base_ms: &B390,
                ..Self::default()
            };
        }
        let horizon = std::env::var_os("ISKRA_MTP_HORIZON").is_some_and(|s| s == "1");
        if horizon || std::env::var_os("ISKRA_ARC_COST").is_some_and(|s| s == "1") {
            Self {
                horizon: horizon.then(Horizon::default),
                base_ms: &B390,
                ..Self::default()
            }
        } else {
            Self::default()
        }
    }
    pub(super) fn target_ms(&self, n: usize) -> f64 {
        self.base_ms[n] * (0.7 * self.scale + 0.3 * self.width_scale[n])
    }

    pub(super) fn observe_target(&mut self, n: usize, seconds: f64) {
        // A sparse pass may include host QSA and expert reads. Keep the
        // original cap for dense workloads, but track these real costs.
        let sample = seconds * 1000. / self.base_ms[n];
        let cap = if self.sparse228 > 0 {
            self.slow_samples228 += usize::from(sample > 1.8);
            8.
        } else {
            1.8
        };
        let ratio = sample.clamp(0.6, cap);
        self.scale += 0.12 * (ratio - self.scale);
        self.width_scale[n] += 0.2 * (ratio - self.width_scale[n]);
    }

    fn extra_ms(&self, n: usize) -> f64 {
        let base = self.target_ms(0);
        (self.target_ms(n + 1) - self.target_ms(n)).clamp(base * 0.1, base * 0.4)
    }

    pub(super) fn decide(&mut self, i: usize, margin: f32, budget: usize) -> Action {
        debug_assert!(i < budget && budget <= MAX_ARC_DRAFT);
        if !margin.is_finite() || margin < 0. {
            return Action::Omit;
        }
        if i == 0 {
            self.reach = 1.;
            self.reward = 1.;
        }
        let bucket = [0.5, 1.25, 2.5, 4.5].partition_point(|&b| margin >= b);
        self.gaps[i] = bucket;
        if let Some(minimum) = self.reach_limit {
            // Estimate the chance that the entire proposed prefix survives.
            // The current draft was already scored. The next link needs an
            // extra submission and is worthwhile only on a confident prefix.
            // The first link sees the verified target residual. Later
            // predictions consume draft residuals, with different gap
            // reliability. No token IDs or task-specific hints are used.
            let gap = f64::from(margin);
            self.reach *= if !self.staged || i == 0 {
                0.99 - 0.78 * (-gap / 2.).exp()
            } else if i == 1 {
                0.99 - 0.74 * (-(gap / 3.35).powf(1.8)).exp()
            } else {
                0.99 - 0.79 * (-(gap / 3.95).powf(1.8)).exp()
            };
            if self.sparse228 > 0 && self.adaptive231.is_some() {
                let base = self.target_ms(0);
                let n = i + 1;
                let extra = self.extra_ms(i);
                let future = (n < budget).then(|| self.extra_ms(n));
                let state = self.adaptive231.as_mut().unwrap();
                let price = state.price(base);
                // The current draft step has already been paid. A further
                // link would also need another submission. Bound the cutoffs
                // to avoid overreacting to a single cold or delayed submit.
                if i > 0 && self.reach < (extra / price).clamp(0.18, 0.32) {
                    return Action::Omit;
                }
                let Some(row_ms) = future else {
                    return Action::Verify;
                };
                let next = state.rates[n].estimate(if n == 1 { 0.58 } else { 0.5 });
                let cutoff = ((row_ms + self.draft_ms) / (price * next)).clamp(0.45, 0.86);
                if self.reach >= cutoff {
                    state.extensions += usize::from(self.reach < minimum);
                    return Action::Extend;
                }
                state.saved += usize::from(self.reach >= minimum);
                return Action::Verify;
            }
            return if self.reach < 0.18 {
                Action::Omit
            } else if self.reach < minimum || i + 1 == budget {
                Action::Verify
            } else {
                Action::Extend
            };
        }
        // Shrink the coarse logit-gap prior towards verified local outcomes.
        let prior = gap_prior(f64::from(margin));
        let p = if let Some(horizon) = &mut self.horizon {
            horizon.observed = i + 1;
            let history = if i == 0 {
                self.by_gap[bucket]
            } else {
                horizon.later_gap[bucket]
            };
            history.estimate(prior)
        } else {
            self.by_gap[bucket].estimate(prior)
        };
        self.reach *= p;
        if let Some(horizon) = &self.horizon {
            return horizon.decide(self, i, budget);
        }
        let spent = (i + 1) as f64 * self.draft_ms;
        // Reward is E[committed tokens] = 1 + sum(P(all links through i)).
        // This draft step was already paid for. Include the row only if
        // doing so increases expected committed tokens per millisecond.
        if self.reach * (self.target_ms(i) + spent) <= self.reward * self.extra_ms(i) {
            return Action::Omit;
        }
        self.reward += self.reach;
        let n = i + 1;
        if n == budget {
            return Action::Verify;
        }
        // Forecast one more link. This time include the extra draft submit.
        let next = 0.5 * (self.later.estimate(0.66) + p);
        if self.reach * next * (self.target_ms(n) + spent)
            > self.reward * (self.extra_ms(n) + self.draft_ms)
        {
            Action::Extend
        } else {
            Action::Verify
        }
    }

    pub(super) fn complete(
        &mut self,
        n: usize,
        accepted: usize,
        attempts: usize,
        draft_s: f64,
        verify_s: f64,
    ) -> usize {
        debug_assert!(accepted <= n && n <= attempts && attempts > 0);
        self.observe_target(n, verify_s);
        let step = (draft_s * 1000. / attempts as f64).clamp(1., 8.);
        self.draft_ms += 0.15 * (step - self.draft_ms);
        // Only the first mismatch is a negative label. Later proposals are
        // conditioned on a wrong prefix. EOS and omitted steps have no label.
        let checked = n.min(accepted + 1);
        for i in 0..checked {
            if i == 0 || self.horizon.is_none() {
                self.by_gap[self.gaps[i]].observe(i < accepted);
            }
            if i != 0 {
                self.later.observe(i < accepted);
            }
            self.checked += 1;
        }
        // Back off briefly only after repeated net losses. Discount older
        // wins and cap the effect of a single long chain or driver stall.
        let base = self.target_ms(0);
        let elapsed_ms = 1000. * (draft_s + verify_s);
        if let Some(horizon) = &mut self.horizon {
            horizon.observe(&self.gaps, accepted, checked, elapsed_ms, base);
        }
        let gain = base * (1 + accepted) as f64 - elapsed_ms;
        self.gain_ms = 0.75 * self.gain_ms + gain.clamp(-base, base);
        if self.sparse228 > 0 {
            self.rounds228 += 1;
            if let Some(state) = &mut self.adaptive231 {
                state.observe(checked, accepted, elapsed_ms, base);
            }
            // An omitted link never reached verification and is not a miss.
            self.misses228 = if accepted == 0 && checked > 0 {
                self.misses228.saturating_add(1)
            } else {
                0
            };
            if accepted == 0 && self.gain_ms < -0.6 * base {
                if self.sparse228 == 1 && self.misses228 >= 3 {
                    self.pauses += 1;
                    self.misses228 = 0;
                    self.gain_ms *= 0.5;
                    return 1;
                }
                self.suppressed228 += 1;
            }
            return 0;
        }
        if accepted == 0 && self.gain_ms < -0.6 * base {
            self.pauses += 1;
            self.gain_ms *= 0.5;
            2
        } else {
            0
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adaptive231_prices_links_only_inside_the_sparse_graph() {
        let mut p = Policy {
            reach_limit: Some(0.75),
            staged: true,
            base_ms: &B390,
            adaptive231: Some(Adaptive231::default()),
            ..Policy::default()
        };
        p.request228(true, Some("1"));
        assert_eq!(p.decide(0, 2., 6), Action::Verify);
        p.enter228(true);
        assert_eq!(p.decide(0, 2., 6), Action::Extend);
        assert_eq!(p.decide(1, 2., 6), Action::Verify);
        p.complete(2, 0, 2, 0.005, 0.042);
        let stats = p.adaptive231.as_ref().unwrap();
        assert_eq!(stats.verified, [1, 0, 0, 0, 0, 0, 0]);
        assert_eq!(stats.accepted, [0; MAX_ARC_DRAFT]);
        assert_eq!(stats.extensions, 1);
        p.enter228(false);
        assert_eq!(p.decide(0, 2., 6), Action::Verify);
    }

    #[test]
    fn adaptive231_respects_last_row_and_invalid_confidence() {
        let mut p = Policy {
            reach_limit: Some(0.75),
            sparse228: 1,
            adaptive231: Some(Adaptive231::default()),
            ..Policy::default()
        };
        assert_eq!(p.decide(0, f32::NAN, 1), Action::Omit);
        for n in 1..=MAX_ARC_DRAFT {
            for i in 0..n {
                let expected = if i + 1 == n {
                    Action::Verify
                } else {
                    Action::Extend
                };
                assert_eq!(p.decide(i, 30., n), expected);
            }
        }
    }

    #[test]
    fn sparse228_calibrates_only_with_both_long_and_sparse() {
        for (long, sparse, mode, cap) in [
            (false, true, "1", 1.8),
            (true, false, "2", 1.8),
            (true, true, "0", 1.8),
            (true, true, "1", 8.0),
            (true, true, "2", 8.0),
        ] {
            let mut p = Policy::default();
            p.request228(long, Some(mode));
            p.enter228(sparse);
            for _ in 0..300 {
                p.observe_target(0, 1.0);
            }
            assert!((p.target_ms(0) / TARGET[0] - cap).abs() < 1e-6);
            if cap > 1.8 {
                assert_eq!(p.slow_samples228, 300);
                p.enter228(false);
                assert_eq!(p.target_ms(0), TARGET[0]);
            } else {
                assert_eq!(p.slow_samples228, 0);
            }
        }
    }

    #[test]
    fn sparse228_pauses_only_after_consecutive_verified_misses() {
        for (mode, pause) in [("1", 1), ("2", 0)] {
            let mut p = Policy::default();
            p.request228(true, Some(mode));
            p.enter228(true);
            for (n, accepted) in [(1, 0), (1, 0), (1, 1), (1, 0), (0, 0), (1, 0), (1, 0)] {
                assert_eq!(p.complete(n, accepted, 1, 0.005, 0.7), 0);
            }
            assert_eq!(p.complete(1, 0, 1, 0.005, 0.7), pause);
            assert_eq!(p.pauses, pause);
            assert_eq!(p.checked, 7);
            assert_eq!(p.rounds228, 8);
            assert!(p.suppressed228 > 0);
        }
    }

    #[test]
    fn reach_policy_limits_depth_and_resets_on_each_first_link() {
        let mut p = Policy {
            reach_limit: Some(0.75),
            ..Policy::default()
        };
        assert_eq!(p.decide(0, 4., 4), Action::Extend);
        assert_eq!(p.decide(1, 4., 4), Action::Extend);
        assert_eq!(p.decide(2, 4., 4), Action::Verify);
        assert_eq!(p.decide(0, 0., 4), Action::Verify);
        assert_eq!(p.decide(0, 4., 4), Action::Extend);
        assert_eq!(p.decide(1, 4., 4), Action::Extend);
        assert_eq!(p.decide(2, 0., 4), Action::Omit);
        assert_eq!(p.decide(0, 10., 1), Action::Verify);
        assert_eq!(p.decide(0, f32::NAN, 2), Action::Omit);
    }

    fn predictive() -> Policy {
        Policy {
            horizon: Some(Horizon::default()),
            base_ms: &B390,
            ..Policy::default()
        }
    }

    #[test]
    fn staged_uses_the_real_residual_only_for_the_first_link() {
        let mut p = Policy {
            reach_limit: Some(0.75),
            staged: true,
            ..Policy::default()
        };
        assert_eq!(p.decide(0, 3., 6), Action::Extend);
        assert_eq!(p.decide(1, 3., 6), Action::Verify);
        assert_eq!(p.decide(0, 12., 6), Action::Extend);
        assert_eq!(p.decide(1, 12., 6), Action::Extend);
        assert_eq!(p.decide(2, 3., 6), Action::Verify);
        assert_eq!(p.decide(0, 3., 1), Action::Verify);
        assert_eq!(p.decide(0, f32::NAN, 1), Action::Omit);
    }

    #[test]
    fn horizon_counts_only_correct_prefixes_and_skips_unchecked_labels() {
        let mut policy = predictive();
        for i in 0..4 {
            policy.decide(i, 10., 4);
        }
        policy.complete(4, 1, 4, 0.010, 0.051);
        assert_eq!(policy.checked, 2);
        assert_eq!(policy.by_gap[4].trials, 1.);
        assert_eq!(policy.by_gap[4].hits, 1.);
        let h = policy.horizon.as_ref().unwrap();
        assert_eq!(h.later_gap[4].trials, 1.);
        assert_eq!(h.later_gap[4].hits, 0.);
        assert_eq!(h.tokens, 0.9 * 6. + 2.);

        // Only the first proposal is submitted. A discarded second
        // proposal contributes a gap observation, but no negative label.
        policy.decide(0, 10., 4);
        policy.decide(1, 0., 4);
        policy.complete(1, 1, 2, 0.005, 0.036);
        let h = policy.horizon.as_ref().unwrap();
        assert!(h.gap_mass[0] > 1.);
        assert_eq!(h.later_gap[0].trials, 0.);
        // A following EOS has no gap at all.
        let mass = h.gap_mass;
        policy.complete(0, 0, 1, 0.002, 0.032);
        assert_eq!(policy.horizon.as_ref().unwrap().gap_mass, mass);
    }

    #[test]
    fn horizon_values_future_rows_against_paid_time_per_token() {
        let mut policy = predictive();
        assert_eq!(policy.decide(0, 10., 1), Action::Verify);
        assert_eq!(policy.decide(0, 10., 7), Action::Extend);
        // At a higher achieved throughput, another low-yield submit
        // becomes less attractive for the same draft margin.
        policy.horizon.as_mut().unwrap().elapsed_ms = 6. * 8.;
        assert_eq!(policy.decide(0, 10., 7), Action::Verify);
        assert_eq!(policy.decide(0, 0., 7), Action::Omit);
        assert_eq!(policy.decide(0, f32::NAN, 7), Action::Omit);
    }

    #[test]
    fn horizon_never_overruns_the_current_budget() {
        for budget in 1..=MAX_ARC_DRAFT {
            let mut policy = predictive();
            for i in 0..budget {
                let action = policy.decide(i, 10., budget);
                if i + 1 == budget {
                    assert_eq!(action, Action::Verify);
                } else {
                    assert_eq!(action, Action::Extend);
                }
            }
        }
    }

    #[test]
    fn lower_row_cost_can_extend_a_chain_but_respects_the_budget() {
        let mut arc = Policy {
            base_ms: &B390,
            ..Policy::default()
        };
        assert_eq!(arc.decide(0, 0.8, 1), Action::Verify);
        let mut legacy = Policy::default();
        assert!((1..=40).any(|i| {
            let gap = i as f32 * 0.05;
            arc.decide(0, gap, 4) == Action::Extend && legacy.decide(0, gap, 4) != Action::Extend
        }));
        for (i, &ms) in B390.iter().enumerate() {
            arc.observe_target(i, ms * 0.001);
            assert!((arc.target_ms(i) - ms).abs() < 1e-6);
        }
    }

    #[test]
    fn confidence_and_cost_change_the_horizon() {
        let mut policy = Policy::default();
        assert_eq!(policy.decide(0, f32::NAN, 7), Action::Omit);
        assert_eq!(policy.decide(0, 0.3, 7), Action::Verify);
        assert_eq!(policy.decide(0, 1.6, 7), Action::Extend);
        policy.draft_ms = 8.;
        assert_eq!(policy.decide(0, 1.6, 7), Action::Verify);
    }

    #[test]
    fn repeated_success_can_reach_the_full_budget() {
        let mut policy = Policy::default();
        for _ in 0..4 {
            for i in 0..4 {
                policy.decide(i, 12., 4);
            }
            policy.complete(4, 4, 4, 0.010, 0.065);
        }
        for budget in 1..=7 {
            for i in 0..budget {
                let expected = if i + 1 == budget {
                    Action::Verify
                } else {
                    Action::Extend
                };
                assert_eq!(policy.decide(i, 12., budget), expected);
            }
        }
    }

    #[test]
    fn only_checked_links_are_learned() {
        let mut policy = Policy::default();
        for i in 0..4 {
            policy.decide(i, 10., 7);
        }
        policy.complete(4, 1, 4, 0.01, 0.065);
        assert_eq!(policy.checked, 2);
        assert_eq!(policy.later.trials, 1.);
        assert_eq!(policy.later.hits, 0.);
        policy.complete(0, 0, 1, 0.002, 0.036);
        policy.complete(1, 1, 2, 0.005, 0.042);
        assert_eq!(policy.checked, 3);
    }

    #[test]
    fn costly_misses_trigger_a_short_pause_then_a_retry() {
        let mut policy = Policy::default();
        for _ in 0..2 {
            assert_eq!(policy.complete(1, 0, 1, 0.003, 0.043), 0);
        }
        assert_eq!(policy.complete(1, 0, 1, 0.003, 0.043), 2);
        assert_eq!(policy.complete(1, 1, 1, 0.003, 0.043), 0);
    }
}
