//! Optional stage timers. The outermost caller always lives on one Rayon worker.
use std::{cell::RefCell, collections::BTreeMap, sync::OnceLock, time::Instant};
type Counts = BTreeMap<String, (usize, f64)>;
thread_local! { static TIMES:RefCell<Counts>=RefCell::new(Counts::new()); }
fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("ISKRA_PROFILE").is_some())
}
pub struct Timer(Option<(Instant, String)>);
pub fn measure(name: &str) -> Timer {
    Timer(enabled().then(|| (Instant::now(), name.to_owned())))
}
pub fn matrix(op: &str, name: &str, n: usize) -> Timer {
    Timer(enabled().then(|| {
        let suffix = if name.starts_with("blk.") {
            name.splitn(3, '.').nth(2).unwrap_or(name)
        } else {
            name
        };
        (Instant::now(), format!("{op}.{n}.{suffix}"))
    }))
}
impl Drop for Timer {
    fn drop(&mut self) {
        if let Some((t, key)) = self.0.take() {
            let sec = t.elapsed().as_secs_f64();
            TIMES.with_borrow_mut(|all| {
                let v = all.entry(key).or_default();
                v.0 += 1;
                v.1 += sec;
            })
        }
    }
}
pub fn take() -> Option<Counts> {
    enabled().then(|| TIMES.with_borrow_mut(std::mem::take))
}
