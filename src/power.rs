//! Sample power immediately before and after each timed answer.
use serde_json::Value;

// https://learn.microsoft.com/windows/win32/api/realtimeapiset/nf-realtimeapiset-queryunbiasedinterrupttime
// The diagnostic clock excludes sleep. It never replaces wall time in TPS.
#[cfg(windows)]
pub fn awake_ticks() -> Option<u64> {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn QueryUnbiasedInterruptTime(ticks: *mut u64) -> i32;
    }
    let mut ticks = 0;
    // SAFETY: the API writes one u64 synchronously.
    (unsafe { QueryUnbiasedInterruptTime(&mut ticks) } != 0).then_some(ticks)
}

#[cfg(not(windows))]
pub fn awake_ticks() -> Option<u64> {
    None
}

pub fn gap_seconds(start: Option<u64>, end: Option<u64>, wall: f64) -> Option<f64> {
    let ticks = end?.checked_sub(start?)?;
    Some((wall - ticks as f64 / 10_000_000.).max(0.))
}

#[test]
fn sleep_diagnostics_do_not_guess_when_clock_is_unavailable() {
    assert_eq!(gap_seconds(Some(7), Some(10_000_007), 11.), Some(10.));
    assert_eq!(gap_seconds(Some(7), Some(10_000_008), 1.), Some(0.));
    assert_eq!(gap_seconds(None, None, 1.), None);
    assert_eq!(gap_seconds(Some(7), Some(6), 1.), None);
}

#[cfg(any(windows, test))]
fn sample(ac: u8, battery: u8, saver: u8) -> Value {
    fn flag(b: u8) -> Option<bool> {
        match b {
            0 => Some(false),
            1 => Some(true),
            _ => None,
        }
    }
    serde_json::json!({
        "ac": flag(ac),
        "battery_pct": (battery <= 100).then_some(battery),
        "saver": flag(saver)
    })
}

#[cfg(windows)]
pub fn read() -> Value {
    #[repr(C)]
    #[derive(Default)]
    struct SystemPowerStatus {
        ac: u8,
        flags: u8,
        battery: u8,
        saver: u8,
        life_s: u32,
        full_s: u32,
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetSystemPowerStatus(status: *mut SystemPowerStatus) -> i32;
    }
    let mut state = SystemPowerStatus::default();
    // SAFETY: writable SYSTEM_POWER_STATUS with the Win32 layout, no
    // retained pointer. Ignore all fields on error.
    if unsafe { GetSystemPowerStatus(&mut state) } == 0 {
        return Value::Null;
    }
    sample(state.ac, state.battery, state.saver)
}

#[cfg(not(windows))]
pub fn read() -> Value {
    Value::Null
}

#[test]
fn unknown_power_is_distinct_from_battery() {
    let off = sample(0, 0, 1);
    assert_eq!(off["ac"], false);
    assert_eq!(off["battery_pct"], 0);
    assert_eq!(off["saver"], true);
    assert_eq!(sample(1, 100, 0)["ac"], true);
    let unknown = sample(255, 255, 255);
    for key in ["ac", "saver", "battery_pct"] {
        assert!(unknown[key].is_null());
    }
}
