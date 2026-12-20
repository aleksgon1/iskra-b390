//! Sample power immediately before and after each timed answer.
use serde_json::Value;

// Ask Windows for HighQoS on this process only, never change the system plan.
// https://learn.microsoft.com/windows/win32/api/processthreadsapi/nf-processthreadsapi-setprocessinformation
#[cfg(windows)]
static HIGH: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[cfg(any(windows, test))]
fn on_mains(requested: bool, status: &Value) -> bool {
    requested && status["ac"] == true && status["saver"] == false
}

#[cfg(windows)]
pub fn refresh() -> bool {
    use std::{ffi::c_void, sync::atomic::Ordering::Relaxed};
    let enabled = std::env::var_os("ISKRA_QOS229").is_some_and(|v| v == "1");
    let want = on_mains(enabled, &read());
    if HIGH.load(Relaxed) == want {
        return want;
    }
    #[repr(C)]
    struct State {
        version: u32,
        control: u32,
        state: u32,
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut c_void;
        fn SetProcessInformation(p: *mut c_void, kind: i32, info: *const State, len: u32) -> i32;
    }
    const POWER_THROTTLING: i32 = 4;
    const EXECUTION_SPEED: u32 = 1;
    let policy = State {
        version: 1,
        control: if want { EXECUTION_SPEED } else { 0 },
        state: 0,
    };
    // SAFETY: current process pseudo-handle, documented class and exact C layout.
    // Only the execution-speed flag is requested. Zero control restores defaults.
    if unsafe {
        SetProcessInformation(
            GetCurrentProcess(),
            POWER_THROTTLING,
            &policy,
            size_of::<State>() as u32,
        )
    } != 0
    {
        HIGH.store(want, Relaxed);
    }
    HIGH.load(Relaxed)
}

#[cfg(not(windows))]
pub fn refresh() -> bool {
    false
}

#[test]
fn qos_only_when_explicit_and_on_ac() {
    assert!(on_mains(true, &sample(1, 80, 0)));
    for status in [
        Value::Null,
        sample(0, 80, 0),
        sample(1, 80, 1),
        sample(255, 80, 0),
        sample(1, 80, 255),
    ] {
        assert!(!on_mains(true, &status));
    }
    assert!(!on_mains(false, &sample(1, 100, 0)));
}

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
