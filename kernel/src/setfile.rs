// T124: the settings that the hibernation image keeps (temperature, think, compact, constrain, color, rounds) also go to
// /var/lib/ringzero/settings, one key=value per line, on every `!set` (or set_setting call) that changes one. A boot
// that does not resume an image (a new kernel, /hibernate discard, no image) loads them back, so an upgrade keeps
// them. The write is atomic: settings.new first, then it replaces settings (fatfs rename needs a free target, so a
// crash between the rm and the rename leaves only settings.new, which load reads).
use crate::log::SBuf;
use crate::{agent, fs, gram, klog, llm};
use alloc::format;
use alloc::string::String;
use core::sync::atomic::Ordering::Relaxed;

pub const PATH: &str = "/var/lib/ringzero/settings";
const NEW: &str = "/var/lib/ringzero/settings.new";
/// The keys saved, in file order: the Saved = yes rows of the settings table that are not tied to the snapshot tree.
pub const KEYS: [&str; 6] = ["temperature", "think", "compact", "constrain", "color", "rounds"];
static mut LOADING: bool = false;

/// set_setting, after an applied change: whether its result line goes to the log (not while load replays the file).
pub fn loading() -> bool {
    unsafe { LOADING }
}

fn text() -> String {
    let oo = |b: bool| if b { "on" } else { "off" };
    let (t, think, compact, constrain, rounds) =
        unsafe { (f32::from_bits(llm::TEMP_BITS), llm::THINK != 0, agent::COMPACT_PCT, gram::ON, agent::ROUNDS) };
    format!("# ringzero settings, written by !set; read at a boot that does not resume a hibernation image\n\
        temperature={}\nthink={}\ncompact={}\nconstrain={}\ncolor={}\nrounds={}\n",
        t, oo(think), compact, oo(constrain), oo(crate::console::COLOR.load(Relaxed)), rounds)
}

/// set_setting, after `key` was applied: rewrite the file if key is a saved one.
pub fn changed(key: &str) {
    let key = if key == "temp" { "temperature" } else { key };
    if loading() || !KEYS.contains(&key) || !fs::mounted() {
        return;
    }
    let r = fs::write(NEW, text().as_bytes()).and_then(|_| {
        let _ = fs::rm(PATH, false);
        fs::rename(NEW, PATH)
    });
    if let Err(e) = r {
        klog!(b'W', "settings: {} not written ({}), the change lasts until the poweroff", PATH, e);
    }
}

/// hib::boot when no image resumes: apply the file. Unknown keys and refused values are skipped, one line each.
pub fn load() {
    if !fs::mounted() {
        return;
    }
    let Some((path, b)) = [PATH, NEW].iter().find_map(|p| fs::read(p, 0, 4096).ok().map(|(b, _)| (*p, b))) else {
        klog!(b'I', "settings: no {}, defaults", PATH);
        return;
    };
    let (mut n, mut skipped) = (0, 0);
    unsafe { LOADING = true };
    for l in String::from_utf8_lossy(&b).lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')) {
        let (k, v) = l.split_once('=').map(|(k, v)| (k.trim(), v.trim())).unwrap_or((l, ""));
        let mut o = SBuf::<256>::new();
        if !KEYS.contains(&k) {
            klog!(b'W', "settings: {}: skipped '{}' (not a saved setting)", path, l);
            skipped += 1;
        } else if crate::shell::set_setting(k, v, &mut o) {
            n += 1;
        } else {
            klog!(b'W', "settings: {}: skipped '{}' ({})", path, l, o.as_str());
            skipped += 1;
        }
    }
    unsafe { LOADING = false };
    klog!(b'I', "settings: {} values loaded from {}{}", n, path,
        if skipped > 0 { format!(", {} skipped", skipped) } else { String::new() });
}
