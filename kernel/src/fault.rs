// T112: fault dump and halt (docs/research/FAULT_DUMP.md). A CPU exception (idt.rs, on the IST1 stack) or a Rust
// panic stops the other CPUs with an NMI, then writes one dump: registers, a frame-pointer backtrace symbolized
// from the kernel ELF that Limine loaded, what was running (agent turn, agentd job, wasm / Python run) and the last
// log lines. It goes to COM1 by direct port writes, to the framebuffer, and into a RAM area at the end of the
// arena's region that the next boot (after a warm reset) saves to /var/lib/ringzero/crash/last.txt. The disk is
// not written mid-fault: the FAT driver needs the heap and its own lock, and a write from a damaged kernel could
// corrupt the volume. No lock the faulting code may hold is waited on: once the other CPUs are halted, the console
// and log locks are forced open. Nothing resumes after a fault.
use crate::idt::ExcFrame;
use crate::log::SBuf;
use core::arch::asm;
use core::fmt::{self, Write};
use core::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering::*};

// ---- what was running: one slot per kind, set while it runs ----
#[derive(Clone, Copy)]
pub enum Slot {
    Turn,
    Job,
    Run,
}
const SLOT_NAMES: [&str; 3] = ["agent turn", "agentd job", "run"];
const CW: usize = 160;
static mut CTX: [[u8; CW]; 3] = [[0; CW]; 3];
static CTX_N: [AtomicUsize; 3] = [const { AtomicUsize::new(0) }; 3];
/// Agent turns since boot (the dump names the turn by this number).
pub static TURNS: AtomicU64 = AtomicU64::new(0);

/// Holds a slot's text until dropped.
pub struct Ctx(Slot);

impl Ctx {
    pub fn set(s: Slot, args: fmt::Arguments) -> Ctx {
        let mut b = SBuf::<CW>::new();
        let _ = b.write_fmt(args);
        let i = s as usize;
        CTX_N[i].store(0, Relaxed);
        unsafe { (*core::ptr::addr_of_mut!(CTX))[i] = b.b };
        CTX_N[i].store(b.n, Release);
        Ctx(s)
    }
}

impl Drop for Ctx {
    fn drop(&mut self) {
        CTX_N[self.0 as usize].store(0, Relaxed);
    }
}

// ---- stack guard pages ----
pub const GUARD_BOOT: usize = 0;
pub const GUARD_RUN: usize = 1;
pub const GUARD_AP: usize = 1; // + worker tid (1..63)
static GUARDS: [AtomicU64; 2 + crate::idt::MAX_CPUS] = [const { AtomicU64::new(0) }; 2 + crate::idt::MAX_CPUS];

/// Make the lowest 4 KiB page of a `size`-byte stack whose top is the page boundary at or above `rsp` a guard page
/// (unmapped): an overflow then faults at once instead of writing over the memory below.
pub fn guard_stack(slot: usize, rsp: u64, size: u64) -> bool {
    let g = ((rsp + 4095) & !4095) - size;
    let ok = crate::mem::unmap_page(g);
    if ok {
        GUARDS[slot.min(GUARDS.len() - 1)].store(g, Relaxed);
    }
    ok
}

/// Guard pages in place: (boot stack, run stack, AP stacks).
pub fn guards() -> (bool, bool, usize) {
    let on = |i: usize| GUARDS[i].load(Relaxed) != 0;
    (on(GUARD_BOOT), on(GUARD_RUN), (2..GUARDS.len()).filter(|&i| on(i)).count())
}

fn guard_hit(addr: u64) -> Option<usize> {
    (0..GUARDS.len()).find(|&i| GUARDS[i].load(Relaxed) == addr & !4095 && addr != 0)
}

// ---- the RAM copy, read back by the next boot ----
/// Bytes kept out of the arena for it (mem::init).
pub const AREA: u64 = 64 << 10;
const MAGIC: u64 = u64::from_le_bytes(*b"RZCRASH1");
const HDR: usize = 24; // magic, length, fnv-1a of the text
static AREA_VA: AtomicU64 = AtomicU64::new(0);
pub const CRASH_FILE: &str = "/var/lib/ringzero/crash/last.txt";

pub fn set_area(va: u64) {
    AREA_VA.store(va, Relaxed);
}

/// The kernel ELF as Limine loaded it (symbols for the backtrace).
static ELF: AtomicU64 = AtomicU64::new(0);
static ELF_LEN: AtomicU64 = AtomicU64::new(0);

pub fn set_elf(p: *const u8, n: u64) {
    ELF_LEN.store(n, Relaxed);
    ELF.store(p as u64, Relaxed);
}

/// Boot, once the disk is mounted: a valid dump in the RAM area (the previous boot faulted, then a warm reset)
/// goes to CRASH_FILE and the area is cleared.
pub fn boot_save() {
    let va = AREA_VA.load(Relaxed);
    if va == 0 {
        return;
    }
    let h = va as *mut u64;
    let (magic, n, sum) = unsafe { (h.read_volatile(), h.add(1).read_volatile(), h.add(2).read_volatile()) };
    if magic != MAGIC || n as usize > AREA as usize - HDR {
        return;
    }
    let text = unsafe { core::slice::from_raw_parts((va as usize + HDR) as *const u8, n as usize) };
    if crate::mstore::fnv(0xcbf2_9ce4_8422_2325, text) != sum {
        return;
    }
    if !crate::fs::mounted() {
        return crate::klog!(b'W', "crash: the previous boot stopped on a fault; no disk to save its dump to");
    }
    match crate::fs::write(CRASH_FILE, text) {
        Ok(()) => {
            unsafe { h.write_volatile(0) };
            crate::klog!(b'W', "crash: the previous boot stopped on a fault; its dump is in {}", CRASH_FILE);
        }
        Err(e) => crate::klog!(b'W', "crash: the previous boot's fault dump could not be saved to {}: {}", CRASH_FILE, e),
    }
}

// ---- output: COM1 by port writes, the framebuffer, the RAM area ----
unsafe fn outb(p: u16, v: u8) {
    unsafe { asm!("out dx, al", in("dx") p, in("al") v, options(nomem, nostack)) };
}

unsafe fn inb(p: u16) -> u8 {
    let v: u8;
    unsafe { asm!("in al, dx", in("dx") p, out("al") v, options(nomem, nostack)) };
    v
}

fn serial(b: u8) {
    unsafe {
        for _ in 0..100_000 {
            if inb(0x3FD) & 0x20 != 0 {
                break; // transmit holding register empty
            }
        }
        outb(0x3F8, b);
    }
}

struct Serial;

impl Write for Serial {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        for &b in s.as_bytes() {
            if b == b'\n' {
                serial(b'\r');
            }
            serial(b);
        }
        Ok(())
    }
}

struct Out {
    area: *mut u8,
    n: usize,
}

impl Write for Out {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        let _ = Serial.write_str(s);
        unsafe { crate::console::fb_force(s) };
        if !self.area.is_null() {
            let k = s.len().min(AREA as usize - HDR - self.n);
            unsafe { core::ptr::copy_nonoverlapping(s.as_ptr(), self.area.add(HDR + self.n), k) };
            self.n += k;
        }
        Ok(())
    }
}

// ---- entry points ----
static DUMPER: AtomicU32 = AtomicU32::new(u32::MAX);

fn halt() -> ! {
    loop {
        unsafe { asm!("cli; hlt", options(nomem, nostack)) };
    }
}

/// true: this CPU dumps. Halts here if another CPU is dumping (its NMI, or a fault at the same time); a fault while
/// this CPU is dumping gets one raw serial line.
fn claim(what: fmt::Arguments) -> bool {
    let me = crate::smp::lapic_id();
    match DUMPER.compare_exchange(u32::MAX, me, AcqRel, Acquire) {
        Ok(_) => true,
        Err(d) if d != me => halt(),
        Err(_) => {
            let _ = writeln!(Serial, "\n*** nested fault during the fault dump: {} -> halt", what);
            halt()
        }
    }
}

/// Stop the other CPUs, then wait about 10 ms so that none of them still holds the console or log lock.
fn stop_others() -> bool {
    let sent = crate::smp::nmi_others();
    let hz = crate::smp::TSC_HZ.load(Relaxed);
    if hz != 0 {
        let end = crate::smp::rdtsc() + hz / 100;
        while crate::smp::rdtsc() < end {
            core::hint::spin_loop();
        }
    }
    sent
}

/// idt.rs exc_handler.
pub fn exception(f: &ExcFrame) -> ! {
    let cr2: u64;
    unsafe { asm!("mov {}, cr2", out(reg) cr2, options(nomem, nostack)) };
    let v = f.vector as usize & 31;
    if !claim(format_args!("vec={} rip={:#x} cr2={:#x}", v, f.rip, cr2)) {
        halt();
    }
    let all = stop_others();
    let mut o = out();
    let _ = write!(o, "\n*** EXCEPTION vec={} ({}) err={:#x} rip={:#x} cr2={:#x} rsp={:#x} cs={:#x} rflags={:#x} lapic={}\n",
        v, crate::idt::NAMES[v], f.err, f.rip, cr2, f.rsp, f.cs, f.rflags, crate::smp::lapic_id());
    let _ = write!(o, "rax={:016x} rbx={:016x} rcx={:016x} rdx={:016x}\nrsi={:016x} rdi={:016x} rbp={:016x} rsp={:016x}\n\
        r8 ={:016x} r9 ={:016x} r10={:016x} r11={:016x}\nr12={:016x} r13={:016x} r14={:016x} r15={:016x}\n",
        f.rax, f.rbx, f.rcx, f.rdx, f.rsi, f.rdi, f.rbp, f.rsp, f.r8, f.r9, f.r10, f.r11, f.r12, f.r13, f.r14, f.r15);
    if let Some(g) = guard_hit(cr2) {
        let _ = match g {
            GUARD_BOOT => writeln!(o, "stack overflow: cr2 is the guard page under the boot (BSP) stack"),
            GUARD_RUN => writeln!(o, "stack overflow: cr2 is the guard page under the run stack (wasm / MicroPython)"),
            t => writeln!(o, "stack overflow: cr2 is the guard page under AP worker {}'s stack", t - GUARD_AP),
        };
    }
    let _ = writeln!(o, "backtrace (frame pointers):");
    frame(&mut o, 0, f.rip);
    tail(o, f.rbp, all)
}

/// main.rs panic_handler.
pub fn panic(info: &core::panic::PanicInfo) -> ! {
    let (rsp, rbp): (u64, u64);
    unsafe { asm!("mov {}, rsp", "mov {}, rbp", out(reg) rsp, out(reg) rbp, options(nomem, nostack)) };
    if !claim(format_args!("panic: {}", info.message())) {
        halt();
    }
    let all = stop_others();
    let mut o = out();
    let _ = write!(o, "\n*** PANIC: {}\nrsp={:016x} rbp={:016x} lapic={}\nbacktrace (frame pointers):\n", info, rsp, rbp,
        crate::smp::lapic_id());
    tail(o, rbp, all)
}

fn out() -> Out {
    let va = AREA_VA.load(Relaxed);
    if va != 0 {
        unsafe { (va as *mut u64).write_volatile(0) }; // invalid until the dump is complete
    }
    Out { area: va as *mut u8, n: 0 }
}

/// Backtrace from rbp, context, log, end line; then the RAM copy is sealed and the CPU halts.
fn tail(mut o: Out, mut rbp: u64, all: bool) -> ! {
    let mut prev = 0;
    for i in 1..=32 {
        // every read is checked first: 8-aligned, canonical, mapped, and the chain must climb the stack
        if rbp & 7 != 0 || rbp <= prev || !mapped(rbp) || !mapped(rbp + 8) {
            break;
        }
        let (next, ret) = unsafe { ((rbp as *const u64).read_volatile(), ((rbp + 8) as *const u64).read_volatile()) };
        if ret == 0 {
            break;
        }
        frame(&mut o, i, ret);
        prev = rbp;
        rbp = next;
    }
    let ms = crate::log::ms_since_boot();
    let _ = writeln!(o, "context: {}.{:03} s after boot, ringzero {} ({} edition)", ms / 1000, ms % 1000,
        env!("CARGO_PKG_VERSION"), crate::EDITION);
    let mut any = false;
    for (i, name) in SLOT_NAMES.iter().enumerate() {
        let n = CTX_N[i].load(Acquire).min(CW);
        if n > 0 {
            let b = unsafe { &(&(*core::ptr::addr_of!(CTX)))[i][..n] };
            let _ = write!(o, "  {}: ", name);
            for &c in b {
                let c = if c < 0x20 || c == 0x7f { b' ' } else { c };
                let _ = o.write_str(core::str::from_utf8(&[c]).unwrap_or("?"));
            }
            let _ = writeln!(o);
            any = true;
        }
    }
    if !any {
        let _ = writeln!(o, "  shell (no agent turn, agentd job or run active)");
    }
    let _ = writeln!(o, "log (last {} lines):", LOG_LINES);
    unsafe { crate::log::force_unlock() };
    crate::log::last(LOG_LINES, |l| {
        let _ = writeln!(o, "  {}", core::str::from_utf8(l.as_bytes()).unwrap_or("(torn line)"));
    });
    let _ = writeln!(o, "*** end of fault dump: {}. After a warm reset (not a power-off) the next boot saves this dump to {} -> halt",
        if all { "all CPUs halted" } else { "this CPU halted (no x2APIC: the others were not stopped)" }, CRASH_FILE);
    if !o.area.is_null() {
        let text = unsafe { core::slice::from_raw_parts(o.area.add(HDR), o.n) };
        let h = o.area as *mut u64;
        unsafe {
            h.add(1).write_volatile(o.n as u64);
            h.add(2).write_volatile(crate::mstore::fnv(0xcbf2_9ce4_8422_2325, text));
            h.write_volatile(MAGIC);
        }
    }
    halt()
}

const LOG_LINES: usize = 40;

fn mapped(va: u64) -> bool {
    ((va as i64) << 16 >> 16) as u64 == va && crate::mem::ready() && crate::mem::page_size(va) != 0
}

fn frame(o: &mut Out, i: usize, a: u64) {
    let _ = write!(o, "  #{:<2} {:#018x}", i, a);
    // a return address points after the call: look up a - 1
    if let Some((name, off)) = symbol(if i == 0 { a } else { a - 1 }) {
        let _ = o.write_str(" ");
        demangle(o, name);
        let _ = write!(o, "+{:#x}", off + (i != 0) as u64);
    }
    let _ = writeln!(o);
}

/// The symbol at or before `a` in the ELF's .symtab: (name, offset). Bounds-checked reads only.
fn symbol(a: u64) -> Option<(&'static [u8], u64)> {
    let (p, n) = (ELF.load(Relaxed), ELF_LEN.load(Relaxed) as usize);
    if p == 0 {
        return None;
    }
    let f = unsafe { core::slice::from_raw_parts(p as *const u8, n) };
    let rd = |o: usize, k: usize| -> Option<u64> {
        let b = f.get(o..o.checked_add(k)?)?;
        Some(b.iter().rev().fold(0u64, |v, &x| v << 8 | x as u64))
    };
    if f.get(..4)? != b"\x7fELF" {
        return None;
    }
    let (shoff, shsz, shn) = (rd(0x28, 8)? as usize, rd(0x3A, 2)? as usize, rd(0x3C, 2)? as usize);
    let sh = |i: usize, o: usize, k: usize| rd(shoff.checked_add(i.checked_mul(shsz)?)?.checked_add(o)?, k);
    let st = (0..shn).find(|&i| sh(i, 4, 4) == Some(2))?; // SHT_SYMTAB
    let (off, size, strtab) = (sh(st, 0x18, 8)? as usize, sh(st, 0x20, 8)? as usize, sh(st, 0x28, 4)? as usize);
    let str_off = sh(strtab, 0x18, 8)? as usize;
    let mut best: Option<(u64, u32)> = None;
    for k in 0..size / 24 {
        let e = off + k * 24;
        let (name, info, value) = (rd(e, 4)? as u32, rd(e + 4, 1)? as u8, rd(e + 8, 8)?);
        // functions and untyped labels (the engine's asm), named, at or below a
        if name != 0 && matches!(info & 0xF, 0 | 2) && value <= a && value >= 0xffff_ffff_8000_0000 && best.is_none_or(|b| value > b.0) {
            best = Some((value, name));
        }
    }
    let (value, name) = best?;
    let s = str_off.checked_add(name as usize)?;
    let len = f.get(s..)?.iter().take(512).position(|&c| c == 0)?;
    Some((f.get(s..s + len)?, a - value))
}

/// Rust legacy mangling (_ZN 4core 9panicking 5panic 17h<hash> E) as core::panicking::panic; anything else as is.
fn demangle(o: &mut Out, name: &[u8]) {
    fn txt(b: &[u8]) -> &str {
        core::str::from_utf8(b).unwrap_or("?")
    }
    let Some(mut r) = name.strip_prefix(b"_ZN") else {
        let _ = o.write_str(txt(name));
        return;
    };
    let mut first = true;
    loop {
        let d = r.iter().take_while(|c| c.is_ascii_digit()).count();
        let Some(n) = txt(&r[..d]).parse::<usize>().ok().filter(|&n| d > 0 && n <= r.len() - d) else { break };
        let seg = &r[d..d + n];
        r = &r[d + n..];
        if seg.len() == 17 && seg[0] == b'h' && seg[1..].iter().all(|c| c.is_ascii_hexdigit()) {
            continue; // the hash
        }
        if !first {
            let _ = o.write_str("::");
        }
        let _ = o.write_str(txt(seg));
        first = false;
    }
}

// ---- RINGZERO_FAULTTEST=1 builds only: `!fault KIND` (shell.rs) ----
pub const TEST: bool = match option_env!("RINGZERO_FAULTTEST") {
    Some(s) => s.len() == 1 && s.as_bytes()[0] == b'1',
    None => false,
};
pub const TEST_KINDS: &str = "pf de ud gp panic stack runstack locks";

#[inline(never)]
fn deep(n: u64) -> u64 {
    let a = [n; 64];
    core::hint::black_box(&a);
    if n == u64::MAX { 0 } else { deep(n + 1) + a[3] }
}

struct Boom;

impl fmt::Display for Boom {
    fn fmt(&self, _: &mut fmt::Formatter) -> fmt::Result {
        unsafe { core::ptr::read_volatile(0xdead_b000usize as *const u64) };
        Ok(())
    }
}

/// Trigger a fault of KIND; returns only for an unknown KIND.
pub fn test(kind: &str) {
    unsafe {
        match kind {
            "pf" => {
                core::ptr::read_volatile(0xdead_b000usize as *const u64);
            }
            "de" => asm!("xor eax, eax", "xor edx, edx", "div {0:e}", in(reg) 0u32, out("eax") _, out("edx") _),
            "ud" => asm!("ud2"),
            "gp" => {
                core::ptr::read_volatile(0x8000_0000_0000_0000usize as *const u64); // non-canonical
            }
            "panic" => panic!("fault test (!fault panic)"),
            "stack" => {
                deep(0);
            }
            "runstack" => crate::upy::on_stack(&mut || {
                deep(0);
            }),
            // fault while holding the log lock and the console lock: the dump must still print both
            "locks" => crate::log::last(1, |_| crate::println!("{}", Boom)),
            _ => crate::println!("usage: !fault {}", TEST_KINDS),
        }
    }
}
