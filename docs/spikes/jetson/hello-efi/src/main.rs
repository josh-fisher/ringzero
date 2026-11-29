// rz-hello-aa64: stage 0 of ringzero on an AArch64 UEFI board (T104). A plain EFI application, no crates.
// It stays inside boot services and returns to the firmware on a key press, so it changes nothing on the board:
// no ExitBootServices, no writes to NVRAM, no boot entries. It prints what the bare-metal port needs to know:
// the firmware, the exception level, the CPU features (dotprod, fp16, i8mm), the timer frequency, the UEFI memory
// map and whether the firmware hands over a device tree or ACPI tables.
#![no_std]
#![no_main]

use core::ffi::c_void;
use core::fmt::{self, Write};

#[repr(C)]
struct Header { sig: u64, rev: u32, size: u32, crc: u32, _r: u32 }

#[repr(C)]
struct TextOut { reset: usize, output_string: extern "efiapi" fn(*mut TextOut, *const u16) -> usize }

#[repr(C)]
struct Key { scan: u16, ch: u16 }

#[repr(C)]
struct TextIn { reset: usize, read_key: extern "efiapi" fn(*mut TextIn, *mut Key) -> usize, wait_for_key: *mut c_void }

#[repr(C)]
struct Guid(u32, u16, u16, [u8; 8]);

#[repr(C)]
struct CfgTable { guid: Guid, table: *const c_void }

#[repr(C)]
struct SystemTable {
    hdr: Header,
    vendor: *const u16,
    fw_rev: u32,
    _in_h: *mut c_void,
    con_in: *mut TextIn,
    _out_h: *mut c_void,
    con_out: *mut TextOut,
    _err_h: *mut c_void,
    _err: *mut TextOut,
    _rt: *mut c_void,
    boot: *const BootServices,
    n_cfg: usize,
    cfg: *const CfgTable,
}

// only the entries used here; the rest are kept as opaque slots so the offsets match the UEFI spec
#[repr(C)]
struct BootServices {
    hdr: Header,
    _tpl: [usize; 4], // RaiseTPL, RestoreTPL, AllocatePages, FreePages
    get_memory_map: extern "efiapi" fn(*mut usize, *mut u8, *mut usize, *mut usize, *mut u32) -> usize,
    _pool: [usize; 4], // AllocatePool, FreePool, CreateEvent, SetTimer
    wait_for_event: extern "efiapi" fn(usize, *const *mut c_void, *mut usize) -> usize,
    _mid: [usize; 18], // SignalEvent .. GetNextMonotonicCount
    _stall: usize,
    set_watchdog: extern "efiapi" fn(usize, u64, usize, *const u16) -> usize,
}

struct Con(*mut TextOut);

impl Write for Con {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        let mut buf = [0u16; 128];
        let mut n = 0;
        for c in s.chars() {
            if c == '\n' {
                buf[n] = b'\r' as u16;
                n += 1;
            }
            buf[n] = if (c as u32) < 0x10000 { c as u16 } else { b'?' as u16 };
            n += 1;
            if n >= buf.len() - 3 {
                buf[n] = 0;
                (unsafe { &*self.0 }.output_string)(self.0, buf.as_ptr());
                n = 0;
            }
        }
        buf[n] = 0;
        (unsafe { &*self.0 }.output_string)(self.0, buf.as_ptr());
        Ok(())
    }
}

macro_rules! sysreg {
    ($name:literal) => {{
        let v: u64;
        unsafe { core::arch::asm!(concat!("mrs {}, ", $name), out(reg) v, options(nomem, nostack)) };
        v
    }};
}

const DTB: Guid = Guid(0xb1b621d5, 0xf19c, 0x41a5, [0x83, 0x0b, 0xd9, 0x15, 0x2c, 0x69, 0xaa, 0xe0]);
const ACPI20: Guid = Guid(0x8868e871, 0xe4f1, 0x11d3, [0xbc, 0x22, 0x00, 0x80, 0xc7, 0xc7, 0x3c, 0x88]);
const SMBIOS3: Guid = Guid(0xf2fd1544, 0x9794, 0x4a2c, [0x99, 0x2e, 0xe5, 0xbb, 0xcf, 0x20, 0xe3, 0x94]);

fn same(a: &Guid, b: &Guid) -> bool {
    a.0 == b.0 && a.1 == b.1 && a.2 == b.2 && a.3 == b.3
}

static mut MAP: [u8; 32768] = [0; 32768];

#[export_name = "efi_main"]
extern "efiapi" fn efi_main(_image: *mut c_void, st: *const SystemTable) -> usize {
    let st = unsafe { &*st };
    let bs = unsafe { &*st.boot };
    let mut o = Con(st.con_out);
    (bs.set_watchdog)(0, 0, 0, core::ptr::null()); // no firmware reset while the text sits on the screen

    let _ = write!(o, "\nringzero aa64 hello (T104 stage 0): EFI app, boot services kept, nothing written\n");
    let _ = write!(o, "firmware: ");
    let mut p = st.vendor;
    while !p.is_null() && unsafe { *p } != 0 {
        let c = unsafe { *p };
        let _ = o.write_char(char::from_u32(c as u32).unwrap_or('?'));
        p = unsafe { p.add(1) };
    }
    let _ = write!(o, " rev {:#x}, UEFI {}.{}\n", st.fw_rev, st.hdr.rev >> 16, (st.hdr.rev & 0xffff) / 10);

    let el = sysreg!("CurrentEL") >> 2 & 3;
    let midr = sysreg!("MIDR_EL1");
    let isar0 = sysreg!("ID_AA64ISAR0_EL1");
    let isar1 = sysreg!("ID_AA64ISAR1_EL1");
    let pfr0 = sysreg!("ID_AA64PFR0_EL1");
    let mmfr0 = sysreg!("ID_AA64MMFR0_EL1");
    let _ = write!(o, "cpu: EL{} MIDR {:#x} (implementer {:#x} part {:#x}) MPIDR {:#x}\n", el, midr, midr >> 24 & 0xff,
        midr >> 4 & 0xfff, sysreg!("MPIDR_EL1"));
    let _ = write!(o, "     dotprod {} i8mm {} fp16 {} asimd {} PARange {} (ISAR0 {:#x} ISAR1 {:#x} PFR0 {:#x})\n",
        isar0 >> 44 & 0xf != 0, isar1 >> 52 & 0xf != 0, pfr0 >> 16 & 0xf == 1, pfr0 >> 20 & 0xf != 0xf,
        mmfr0 & 0xf, isar0, isar1, pfr0);
    let _ = write!(o, "timer: CNTFRQ_EL0 {} Hz\n", sysreg!("CNTFRQ_EL0"));

    let (mut size, mut key, mut dsz, mut dver) = (32768usize, 0usize, 0usize, 0u32);
    let base = unsafe { core::ptr::addr_of_mut!(MAP) as *mut u8 };
    let r = (bs.get_memory_map)(&mut size, base, &mut key, &mut dsz, &mut dver);
    if r != 0 || dsz == 0 {
        let _ = write!(o, "memory map: GetMemoryMap status {:#x}\n", r);
    } else {
        let (mut conv, mut big, mut bigbase, mut total) = (0u64, 0u64, 0u64, 0u64);
        let n = size / dsz;
        for i in 0..n {
            let d = unsafe { base.add(i * dsz) };
            let ty = unsafe { (d as *const u32).read_unaligned() };
            let phys = unsafe { (d.add(8) as *const u64).read_unaligned() };
            let pages = unsafe { (d.add(24) as *const u64).read_unaligned() };
            total += pages;
            if ty == 7 {
                conv += pages;
                if pages > big {
                    big = pages;
                    bigbase = phys;
                }
            }
        }
        let _ = write!(o, "memory map: {} entries, {} MiB described, {} MiB conventional, largest free {} MiB at {:#x}\n",
            n, total >> 8, conv >> 8, big >> 8, bigbase);
    }

    for i in 0..st.n_cfg {
        let c = unsafe { &*st.cfg.add(i) };
        let name = if same(&c.guid, &DTB) { "device tree (DTB)" } else if same(&c.guid, &ACPI20) { "ACPI 2.0 RSDP" }
            else if same(&c.guid, &SMBIOS3) { "SMBIOS 3" } else { continue };
        let _ = write!(o, "config table: {} at {:p}", name, c.table);
        if same(&c.guid, &DTB) {
            let m = unsafe { (c.table as *const u32).read_unaligned() }.swap_bytes();
            let len = unsafe { (c.table as *const u32).add(1).read_unaligned() }.swap_bytes();
            let _ = write!(o, " (magic {:#x}, {} bytes)", m, len);
        }
        let _ = write!(o, "\n");
    }

    let _ = write!(o, "press any key to return to the firmware menu\n");
    let ci = unsafe { &*st.con_in };
    let mut idx = 0usize;
    (bs.wait_for_event)(1, &ci.wait_for_key, &mut idx);
    let mut k = Key { scan: 0, ch: 0 };
    (ci.read_key)(st.con_in, &mut k);
    0
}

#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    loop {
        unsafe { core::arch::asm!("wfe") };
    }
}
