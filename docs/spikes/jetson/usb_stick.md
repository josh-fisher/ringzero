# Stage 0 on the Jetson: boot the hello EFI app once (only with the user's OK)

The app keeps UEFI boot services, writes nothing (no NVRAM, no disk) and returns to the firmware menu on a key
press. Booting it means a reboot: the services on the board stop until Linux is back.

Build (any host with rustup; the toolchain file pins 1.92.0):

```sh
cd docs/spikes/jetson/hello-efi
rustup target add aarch64-unknown-uefi --toolchain 1.92.0
cargo build --release --target aarch64-unknown-uefi
# -> target/aarch64-unknown-uefi/release/rz-hello-aa64.efi (PE32+ EFI application, AArch64, about 13 KB)
```

Stick (FAT32, MBR or GPT, any size):

```
EFI/BOOT/BOOTAA64.EFI      <- rz-hello-aa64.efi, so the boot menu lists the stick as a removable device
rz-hello-aa64.efi          <- the same file, to start it from the UEFI Shell
```

On the board:

1. Shut Linux down cleanly, plug the stick, connect HDMI + a USB keyboard (or the serial console), power on.
2. During the 5 s prompt press Esc (or F11) for the boot manager.
3. Pick the USB device. Or pick "UEFI Shell", then `map -r`, `fs1:` (the stick, check with `ls`),
   `rz-hello-aa64.efi`.
4. Read or photograph the output, press a key: back in the menu. Pick the NVMe entry or reset; with the stick
   unplugged the normal boot order runs.

Expected output (values to fill in from the board):

```
ringzero aa64 hello (T104 stage 0): EFI app, boot services kept, nothing written
firmware: ... rev ..., UEFI 2.x
cpu: EL2 MIDR 0x4e0f0040 ...          (EL1 or EL2: which one the firmware runs at)
     dotprod false i8mm false fp16 true ...
timer: CNTFRQ_EL0 ... Hz
memory map: ... MiB conventional, largest free ...
config table: device tree (DTB) at ... (magic 0xd00dfeed, ... bytes)
```

Nothing in this procedure changes BootOrder or the boot entries: the boot manager choice is one time.
