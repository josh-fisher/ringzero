## MODIFIED Requirements

### Requirement: Settings survive hibernation only in part
A resumed hibernation image SHALL restore temperature, think, constrain, compact, color, rounds, the compaction count, the transcript and the snapshot pool cap; the other settings SHALL start at their defaults. An image written before color was saved (extra version 1) SHALL still resume, with color on, and one written before rounds was saved (extra version 2) SHALL resume with the build default of rounds.
Source: kernel/src/hib.rs key, apply, XVER; kernel/src/snap.rs hib_save, txt

#### Scenario: Keyboard after resume
- **WHEN** the user sets `!kbd us`, powers off and boots again into the resumed conversation
- **THEN** the keyboard layout is it again

#### Scenario: Color after resume
- **WHEN** the user sets `!set color off`, powers off and boots again into the resumed conversation
- **THEN** the prompt has no escape codes

#### Scenario: Rounds after resume
- **WHEN** the user sets `!set rounds 3`, powers off and boots again into the resumed conversation
- **THEN** the tool round limit is 3

## ADDED Requirements

### Requirement: Settings file written
Every applied change of temperature, think, compact, constrain, color or rounds (from `!set`, its shortcuts or the agent's set_setting) SHALL write all six to `/var/lib/ringzero/settings`, a comment line then one `key=value` line each, by writing `settings.new` there and renaming it over `settings`. Changes of the other settings SHALL not write the file.
Source: kernel/src/setfile.rs KEYS, changed; kernel/src/shell.rs set_setting

#### Scenario: File after a change
- **WHEN** the user types `!set rounds 5`
- **THEN** `!cat /var/lib/ringzero/settings` shows `rounds=5` and the five other saved settings

### Requirement: Settings file loaded
A boot that resumes no hibernation image (none, or a key that differs, as after an upgrade) SHALL apply the settings file (`settings.new` if `settings` is missing) through set_setting; an unknown key or a refused value SHALL be skipped with one `settings: ... skipped` log line. The boot logs `settings: N values loaded from <path>`, or `settings: no /var/lib/ringzero/settings, defaults`.
Source: kernel/src/setfile.rs load; kernel/src/hib.rs boot

#### Scenario: Upgrade keeps the settings
- **WHEN** the user types `!set temperature 0.7` and `!set rounds 5`, powers off, and boots a newer kernel that does not resume the image
- **THEN** the log has `settings: 6 values loaded from /var/lib/ringzero/settings` and temperature is 0.7, rounds 5

#### Scenario: Bad line skipped
- **WHEN** the file has `rounds=99` and `cores=2` and the boot resumes no image
- **THEN** both lines are skipped with a log line each, rounds keeps its default and the other values load

#### Scenario: No file
- **WHEN** the disk has no settings file and the boot resumes no image
- **THEN** the log has `settings: no /var/lib/ringzero/settings, defaults` and every setting has its default
