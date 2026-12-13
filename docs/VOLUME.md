# Volume

[Русская версия](VOLUME.ru.md)

Code: `dotvoice/src/volume.rs`, applied in `dotvoice/src/edge.rs`; leveling of sources:
`dotvoice/src/loudness.rs`.

## How volume works on the Echo (EchoMuse 2.20.0)

- Level 0..127 is EchoMuse's software volume (`speaker/swvolume.go`): 0.5 dB a step, 127 is
  full, 0 is silence, 1 is −63 dB. The DAC stays at unity gain.
- The Dot 2 uses the "stock sound" profile: volume is applied before the output chain and
  raised by +10 dB (`CeilingDb`), then come speaker EQ (+26 dB at 175 Hz, +12 dB high shelf),
  a multiband compressor and a limiter. So the speaker plays louder than the level suggests.
- With the official firmware the buttons on the case only move between 57 (−35 dB) and 127,
  2 levels (1 dB) a press, and from any level below 57 a press jumps to 57. Own firmware since
  v2.20.0-dot2.2 (capability `volume_low`): below 57 the buttons go on 4 levels (2 dB) a press
  down to 13 (−57 dB), and back up the same way; from under 13 any press sets 13. An explicit
  `volume_set` command ignores the floor and can set any level 0..127.
- `startupVolume` from the firmware config is applied once after the Echo boots.

## The scale

One 0..10 scale (0..1 inside) for the page, voice commands, buttons, night mode, morning,
alarms and scenes. dotvoice is the only source of truth; the volume is kept in
`state_dir/volume-v2.json`.

| Scale | 0 | 0.1 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dB below full | silence | −58 | −48 | −40 | −34 | −28.5 | −23 | −17 | −13 | −8.5 | −4 | 0 |
| Echo level | 0 | 11 | 31 | 47 | 58 | 70 | 82 | 93 | 102 | 110 | 118 | 127 |

- The curve follows decibels, like Android's media volume: about 4 dB a step at the top and
  8–10 dB at the bottom. "Half as loud" is about one step low down and two steps up high.
- "1" is 13 dB quieter than the Echo's button floor; the page slider goes down to −58 dB in
  steps of 0.1.
- After the Echo reboots, dotvoice sends its own level as `startupVolume`, not the value from
  the config.
- Buttons on the case: every change is logged. Below the floor, "quieter, quieter" is
  recognized by the second press (57 → 55 right after the jump to 57): the volume is set 2 dB
  below the previous one for each press. A single "quieter" press at a low volume still jumps
  to 57: that is the firmware. With `volume_low` firmware there is nothing to guess: the level
  from a button is taken as it is.
- The echo of dotvoice's own commands (`volume_state` after its `volume_set`) doesn't count as
  a button press, so an alarm's volume isn't saved as the normal volume.
- Night mode (2) is −40 dB; an alarm (7) is −13 dB.

## Leveling sources

- One measurement, then a fixed correction (since 2026-12-10; before that the gain adjusted
  all the time and the volume drifted within a track). The first time a source plays, its level
  is measured: RMS after a 100 Hz filter (close to LUFS), without blocks below −45 dB and
  without blocks 10 dB below the average (a quiet intro, a host talking). The gain doesn't
  change while measuring. After 60 s of sound (voice: 4 s) the correction is set once, over
  about 1 s, and remembered.
- Targets: music (radio, podcasts, Spotify) −16 dB RMS, the assistant's voice −19 dB RMS.
  Limits +9/−12 dB (voice +12/−12). The boost is capped so that the peaks of 95 % of blocks
  fit; rare peaks above −1 dB are limited softly.
- Corrections are kept in `state_dir/levels.json`, key `kind:name` (a station,
  `spotify:Spotify`, `voice:<engine>`), and don't change afterwards. To measure a source again,
  delete its key from the file. The old `loudness.json` is only the starting guess during the
  first measurement.
- Spotify: one correction for all of Spotify. librespot's normalisation doesn't work on the
  speaker (soloist backend), so tracks differ as much as their masters do.
- AirPlay is not leveled: the phone's slider sets the volume, within 30 dB
  (`volume_range_db` in `<pipe>.conf`, written by dotvoice): −20 from an iPhone is −13.5 dB,
  the top is 0 dB. shairport-sync's default used its mixer's whole range, −20 gave −43 dB, and
  AirPlay was inaudible on a quiet speaker (10.12.2026). Sleep sounds keep their own
  quiet `sound_gain`.
- Voice over music: `responseLevel = "medium"` in `[edge.device_config]` makes the Echo raise
  the voice by 6 dB, never above full volume, so the voice ends up about 3 dB louder than the
  music. During a conversation the music is ducked by 18 dB (`duckDb`).

## Not done

- No acoustic measurement: the levels follow the firmware's volume law, not a microphone. The
  Dot 2's compressor and EQ change the real loudness, most of all near the top.
- The targets −16/−19 dB RMS are typical mastering levels, not tuned by ear. Adjust them if
  music sounds quieter or the voice gets lost.
- The server mode hook (`controller-hook/dotvoice_hook.py`) still uses EchoMuse's volume law.
