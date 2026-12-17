# Changelog

Notable changes to `praatfan-core-rs` (the crate) and `praatfan_gpl` (its
Python bindings).

## [0.2.0] - 2026-12-17

Everything prepared as 0.1.19 plus the fixes below. The version matches
praatfan-core-clean's 0.2.0. **Two defaults change:** MP3 timing, and bands
whose upper edge is at or below the lower one (both now as Praat).

### Added

- **Four Praat settings in the pipe**, shared with praatfan-core-clean
  (its `docs/pipe-params-0119.md`; the clean engine shipped them in its
  0.1.18). Each is optional; omitted, the output is unchanged.
  - `formant_burg.max_num_formants` takes any positive multiple of 0.5 (5.5
    = 11 LPC poles, as Praat); the result has `F1..F{floor(n)}`.
  - `intensity.subtract_mean` (Praat's "Subtract mean", default true).
  - `pitch_ac` / `pitch_cc` `max_candidates` (default 15, counting the
    unvoiced candidate; at least 2).
  - `pitch_ac` / `pitch_cc` `very_accurate` (default false): Praat's "Very
    accurate" (AC: Gaussian window twice as long; CC: SINC700 peaks).
  All match parselmouth 0.4.7 (pitch ≤ 1e-7 Hz, formants ≤ 1e-8 Hz,
  intensity ≤ 2e-14 dB, frame grids identical).
- **Praat's own MP3 timing**: `Mp3Timing::Praat` (Rust
  `DecodeOptions::mp3_timing`), Python `from_file(..., mp3_timing=...)`,
  WASM `Sound.from_bytes_channels_timing(bytes, ext, ...)`, and the pipe's
  shared `"gapless": "praat"`. The sound has as many samples, at the same
  times, as Praat's `Read from file` (exact length on 9 test channels;
  values within 1.6e-6, from our decoder rather than libmad, so not
  bit-identical). See DIVERGENCES.md §10.

### Changed

- **MP3 now follows Praat's timing by default** (user decision). Every MP3
  result changes: the sound starts and ends where Praat's does instead of
  carrying the encoder delay (e.g. 1105 samples late) and padding. The old
  timing stays available as `Mp3Timing::Legacy`, Python
  `mp3_timing="legacy"`, WASM `from_bytes_channels_timing(..., "legacy")`,
  and pipe `"gapless": false`. `exact_mp3_timing(false)` /
  `from_bytes_channels_with(..., false)` now mean the default.

### Fixed

- **Band energy with `f_max <= f_min`** is the energy of the whole spectrum,
  as in Praat. A reversed band (1003..110 Hz) used to give 0, and
  `f_min = 3000, f_max = 0` gave 3000 Hz to Nyquist: pass the Nyquist
  frequency for that. Only `0, 0` was right before. Affects
  `Spectrum.get_band_energy` in every binding and the pipe's `band_energy`.
- **WAV files are read by our own reader, which follows Praat's.** Now read:
  files shorter than their header says (the missing samples are zero, as in
  Praat; short files of this kind failed to open, longer ones lost the
  missing part), files of unknown length as ffmpeg or sox write to a pipe,
  and A-law and mu-law. Checked against parselmouth 0.4.7 on mono and stereo
  8/16/24/32-bit, 32/64-bit float, A-law and mu-law files, intact and
  truncated: identical samples. Undamaged files that opened before decode to
  the same values. NIST SPHERE still goes through desphere.
- **Pitch floors below 10 Hz and intensity minimum pitch below 1 Hz** are
  now honoured, as in Praat; they were silently raised to 10 Hz / 1 Hz,
  giving a different frame grid (e.g. `pitch_ac` floor 5 Hz on a 1.6 s file:
  18 frames, Praat 7). Affects pitch, harmonicity and intensity in every
  binding. Sounds shorter than the resulting window return empty objects
  (Praat errors). Floors ≥ 10 Hz / 1 Hz are unchanged. Very low floors make
  the CC methods very slow, as in Praat.
- **32-bit integer and 64-bit float WAV** decode at full precision (they went
  through 32-bit floats, up to 3e-8 off). Now bit-identical to parselmouth,
  like every other WAV and FLAC encoding, which are unchanged.
- **Pipe `spectral_moments` / `band_energy`** return null for a time whose
  window lies outside the sound or holds no sample. They used to return the
  whole sound's spectrum there, or fail the request for a window shorter
  than one sample.
- The WAV fallback reader returns an error instead of panicking on a read
  error partway through a file (Python saw a `PanicException`).
- **Pipe memory:** `sound` and `spectrogram` payloads are encoded in blocks
  and the binary streams its response, halving peak memory (a 30-minute
  44.1 kHz `sound` request: 2.9 → 1.45 GB, 4.1 → 2.6 s). New
  `pipe::write_response_for_file`.

### Documentation

- DIVERGENCES.md §11 lists the inputs Praat refuses or repairs that we
  accept (a few out-of-range settings); `gapless: true` trims
  only what the MP3 records (LAME/Xing tag); the Python README says
  `from_file` averages channels; the WASM README lists
  `from_bytes_channels_with`.

## [0.1.18] - 2026-12-15

Adds the pipe features praatfan-core-clean ships in its 0.1.18, so R can
use them with either engine. No existing output changes. (Release
candidate: 0.1.18-rc1, 2026-12-03.)

### Added

- **Pipe analysis `sound`**: returns the decoded mono samples every other
  analysis in the request sees (`samples_b64`, `f64le` bit-exact or
  `f32le`), optionally only those whose centre time is within
  `start_time`/`end_time`, with `sample_rate`, `n_samples`, `first_sample`
  and `x1`. Same interface as praatfan-core-clean's `docs/pipe-sound.md`,
  so R can fetch the Sound through either engine; works in the pipe binary
  and the WASM/V8 bundles alike. Byte-identical to the clean engine on WAV,
  FLAC, Ogg and SPHERE; MP3 differs by the encoder delay (DIVERGENCES.md
  §10) unless `gapless` is set.
- **Pipe request key `gapless`** (top level, next to `channel`; shared with
  praatfan-core-clean): `true` trims the MP3 encoder delay and padding
  when the file records them (LAME/Xing info tag), `false` keeps them as
  before. Absent or `null` keeps this engine's
  default (`false`), so no existing result changes. Other formats decode the
  same either way. Refused with in-memory samples. This is the pipe's form
  of `exact_mp3_timing`.

## [0.1.17] - 2026-12-02

Released after two release candidates (0.1.17-rc1, a tag only, and
0.1.17-rc2, a GitHub pre-release). The Python/WASM APIs gain one option
(exact MP3 timing); everything else that decoded or analysed before gives
the same output, except Ogg Vorbis length and the browser-WASM long-sound
case below.

### Fixed

- **NIST SPHERE files named `.wav`** (TIMIT and other LDC corpora) failed
  in `Sound.from_file` / `from_file_channels` with `Ill-formed WAVE file:
  no RIFF tag found`: hound's error was returned before the desphere
  fallback ran. They now decode; a `.wav` that is neither RIFF nor SPHERE
  still reports hound's error. `.sph` files and in-memory decoding were
  not affected.
- **Web demo file picker** now offers SPHERE files (`.sph`, `.nist`,
  `.wv1`, `.wv2`); `accept="audio/*"` hid them. Drag and drop already
  worked.
- **Long sounds in the browser WASM build**: resampling, and so formant
  analysis, crashed past about 2^26 samples (~25 min at 44.1 kHz) with a
  "capacity overflow" panic, because the whole-sound FFT low-pass did not fit
  in wasm32 memory. The browser build now falls back to a chunked low-pass
  only when the whole-sound one cannot be allocated: sounds that worked keep
  exactly their output, longer ones (tested to 1 h at 48 kHz) work and differ
  from Praat by under one 16-bit LSB (DIVERGENCES.md §9). Native builds and
  the embedded-V8 bundle are unchanged. New features: core
  `chunked-lowpass`, enabled by the wasm crate's defaults.
- **Ogg Vorbis decodes are no longer too long.** The end padding recorded
  in the stream was kept (128 samples on the test fixture); it is now
  trimmed, so the length matches the original recording. Timestamps do not
  move (the padding was at the end). Praat cannot read Ogg, so there is no
  Praat behaviour to keep.

### Added

- **Exact MP3 timing, opt-in.** An MP3 carries the encoder's delay and end
  padding (1105 samples late and 1152 samples long for an ffmpeg/LAME
  encode); we decode them as audio, so every MP3 timestamp is late by the
  delay. That is a known bug, **kept as the default for Praat
  compatibility**: Praat's own MP3 reader is late too (1056 samples at
  24 kHz, 1632 at 44.1 kHz in our test), and fixing ours would move it
  further from Praat. Ask for the original recording's timing with
  `DecodeOptions::default().exact_mp3_timing(true)` and
  `Sound::from_file_with` / `from_file_channels_with` /
  `from_bytes_channels_with` (Rust), `Sound.from_file(path,
  exact_mp3_timing=True)` (Python), or
  `Sound.from_bytes_channels_with(bytes, ext, true)` (WASM). The default
  output is unchanged for MP3, WAV, FLAC and SPHERE (verified bit for bit
  on all fixtures). The pipe keeps the default (DIVERGENCES.md §10).

## [0.1.16] - 2026-11-08

One fix on top of 0.1.15 (as reissued at aae89ae). The praatfan engines go
to PyPI together at 0.1.16. The Python/WASM APIs and the pipe's JSON
protocol are unchanged.

### Fixed

- **Frame-to-sample index on ties** (formant, pitch AC/CC and so HNR,
  spectrogram): when a frame centre fell a few ulps below a sample boundary,
  we took the sample before it and Praat the one after (Praat's
  `Sampled_xToLowIndex` adds 1.0 *before* the floor, which rounds up). That
  frame then differed, e.g. F2 by 0.4 Hz and F3 by 9 Hz on two VTR files
  (automatic time step, 5000 Hz ceiling, frame at sample ~16384), up to
  88 Hz on TIMIT with a 6000 Hz ceiling. All such frames now match Praat
  (F1-F5, B1-B5 within 2e-9 Hz). Rare: no output changed on 40 TIMIT files
  x 11 configurations, and the parameter sweep is unchanged (914/1014 exact).
  Shared helper `utils::praat_low_index0`.

## [0.1.15] - 2026-11-02

Bug-fix release: AC harmonicity now matches Praat exactly, pitch and CC
harmonicity lose their last residual error, and a parameter sweep against
parselmouth (`scripts/parity_sweep.py`: 13 signals, 8-44.1 kHz, short, silent,
noisy, DC-offset; every analysis and query over a grid of parameters) found
and closed a series of gaps away from the default parameters. Query helpers
now follow Praat too (*Changed*); new API is under *Added*; one Rust removal is flagged **breaking** under *Changed*.

### Fixed (parameter-sweep gaps)

- **Formant (burg)**: no more parameter clamping (window length was clamped
  to 0.01-0.1 s, ceiling to >= 1000 Hz and <= Nyquist, formants to <= 10), so
  e.g. a 0.005 s or 0.2 s window gave a different frame grid. The sound is
  now resampled to 2 x ceiling *upwards* too, as Praat does (an 8 kHz file
  with a 5500 Hz ceiling is analysed at 11 kHz; it used to be analysed at
  4000 Hz). Sounds shorter than the window are analysed as one frame, as in
  Praat (they returned no frames). Roots are kept on Praat's
  `50 <= f <= nyquist - 50` rule with no bandwidth test.
- **Resampled sounds lost Praat's `x1`.** Praat keeps `xmin`/`xmax` and
  centres the new samples (`x1 = (xmin + xmax - (n-1)/fs) / 2`); we assumed
  `x1 = xmin + dx/2`, which shifted every formant frame by up to a quarter
  sample whenever duration x 2 x ceiling is not an integer (most files at
  11025/44100 Hz, the Hillenbrand 16 kHz files at 11 kHz). `Sound` now keeps
  Praat's `x1` (exposed as `Sound.x1` in Python), computed with Praat's exact
  arithmetic. This also fixed the real-stereo FLAC fixture's one 2.2 Hz
  formant frame.
- **Extracted parts keep Praat's time domain**: `extract_part` returns a
  Sound whose `end_time` is the requested end (Praat's `xmax`), not
  `start + n / fs`, and resampling keeps the source's domain. Before, a part
  cut at times that are not on the sample grid resampled onto a grid shifted
  by a fraction of a sample, so FormantPath/Formant frames on such parts
  were slightly off (reported by fwr on Hillenbrand m01*, up to 3.6 Hz).
- **FormantPath candidate framing** now follows `Sound_into_LPC` exactly
  (frame start from the window *duration*, `round(duration x fs)` samples,
  ties-up rounding), and the shared frame grid uses Praat's
  `Sampled_shortTermAnalysis` expression on the middle-ceiling sound (the
  standalone-Formant `t1` formula is algebraically equal but can differ by
  an ulp, which moves frames centred on a sample tie). With the `x1` fix, Hillenbrand 1995 FormantPath parity
  (4827 values, framing fixes alone): within 0.01 Hz 36.8% -> 99.8%,
  within 1 Hz 98.82% -> 99.83%, P99 1.22 -> 0.000 Hz,
  median 0.019 -> 0.0000 Hz.
- **FormantPath path finder**: frame formant counts are Praat's real counts,
  not the NaN-padded length (frequency-change and Q terms were divided by 4
  where Praat divides by 3), and the stress model keeps under-determined
  tracks as Praat does (zero-model chi-squared, negative degrees of
  freedom) instead of making the whole stress undefined. With the framing
  fixes above, **all 1609 Hillenbrand tokens now match Praat on F1-F3 within
  5e-7 Hz** (max error was 50.8 Hz on w32aw).
- **Resample**: an exact doubling now uses Praat's FFT upsampler
  (`Sound_upsample`) instead of sinc interpolation (was off by up to 0.046);
  sinc interpolation takes Praat's cubic branch where the depth is clipped to
  2 at the edges (the second sample from each end was off by up to 7e-6).
  All directions now agree with Praat to <= 5e-13.
- **CC harmonicity / CC pitch**:
  - the silence gate measured the local peak over the whole window instead of
    +/- half a longest period, so with `periods_per_window != 1` frames Praat
    calls silent came out voiced (HNR CC off by ~210 dB on several frames per
    file at ppw 1.5-2);
  - the correlation is now computed as Praat does, by direct summation with a
    running energy term (compensated sums for Praat's `long double`), not by
    FFT. FFT rounding ripple made fake maxima on constant stretches (digital
    silence, DC offset), giving +48..+85 dB where Praat has -200 dB. CC pitch
    is ~2.6x slower and CC HNR ~1.2x (10-minute 24 kHz file, 20 threads:
    1.06 -> 2.8 s and 2.8 -> 3.3 s).
- **AC pitch / AC HNR frames were one sample short**: the frame copy treated
  Praat's inclusive `endSample` as exclusive, dropping the last (small-weight)
  sample. Strengths were off by up to 1e-5 and F0 by up to 3e-5 Hz (7e-4 Hz
  on 8 kHz input). Now strengths agree to ~1e-15 and F0 to ~3e-8 Hz, with
  many frames bit-identical.
- **Pitch peak refinement in Praat's coordinates**: the first-pass sinc
  strength and the Brent refinement now run on the 1-based index of the
  `-brent_ixmax..=brent_ixmax` slice, as Praat does (Brent's tolerance scales
  with |x|), and Brent uses Praat's machine epsilon 2^-53 (`dlamch`), not
  `f64::EPSILON`. Most CC frames are now bit-identical to Praat. Gaussian
  windows (AC_GAUSS, formant) use Praat's operation order.
- **Pitch with `silence_threshold = 0`**: the unvoiced candidate's strength
  was 0 instead of Praat's `voicing_threshold`, flipping voicing on ~25% of
  frames (F0 off by up to 289 Hz on octave errors).
- **Pitch/HNR on an all-zero sound** returned no frames; Praat returns the full
  frame grid, all unvoiced (HNR -200 dB).
- **Pitch and Formant `get_value_at_time`** follow Praat's
  `Sampled_getValueAtX`: frames are converted to the unit *before*
  interpolating (semitone/mel/ERB queries were off by up to 1 unit), the
  nearer frame decides definedness, and a missing farther frame returns the
  nearer value.
- **Unit formulas** are Praat's: ERB was Glasberg-Moore instead of
  `11.17 ln((f+312)/(f+14680)) + 43` (off by ~0.5), Bark used 600 Hz instead
  of 650 Hz, semitones `(12/ln 2) ln(f/ref)`. Formant bandwidths in Bark are
  the Bark width of `[f - b/2, f + b/2]`, as in Praat.
- **Intensity**: frame centres round as Praat does (`(x - x1)/dx + 1`, ties
  up), fixing 0.001-0.01 dB on one or two frames per file at 8/16 kHz; frame
  means use Praat's long-double `NUMmean`, so constant stretches give exactly
  -300 dB (were about -201 dB). `get_value_at_time` follows
  `Vector_getValueAtX` (Praat's nearest/linear/cubic/sinc kernels).
- **Spectrum**: FFT via the vendored FFTPACK (as Praat; was rustfft), and
  centre of gravity / moments ported exactly (long-double sums, `m3/m2^1.5`,
  `m4/m2^2 - 3`); an all-zero spectrum gives NaN (Praat: undefined), not 0.
  All moments and band energies now agree to <= 5e-13 relative.
- **Spectrogram**: FFT via FFTPACK, as Praat.
- **`Sound.extract_part`** ports `Sound_extractPart`: Praat's sample range
  (one sample fewer in general), zero-filled virtual samples, the
  `relative_width` margin, and Praat's window formulas over the whole part
  (`gaussian` = Praat Gaussian1, `kaiser` = Kaiser1).

### Changed (Praat compliance; observable)

- **`Intensity.mean()/min()/max()`** now return Praat's `Get mean`
  (energy-averaged, interpolated contour) and `Get minimum/maximum`
  (parabolic) over the whole sound; they were plain dB frame statistics
  (mean off by up to 15 dB on speech). New Praat queries with time ranges:
  `get_average(from, to, averaging)` (energy/sones/dB),
  `get_minimum/get_maximum/get_time_of_minimum/get_time_of_maximum(from, to,
  interpolation)` (none/parabolic/cubic/sinc70/sinc700).
- **`Harmonicity.mean()/standard_deviation()`** follow Praat (sounding
  frames only, as before, now with Praat's arithmetic and edge cases);
  **`min()/max()`** follow Praat's `Get minimum/maximum` (parabolic, and
  -200 frames take part, as in Praat). New `get_mean`,
  `get_standard_deviation`, and the extremum getters with time ranges.
- **`Harmonicity.get_value_at_time`** is now Praat's plain
  `Vector_getValueAtX`: -200 frames are interpolated in, as in Praat
  (DIVERGENCES §5 retired; it used to hold the defined neighbour).
- **`Sound.get_value_at_time`** defaults to Sinc70 interpolation, Praat's
  default (was linear); Python takes `interpolation=`.
- **`Sound.pre_emphasis/de_emphasis`** (Python and WASM) rescale the result
  to a 0.99 peak, as Praat's commands and parselmouth do; Python
  `normalize=False` returns the raw filter. The Rust methods stay raw;
  `Sound::scale_peak` is Praat's `Vector_scale`.
- **`Pitch.mean()/min()/max()`** return Praat's whole-sound defaults
  (interpolated mean; parabolic extrema) instead of plain frame statistics.
- **Breaking (Rust):** `Formant::get_mean(n)` / `get_min(n)` / `get_max(n)`
  are replaced by the ranged, unit-aware `get_mean(n, from, to, unit)`,
  `get_minimum(...)`, `get_maximum(...)` (see *Added*).
- Pipe: spectrum moments of an all-zero signal are `null` (Praat:
  undefined; were 0); segment extraction follows `extract_part` above.

### Added (opt-in Praat last bits)

- **`system-libm` feature** (crate and Python bindings; ignored on wasm32).
  All transcendentals now go through `src/math.rs` (enforced by
  `clippy.toml`): the pure-Rust `libm` crate by default, unchanged, or the
  platform C library with the feature. Praat calls the C library, so on the
  same host this reproduces its last bits. Measured on Linux x86-64 / glibc
  2.43 against parselmouth 0.4.7: `Sound` resampling becomes bit-identical,
  the sweep goes from 867 to 892 of 962 cases exact (no case worse), every
  pitch case is exact (the flat-peak F0 floor is gone), and the noise-frame
  formant differences on silence-padded speech drop from up to 248 Hz to
  <= 0.05 Hz. Opt-in only: results then follow the host library, as Praat's
  do. Python: `praatfan_gpl.math_backend()` reports `"libm"` or `"system"`.

### Added

- **Voice quality** (Rust `point_process` module; Python): glottal pulses
  (`Sound::to_point_process_periodic_cc(floor, ceiling)`; from a Pitch, Rust
  `PointProcess::from_sound_pitch_cc(&sound, &pitch)` / Python
  `Sound.to_point_process_cc(pitch)`; `PointProcess`), jitter (local,
  local absolute, rap, ppq5, ddp), shimmer (local, local dB, apq3, apq5,
  apq11, dda), period statistics, and Praat's **Voice report**
  (`voice_report(sound, pitch, pulses, ...)` -> dict). Ports of Praat's
  `Sound_Pitch_to_PointProcess_cc`, VoiceAnalysis and AmplitudeTier code.
  Against parselmouth: pulse times bit-identical on every sweep signal,
  jitter/shimmer within 2e-13 relative over time ranges and period /
  amplitude factors, and every voice-report field equal to Praat's printed
  value (AC and CC pitch).
- **Pitch summaries** (Rust and Python), Praat's commands with time ranges
  and units: `get_mean`, `get_standard_deviation`, `get_quantile`,
  `get_minimum` / `get_maximum` / `get_time_of_minimum` /
  `get_time_of_maximum` (interpolation "parabolic" or "none"),
  `count_voiced_frames`; `xmin` / `xmax`.
- **Formant summaries** per formant: `get_mean`, `get_standard_deviation`,
  `get_quantile`, `get_quantile_of_bandwidth`, `get_minimum` /
  `get_maximum` / `get_time_of_*`; `xmin` / `xmax`.
  Verified against parselmouth over the sweep (ranges, Hz/mel/ERB/semitones,
  Hz/Bark); where frame values match, the summaries match exactly.
- **Opt-in FormantPath path-finder corrections**
  (`FormantPath::path_finder_with_corrections`, Python keyword-only
  `minimum_final_cost=`, `single_static_cost=`; both off = exactly Praat):
  end the path at the cheapest final candidate (Praat takes the most
  expensive), and count the stress/Q terms once per frame,
  intensity-weighted (Praat adds an unweighted copy from frame 2 on).
  `parameters=[3, 3, 3]` already leaves F4 out of the search.
- `Formant::from_sound_burg_f` (Rust) and a float `max_num_formants` in
  Python `Sound.to_formant_burg` (e.g. 5.5, as in Praat: LPC order
  `round(2 x n)`).
- `Sound::get_value_at_time_interpolated` (Rust); Python
  `Sound.get_value_at_time(time, interpolation="sinc70")` accepts
  `nearest`/`linear`/`cubic`/`sinc70`/`sinc700` (default sinc70, as Praat;
  see *Changed*).
- Python `Sound.x1`; `Spectrum::get_central_moment` (Rust); window-shape
  aliases `square`, `bartlett`, `welch` (Praat's spectrogram names).
- `scripts/parity_sweep.py`: the sweep above.
- **WASM `Sound.from_bytes_channels(bytes, ext)`** (new default `decode`
  feature of the WASM crate): decodes WAV/FLAC/MP3/OGG/NIST SPHERE with this
  library's own decoders, at the file's own rate. The browser's
  `decodeAudioData` resamples to the AudioContext rate with a non-Praat
  resampler. On the fixtures the decoded samples equal parselmouth's exactly
  (same count, rate, channels, sum). The example app and the Pages demo use
  it, falling back to the browser for other formats.
- WASM option strings match Python: interpolation `sinc70`/`sinc700`, window
  aliases `square`/`bartlett`/`welch`.

### Fixed

- **Cross-correlation pitch now matches Praat's `To Pitch (cc)`** (default
  "Very accurate" = no). New `PitchMethod::FccNormal` (Praat's FCC_NORMAL,
  SINC70 peak refinement). Python `to_pitch_cc` / `to_pitch_cc_referenced`,
  WASM `to_pitch_cc` and the pipe's `pitch_cc` use it; Python takes
  `very_accurate=True` for FCC_ACCURATE (the previous behaviour, and still
  what CC harmonicity uses, as in Praat). On the fixture: max 6e-9 Hz either
  way (was 0.0065 Hz). Python users of `to_pitch_cc` see values change by
  up to a few mHz.
- **Pipe `pitch_cc` used 2 periods per window** instead of Praat's 1, so its
  frame grid (and automatic time step, 0.5/floor instead of 0.25/floor)
  never lined up with Praat's. Now grid and values match.
- **Pipe `formant_burg` `n_formants`** reported the maximum number of
  formants in every frame; it is now the per-frame count (Praat's
  `Get number of formants`).
- AC_GAUSS automatic time step (Rust `Pitch::from_sound_with_method` with
  `time_step = 0`) is computed from the periods per window as given, before
  the Gaussian doubling, as in Praat.
- Formant ceiling hints in docstrings were swapped: Praat recommends
  5000 Hz for an adult male and 5500 Hz for an adult female.
- **Pitch and Formant `get_time_of_minimum/maximum` returned undefined
  whenever the parabolic extremum value was <= 0.** Praat sets only the
  *value* to undefined there and keeps its time (e.g. F1 time of minimum,
  parabolic, on the 24 kHz fixture: Praat 1.4224 s, we returned None). Now
  every Formant min/max/time query on the fixture equals Praat, F1-F3, both
  interpolations.
- **Example app** (`wasm/examples/acoustic-analyzer`) and the Pages demo:
  missing values come back from wasm-bindgen as `undefined`, not `null`, so
  the CSV export threw and the summary means became NaN; the mean HNR also
  averaged in the -200 dB unvoiced marker. Fixed, plus a broken GitHub link.
- **AC harmonicity (`To Harmonicity (ac)`) differed from Praat by up to
  5–12 dB on a few frames**, at high HNR (`r` near 1) and short windows:
  5.11 dB at `periods_per_window = 3` on the 24 kHz fixture, 12.4 dB on the
  16 kHz one, 1.35 dB on stereo, 11.05 dB at `periods_per_window = 1`. Praat
  refines each pitch candidate on lags `-brent_ixmax..=brent_ixmax` of the
  correlation only, and its sinc interpolator clips its depth to that slice;
  we passed the whole buffer, so the AC_GAUSS method's SINC700 used a deeper
  kernel and moved `r` by ~1e-4. Now max |ΔHNR| vs parselmouth is 6e-11 dB at
  4.5, 6e-9 dB at 3.0 and 1e-6 dB at 1.0, with identical voicing, and the
  16 kHz/44.1 kHz/48 kHz/stereo fixtures are exact too. (The same applies to
  the multichannel path and to the latent AC_HANNING case where a candidate
  above `0.3/dx` is refined with SINC700.)
- **Pitch and CC harmonicity used Praat 6.2's sinc window depth**
  (`maxDepth + 0.5`) instead of 6.1.38's asymmetric depths, which is what
  parselmouth 0.4.x ships. Pitch max error vs parselmouth 0.0018 -> 0.0000 Hz
  (mono and stereo); CC HNR max 0.0019 -> 0.0000 dB.

### Documentation

- DIVERGENCES §4: the AC-HNR gap was this bug, not the parameter and not the
  FFT; table re-measured. §1–2 table re-measured (maxima now identical to
  parselmouth). DEVELOPMENT.md accuracy summary updated (CC HNR and stereo
  pitch were also listed below their measured accuracy).
- Docs checked against the code (2026-11-02): README accuracy table
  regenerated (100.0% on all 1150 points); Python and WASM READMEs now
  list every class, method, default and option string; stale DEVELOPMENT.md
  sections fixed (libm/`crate::math` rules, FFTPACK coverage, sinc depths,
  bandwidth filter, fixture rates, wheel names).
- **WASM output is bit-identical to the default native build** (measured on
  the 24/16/44.1 kHz fixtures, every analysis). The WASM/native difference
  noted in 0.1.14 is consistent with the FFTs that were still on rustfft then
  (spectrogram, CC correlation); no analysis uses rustfft any more.

## [0.1.14] - 2026-11-01

**Last-bit output changes** across most analyses, with parity against
parselmouth unchanged (formants F1–F3 159/159 within 0.0 Hz, pitch 104/104
within 0.0018 Hz, intensity/spectrum/spectrogram exact, AC/CC HNR as before,
h95 FormantPath 1609/1609 rows unchanged). The Python and pipe APIs are
unchanged.

### Changed

- **Host-independent output.** All transcendental maths goes through the
  pure-Rust `libm` crate instead of the platform C library. Previously the
  last bits depended on which code path glibc picked for the CPU (FMA/AVX2),
  so the same wheel or binary could give slightly different numbers on
  different machines. Output is now byte-identical across those paths at
  every tested sample rate (8–48 kHz). A `clippy.toml` keeps std
  transcendentals out of the library.
- AC pitch and AC HNR compute their autocorrelation with the vendored
  FFTPACK real FFT (as Praat does) instead of rustfft, whose twiddle tables
  depend on the host libm. AC pitch is ~17–21% slower and AC HNR ~7–9%
  slower (on a 10-minute file at 20 threads: +0.06 s and +0.16 s).
- WASM and native results are now closer, about 1e-12 relative for pitch
  (was ~1e-9). They are still not bit-identical (spectrogram power ~1e-11).

### Fixed

- Two general-radix bugs in the vendored FFTPACK (from the c2rust
  translation): the forward transform panicked at lengths such as 9, 18 and
  27, and the inverse was wrong for any length with an odd factor. Every
  current caller uses power-of-two lengths, so no output was affected. A new
  test checks every length from 1 to 700 against a direct DFT.

### Documentation

- DIVERGENCES §4: the AC-HNR differences at low `periods_per_window` are
  **not** caused by the FFT, as previously stated. They are unchanged with
  FFTPACK, and their cause is still unknown. (Found and fixed in 0.1.15.)

## [0.1.13] - 2026-10-19

First PyPI release since 0.1.11 (0.1.12 was GitHub-only), so the PyPI wheels
also pick up everything listed under 0.1.12.

### Changed

- `desphere` (NIST SPHERE fallback decoder) upgraded from v0.1.0 to v0.1.1
  (decoder robustness fixes). Ordinary formats are unaffected.

## [0.1.12] - 2026-10-16

Pipe and WASM additions for the R package. **No analysis output changes**
for any existing entry point; the Python API is unchanged (this version is
not published to PyPI).

### Added

- **Pipe `spectrogram` analysis**: Praat's "Sound: To Spectrogram"
  defaults, `window_shape` `"gaussian"`/`"hanning"`, `dtype`
  `"f64le"`/`"f32le"`, optional `start_time`/`end_time` (filter the returned
  frames of the full-sound grid). The result carries `times`, `freqs`, the
  steps actually used, and base64 power (time-major, linear Pa²/Hz). Matches
  parselmouth to ~1e-15 relative with an identical grid.
  `scripts/compare_pipe_spectrogram.py` checks it. The schema is shared with
  `praatfan-open-pipe`; only the shape is shared, not values.
- Pipe response `"warnings"` (omitted when empty).
- In-memory pipe transports: `pipe::handle_request_bytes` and
  `pipe::handle_request_samples`, plus `Sound::from_bytes_channels`. New Cargo
  features: `decode` (decoders without filesystem access) and `pipe-core`
  (the pipe without file I/O, builds for wasm32).
- **`praatfan-gpl-wasm-v8.zip`** release asset: a `--target no-modules`
  bundle exporting `version()`, `pipe_request_bytes`, and
  `pipe_request_samples`, for embedded V8 hosts (R's V8 package,
  mini-racer). Needs V8 ≥ 9.6. Built and checked by `wasm/v8/build.sh`:
  - builder paths stripped;
  - relaxed SIMD rejected;
  - bare-`node:vm` smoke test against the native pipe;
  - praatfan-core-clean's response-shape checker.
- **`SHA256SUMS`** release asset covering every other asset.
- `LICENSE` (GPL-3.0) at the repository root.
- `DIVERGENCES.md` §7: the pipe spectrogram's two interface departures from
  Praat (a too-short sound gives an empty result, `max_frequency <= 0` means
  Nyquist).

### Changed

- `Spectrogram::from_sound` on a sound shorter than the window still reports
  the frequency grid, with zero frames. Previously it reported no bins.
- CI pins `wasm-pack` 0.14.0 `--locked`; 0.15.0 fails to install.

## [0.1.11] - 2026-09-23

Multi-threaded frame analysis.  **No analysis output changes**: every value
is bit-identical to 0.1.10 at any thread count, and serial builds (including
WASM) are bit-identical to 0.1.10's.

### Changed

- **Per-frame work runs in parallel** under the `parallel` feature (on for the
  Python bindings and, now, the `pipe` feature; ignored on `wasm32`):
  pitch AC/CC (and therefore HNR AC/CC), formant frames, formant ceilings
  (multi-ceiling and FormantPath), intensity, spectrogram, and the sinc step
  of resampling (the FFT low-pass stays serial).  Frames are mapped in order
  with unchanged per-frame arithmetic.  Thread count honours
  `RAYON_NUM_THREADS`.  On a 623 s, 16 kHz file with 20 threads: pitch AC
  1.7 → 0.3 s, pitch CC 6.6 → 1.1 s, HNR AC 20 → 2.7 s, formant 7.0 → 2.3 s,
  FormantPath (9 ceilings) 92 → 17 s.
- **Python: every `Sound.to_*` analysis releases the GIL** (previously only
  some did).
- The FFT wrapper reuses rustfft scratch (`process_with_scratch`) instead of
  allocating on every transform.

### Fixed

- **Deadlock in forked children.**  Earlier releases ran pitch/HNR on rayon's
  global pool, which does not survive `fork()`: after one analysis in the
  parent, any analysis in a Python `multiprocessing` fork child (the Linux
  default) hung forever.  The crate now owns a pool tagged with the process
  id and rebuilds it in a forked child.  A caller's own rayon pool is still
  used when the call is made from inside it.

### Added

- `examples/bitdump.rs` (exact-bit dump of every analysis, for serial vs
  parallel comparison), `tests/test_parallel_bit_identity.rs` (pools of
  1/2/3/8 threads), `python/tests/test_fork_safety.py`.

## [0.1.10] - 2026-08-26

Adds the JSON pipe binary; everything else is documentation and a regression
guard.  **No analysis output changes** — every value this release produces is
bit-identical to 0.1.9.

### Added

- **`praatfan-gpl-pipe`** — a JSON stdin/stdout batch-analysis binary, behind a
  new `pipe` cargo feature (optional `serde`/`serde_json` with
  `float_roundtrip`; implies `file-io`, so default, WASM and Python builds are
  unchanged).  One request loads the audio once and runs any number of
  analyses: `pitch_ac`, `pitch_cc`, `formant_burg`, `intensity`,
  `harmonicity_ac`, `harmonicity_cc`, `spectral_moments`, `band_energy`.

  ```bash
  cargo build --release --features pipe --bin praatfan-gpl-pipe
  # or: cargo install --path . --features pipe
  ```

  The wire protocol is **identical** to praatfan-core-clean's
  `praatfan-open-pipe`, so the two binaries are swappable without workflow
  changes.  The values differ — that one is the clean-room engine, this one is
  the Praat-bit-accurate engine.  Three deliberate contract points: an omitted
  `channel` on a multi-channel file is a hard error rather than a mixdown
  (matching the clean pipe's mono enforcement); `pitch_cc` runs
  `PitchMethod::FccAccurate`, this crate's only CC method; absent
  formants/moments serialize as JSON `null`, never bare `NaN`.  Unknown
  analysis types and typo'd parameter keys are hard errors.

  Release CI gains a 6-platform matrix job attaching
  `praatfan-gpl-pipe-<os>-<arch>` binaries to GitHub releases.

- `DIVERGENCES.md` — a standing record of every place where this crate is
  knowingly *not* bit-accurate with Praat, and of the places where the sibling
  clean-room package (`praatfan` / `praatfan_rust`, MIT, praatfan-core-clean)
  has deliberately chosen different behaviour that this crate does **not**
  adopt.  Written after reviewing praatfan-core-clean 0.1.10, whose release
  changes the AC-harmonicity boundary representation.

  Nothing in this repo changed.  The six entries, each verified against Praat
  6.1.38 source and parselmouth output rather than asserted:

  1. **HNR at `r → 1`.**  Praat reports `+150.0` dB for `r > 1 - 1e-15`; we do
     the same; praatfan 0.1.10 now reports `NaN`.  Not adopted — `NaN` turns
     every downstream `numpy` reduction over a contour into `NaN` for callers
     who were getting a finite number from Praat.
  2. **HNR at `r → 0`.**  Praat reports `-150.0` dB for `r <= 1e-15`; we do the
     same; praatfan 0.1.10 folds this into its `-200.0` unvoiced marker.  Not
     adopted, same reason.

     Both markers were measured to be unreachable on speech: 0 frames at or
     above 150 dB on `one_two_three_four_five.wav` at
     `periods_per_window` 1.0, 3.0 and 4.5.
  3. **The clamp.**  praatfan 0.1.10's headline fix removes
     `r.clamp(1e-10, 1 - 1e-10)`.  Not applicable — we never had it, as pinned
     by `tests/test_harmonicity_saturation.rs` in `8bd4bfb`.
  4. **AC `periods_per_window < 3.0`.**  praatfan 0.1.10 raises a
     `FutureWarning` and intends an error.  Not adopted: our lag search is
     bounded by Praat's own `brent_ixmax`, so low `ppw` is a noisier estimate
     here rather than the ill-conditioned regime that motivated the warning
     there.  Measured against parselmouth on the standard fixture (voiced
     frames, AC): max abs diff **0.014 dB / Pearson 1.000000** at ppw 4.5
     (Praat's default), **5.11 dB / 0.996556** at 3.0 (Praat's minimum),
     **11.05 dB / 0.988150** at 1.0 (which Praat's command layer refuses).
     Use 4.5.
  5. **Interpolating across marker frames** — the one entry that is a genuine
     pre-existing parity gap *here*, not just a difference to note.  Praat's
     `Harmonicity: Get value at time...` is a plain `Vector_getValueAtX`, so it
     blends the `-200` sentinel into neighbouring readings: across the
     boundary at t = 0.391 s (12.361 dB) → t = 0.401 s (-200 dB), parselmouth
     returns -35.6 / -106.4 / -170.9 dB at the quarter points.  We treat the
     sentinel as undefined and hold the defined neighbour (12.361 dB at all
     three).  praatfan 0.1.10 excludes markers too but returns the *nearest*
     frame, a third answer again.  We keep ours, but callers needing
     byte-parity with Praat at arbitrary times should read `values()` and
     interpolate themselves; frame-level access already matches Praat exactly.
  6. **HNR bandwidth on 48 kHz input.**  praatfan-core-clean's synthetic
     ground-truth work indicates Praat's HNR is effectively band-limited and
     under-responds to aperiodic energy near Nyquist.  We match Praat, so we
     inherit that.  Resample to 16–24 kHz when HNR is the measurement of
     interest on wideband recordings.

- `tests/test_harmonicity_saturation.rs` — a guard against the AC-harmonicity
  saturation bug that was found in the sibling clean-room package
  (`praatfan` / `praatfan_rust`, praatfan-core-clean).  There, the correlation
  was clamped to `[1e-10, 1 - 1e-10]` before `10*log10(r/(1-r))`, so every
  correlation at or above `1 - 1e-10` returned exactly 99.99999964022885 dB —
  62% of voiced frames on Buckeye conversational speech at
  `periods_per_window = 1.0`.

  **`praatfan_gpl` was not affected**, and no behaviour changed in this repo.
  It already does what Praat does at both places that matter: the pitch frame
  routine reflects an over-1 correlation around 1 (`r -> 1/r`, Praat's "high
  values due to short windows are to be reflected around 1"), and it bounds the
  correlation-maximum search by `brent_ixmax = interpolation_depth *
  nsamp_window` so the search never reaches the lags where the window
  autocorrelation has decayed to nothing.  `Harmonicity::strength_to_hnr`
  already reported Praat's own boundary markers (-200 dB unvoiced, -150 dB at
  `r <= 1e-15`, +150 dB at `r > 1 - 1e-15`) rather than a clamp.

  The new test pins that property — noise must not read as harmonic, a pure
  tone must read high but finite and unclamped, and a mixed signal's high
  values must not cluster on a single number — so a future change to the pitch
  strength path cannot reintroduce the clamp behaviour here.

### Changed

- Release assets for the pipe binary follow the shared cross-package naming
  convention `praatfan-gpl-pipe-<os>-<arch>[.exe]`, using Rust target
  spellings (`x86_64` / `aarch64`, not `x64` / `arm64`).  The v0.1.9 assets
  were re-uploaded under the new names.
- `Harmonicity::from_sound_ac`'s documentation no longer says
  `periods_per_window` is "typically 1.0".  That is parselmouth's default, not
  Praat's — see the note at the end of this entry.  1.0 remains correct for
  `from_sound_cc`.

### Verified

Measured against parselmouth / Praat 6.1.38 on a 10 s Buckeye excerpt
(`s0101a.wav`, `time_step=0.01`, `pitch_floor=75`, `silence_threshold=0.1`,
`periods_per_window=4.5` — Praat's own default, and its enforced minimum for
"To Harmonicity (ac)..." is 3.0):

- 399 of 989 frames bit-exact with Praat;
- Pearson r = 0.9935 over the remaining frames;
- no repeated saturation constant at any `periods_per_window` tested
  (1.0 and 4.5).

The residual disagreement is concentrated on frames that legitimately approach
`r = 1` (the calibration tone at the head of the Buckeye file): Praat reports
126.70 dB there and this crate 52.85 dB.  Both mean "perfectly periodic"; the
gap is the precision of the sinc interpolation of a degenerate correlation, not
a clamp.

### Note on `periods_per_window` for the AC method

Measured against parselmouth / Praat 6.1.38, because a claim that "Praat's
default for To Harmonicity (ac) is 1.0" is in circulation and is wrong:

- Praat's `Sound: To Harmonicity (ac)...` form defaults `periods per window`
  to **4.5** and *refuses* anything below **3.0** ("Number of periods per
  window must be at least 3.0") at every duration.
- parselmouth's Python method `Sound.to_harmonicity_ac(...)` defaults it to
  **1.0** and calls Praat's C function directly, bypassing that check.  Any
  measurement showing "Praat accepting 1.0" is measuring parselmouth's binding,
  not Praat.
- 1.0 *is* the correct Praat default for the **cc** method.

This bears on the "praatfan_gpl returns zero frames on files under ~120 ms"
report.  That threshold is Praat's own: the AC method doubles the window
internally (`dt_window = 2 * periods_per_window / pitch_floor` = 0.12 s at 4.5
periods and a 75 Hz floor), and real Praat *raises* on shorter input ("To
analyse this Sound, 'minimum pitch' must not be less than ...") rather than
analysing it.  `praatfan_gpl`'s deviation is only how it signals that refusal —
an empty result instead of an exception.  At durations Praat accepts, frame
counts match Praat exactly (150 Hz tone, 16 kHz, `time_step = 0.005`: 1 / 7 /
17 / 37 frames at 120 / 150 / 200 / 300 ms).
