# praatfan-core-rs

A Rust reimplementation of Praat's core acoustic analysis algorithms, designed to produce bit-accurate output matching 
Praat/parselmouth. One advantage of using Rust is that code can be webassembled and then used in a browser. 

## Features

- **Exact output parity** with Praat (within floating-point tolerance)
- **Cross-platform**: Native Rust, Python bindings (PyO3), and WASM
- **No GUI dependencies** - pure computational library
- **Multi-threaded, bit-identical**: per-frame work (pitch, HNR, formants, FormantPath, intensity, spectrogram, resampling) is spread across CPU cores in the Python package and pipe CLI, with output bit-for-bit identical to a single-threaded run. WASM runs single-threaded.
- **Host-independent results**: all transcendental maths (exp, log, pow, sin, cos, …) goes through the pure-Rust [`libm`](https://crates.io/crates/libm) crate instead of the platform C library, so a given build gives byte-identical output whatever CPU features glibc detects (FMA/AVX2) and on any glibc version. The opt-in `system-libm` feature uses the platform C library instead, which reproduces Praat's last bits on the same host (see [DIVERGENCES.md](DIVERGENCES.md) §8).
- **Broad audio format support**: WAV, FLAC, MP3, OGG, and NIST SPHERE (including shorten-compressed PCM/µ-law, which Praat itself cannot read)

### Supported Analysis Types

| Type | Description |
|------|-------------|
| `Sound` | Audio samples with sample rate |
| `Pitch` | F0 contour from autocorrelation analysis |
| `Intensity` | RMS energy contour in dB |
| `Formant` | LPC-based formant tracks (F1-F5 by default, + bandwidths) |
| `FormantPath` | Multi-ceiling Burg formant analysis with Viterbi-optimal ceiling selection (not natively exposed by parselmouth) |
| `Harmonicity` | HNR (harmonics-to-noise ratio) contour |
| `Spectrum` | Single-frame FFT magnitude spectrum |
| `Spectrogram` | Time-frequency representation |
| `PointProcess` | Glottal pulses; jitter, shimmer and Praat's Voice report |

Every analysis object also has Praat's summary queries (Get mean, standard
deviation, quantile, minimum/maximum and their times, ...).

**Cargo features:** `file-io` (default: read audio files), `decode` (decode
in-memory audio, no filesystem; builds for wasm32), `parallel` (multi-threaded
frames), `pipe-core` / `pipe` (JSON pipe), `system-libm` (platform C library
for transcendentals; ignored on wasm32).

## Quick Start

```bash
pip install praatfan-gpl
```

```python
from praatfan_gpl import Sound

# Load audio and analyze
sound = Sound.from_file("speech.wav")
pitch = sound.to_pitch(0.01, 75.0, 600.0)
formant = sound.to_formant_burg(0.01, 5, 5500.0, 0.025, 50.0)

# Get F0 at time t=0.5s
f0 = pitch.get_value_at_time(0.5, "Hertz", "Linear")
print(f"F0 at 0.5s: {f0:.1f} Hz")

# Get F1, F2 at time t=0.5s
f1 = formant.get_value_at_time(1, 0.5, "Hertz", "Linear")
f2 = formant.get_value_at_time(2, 0.5, "Hertz", "Linear")
print(f"F1={f1:.0f} Hz, F2={f2:.0f} Hz")
```

See [python/README.md](python/README.md) for full API documentation.

## Installation

### Python (from PyPI)

```bash
pip install praatfan-gpl
```

[![PyPI](https://img.shields.io/pypi/v/praatfan-gpl.svg)](https://pypi.org/project/praatfan-gpl/)

**Platform support**: Linux (x86_64, ARM64), macOS (Intel, Apple Silicon), Windows (x86_64, ARM64). Python 3.9+ (`abi3` wheels).

### Python (from GitHub Release)

Alternatively, install directly from the [releases page](https://github.com/ucpresearch/praatfan-core-rs/releases).
The wheels are `abi3` (built against the stable ABI), so one wheel per platform
covers **Python 3.9 and newer** — pick by platform, not by interpreter version:

```bash
V=0.1.18
BASE=https://github.com/ucpresearch/praatfan-core-rs/releases/download/v$V

# Linux x86_64
pip install $BASE/praatfan_gpl-$V-cp39-abi3-manylinux2014_x86_64.manylinux_2_17_x86_64.whl

# Linux ARM64 (e.g. Raspberry Pi 5)
pip install $BASE/praatfan_gpl-$V-cp39-abi3-manylinux2014_aarch64.manylinux_2_17_aarch64.whl

# macOS Apple Silicon (M1/M2/M3)
pip install $BASE/praatfan_gpl-$V-cp39-abi3-macosx_11_0_arm64.whl

# macOS Intel
pip install $BASE/praatfan_gpl-$V-cp39-abi3-macosx_10_12_x86_64.whl

# Windows x86_64
pip install $BASE/praatfan_gpl-$V-cp39-abi3-win_amd64.whl

# Windows ARM64
pip install $BASE/praatfan_gpl-$V-cp39-abi3-win_arm64.whl
```

### `praatfan-gpl-pipe` (from GitHub Release)

Prebuilt JSON pipe binaries are attached to every release under names that do
not carry the version, so `latest` always resolves:

```bash
BASE=https://github.com/ucpresearch/praatfan-core-rs/releases/latest/download

curl -L -o praatfan-gpl-pipe $BASE/praatfan-gpl-pipe-linux-x86_64   # or
                                                                     # -linux-aarch64
                                                                     # -macos-x86_64
                                                                     # -macos-aarch64
                                                                     # -windows-x86_64.exe
                                                                     # -windows-aarch64.exe
chmod +x praatfan-gpl-pipe
```

### WASM (from GitHub Release)

```bash
curl -L -O https://github.com/ucpresearch/praatfan-core-rs/releases/latest/download/praatfan-gpl.zip
```

Extract, and copy the `pkg/` directory to your web project.

### WASM for embedded V8 (R, mini-racer)

`praatfan-gpl-wasm-v8.zip` is a `--target no-modules` build of the JSON pipe
(`version()`, `pipe_request_bytes(bytes, json)`, `pipe_request_samples(samples,
sample_rate, json)`, each returning the same JSON as `praatfan-gpl-pipe`) for
hosts with a bare V8 and no ES modules. The host evaluates a shim supplying
`TextEncoder`/`TextDecoder` (praatfan-core-clean's `rust/wasm-v8/shim.js`),
then `praatfan_gpl.js`, then `wasm_bindgen.initSync({module: wasmBytes})`.
Requires V8 9.6 or newer (Node 17+); on older hosts use the native
`praatfan-gpl-pipe` binary. Every release also carries a `SHA256SUMS` file
covering all assets. Build
locally with `wasm/v8/build.sh`.

### WASM (from CDN)

The WASM module is also available via GitHub Pages:

```javascript
import init, { Sound } from 'https://ucpresearch.github.io/praatfan-core-rs/pkg/praatfan_gpl.js';
```

**Live Demo:** https://ucpresearch.github.io/praatfan-core-rs/

### Pipe CLI (from GitHub Release)

`praatfan-gpl-pipe` is a standalone binary exposing the analyses over a
JSON stdin → JSON stdout interface — usable from R, shell, or any language
that can spawn a process. Download the binary for your platform from the
[releases page](https://github.com/ucpresearch/praatfan-core-rs/releases)
(`praatfan-gpl-pipe-linux-x86_64`, `-linux-aarch64`, `-macos-x86_64`,
`-macos-aarch64`, `-windows-x86_64.exe`, `-windows-aarch64.exe`), then:

```bash
chmod +x praatfan-gpl-pipe-linux-x86_64   # Linux/macOS only
./praatfan-gpl-pipe-linux-x86_64 --help
```

The wire protocol is identical to `praatfan-open-pipe` from the MIT-licensed
[praatfan-core-clean](https://github.com/ucpresearch/praatfan-core-clean), so
callers can swap the two binaries without changing their workflow. Output
values differ slightly, because this crate is the Praat-bit-accurate engine.
For `spectrogram`, only the response shape is shared. The clean engine is a
plain STFT, so its grid and values differ by design. For `sound`, both
engines return the same samples, except for MP3 by default: the clean engine
trims the encoder delay, and this one follows Praat's own start and length
(0.1.19; it kept the delay before). Set the top-level `"gapless"` to `true`
(trim), `false` (keep) or `"praat"` to get the same MP3 timing from both.

### Build from Source

#### Native Rust Library

```bash
cargo build --release                      # single-threaded
cargo build --release --features parallel  # multi-threaded frames (rayon)
```

The `parallel` feature changes speed only, never results: frames are mapped in
order with unchanged per-frame arithmetic, so output is bit-identical at any
thread count. It is enabled for the Python bindings and the pipe CLI, ignored
on `wasm32`, and the thread count honours `RAYON_NUM_THREADS`. It is fork-safe
(the crate owns its thread pool and rebuilds it in a forked child).

#### Pipe CLI

```bash
cargo build --release --features pipe --bin praatfan-gpl-pipe
# binary at target/release/praatfan-gpl-pipe

# or install to ~/.cargo/bin:
cargo install --path . --features pipe
```

#### Python Bindings

```bash
# Activate your target venv
source /path/to/your/venv/bin/activate

# Install maturin if not already installed
pip install maturin

# Install in development mode (editable)
cd python
maturin develop --release
```

Or build and install a wheel:

```bash
cd python
maturin build --release
pip install target/wheels/praatfan_gpl-*.whl
```

#### WASM

```bash
# Build WASM package
cd wasm && wasm-pack build --target web

# The built package is in wasm/pkg/ containing:
#   praatfan_gpl.js      - JavaScript bindings
#   praatfan_gpl_bg.wasm - WebAssembly binary
#   praatfan_gpl.d.ts    - TypeScript definitions
#   package.json         - npm package metadata
```

To create a release zip:

```bash
cd wasm && zip -r ../praatfan-gpl.zip pkg/   # same layout as the CI release zip
```

To update the GitHub Pages demo (docs/):

```bash
rm -rf docs/pkg && cp -r wasm/pkg docs/
```

### Package Names

| Build Target | Package Name | Import As |
|--------------|--------------|-----------|
| Python (PyO3) | `praatfan-gpl` | `import praatfan_gpl` |
| WASM | `praatfan-gpl` | `import ... from 'praatfan_gpl.js'` |
| Rust crate | `praatfan-core-rs` | `use praatfan_core::*` |

**Note:** There is also a separate pure-Python clean-room implementation called `praatfan` (without `-core`) in the [praatfan-core-clean](https://github.com/ucpresearch/praatfan-core-clean) repository.

## Usage

### Python

```python
from praatfan_gpl import Sound

# Load audio file
sound = Sound.from_file("audio.wav")

# Pitch analysis
pitch = sound.to_pitch(time_step=0.01, pitch_floor=75.0, pitch_ceiling=600.0)
f0_values = pitch.values()
times = pitch.times()

# Formant analysis
formant = sound.to_formant_burg(
    time_step=0.01,
    max_num_formants=5,
    max_formant_hz=5500.0,
    window_length=0.025,
    pre_emphasis_from=50.0
)
f1_values = formant.formant_values(1)
f2_values = formant.formant_values(2)

# FormantPath — multi-ceiling analysis with Viterbi-optimal ceiling selection.
# Parselmouth does not expose FormantPath natively; this is a first-class
# replacement for `parselmouth.praat.call(snd, "To FormantPath (burg)", ...)`.
fp = sound.to_formant_path_burg(
    time_step=0.005,
    max_num_formants=5,
    middle_formant_ceiling=5500.0,
    window_length=0.025,
    pre_emphasis_from=50.0,
    ceiling_step_size=0.05,
    number_of_steps_up_down=4,
)
fp.path_finder(0.5, 0.5, 0.5, 0.5, 5.0, 0.035, [3, 3, 3, 3], 1.25)
best_formant = fp.extract_formant()
f1_best = best_formant.formant_values(1)

# Intensity analysis
intensity = sound.to_intensity(min_pitch=100.0, time_step=0.01)
intensity_values = intensity.values()

# Harmonicity (HNR)
hnr = sound.to_harmonicity_ac(
    time_step=0.01,
    min_pitch=75.0,
    silence_threshold=0.1,
    periods_per_window=1.0
)
hnr_values = hnr.values()

# Spectrum
spectrum = sound.to_spectrum(fast=True)
cog = spectrum.get_center_of_gravity(power=2.0)
```

### Command-Line Script

A ready-to-use script is included at `python/examples/analyze.py`:

```bash
# Extract all features to TSV (tab-separated)
python python/examples/analyze.py audio.wav

# Save to file
python python/examples/analyze.py audio.wav -o features.tsv

# Output as JSON
python python/examples/analyze.py audio.wav --json -o features.json

# Custom parameters
python python/examples/analyze.py audio.wav --pitch-floor 100 --max-formant 5000
```

**Output columns:** time, f0, intensity, hnr, F1, F2, F3, B1, B2, B3, CoG

### JavaScript (WASM)

```javascript
import init, { Sound } from './pkg/praatfan_gpl.js';

await init();

// Create Sound from samples
const sound = new Sound(new Float64Array(samples), sampleRate);

// Analysis
const pitch = sound.to_pitch(0.01, 75.0, 600.0);
const formant = sound.to_formant_burg(0.01, 5, 5500.0, 0.025, 50.0);
const intensity = sound.to_intensity(100.0, 0.01);

// Get values
const f0Values = pitch.values();
const f1Values = formant.formant_values(1);

// Free memory when done
pitch.free();
formant.free();
intensity.free();
sound.free();
```

### Pipe CLI (any language)

One JSON request on stdin runs any number of analyses against a single audio
file; one JSON response comes back on stdout with parallel arrays per analysis
(in request order). Non-finite values serialize as `null`.

```bash
echo '{"wav_path":"audio.wav","analyses":[
  {"type":"pitch_ac"},
  {"type":"formant_burg","max_formant_hz":5000.0},
  {"type":"spectral_moments","times":[0.10,0.15,0.20]}]}' | praatfan-gpl-pipe
```

Analysis types: `pitch_ac`, `pitch_cc`, `formant_burg`, `intensity`,
`harmonicity_ac`, `harmonicity_cc`, `spectral_moments`, `band_energy`,
`spectrogram`, `sound`. A `sound` result returns the decoded samples the
other analyses see (`samples_b64`, mono, `f64le` or `f32le`), optionally
limited to `start_time`/`end_time`, with `first_sample` and `x1` locating
them. A `spectrogram` result returns its power matrix as base64
(`power_b64`; `n_times × n_freqs` little-endian `f64le` or `f32le` values,
time-major, linear Pa²/Hz) along with the `times` and `freqs` arrays. Use
`f32le` and/or `start_time`/`end_time` for long files: the default settings
produce about 1 MB/s of `f64` data. Responses may carry a `"warnings"`
array, which is omitted when empty.
Omitted parameters take Praat's command defaults; unknown types or parameter
keys are hard errors. Besides the usual settings, the pipe accepts Praat's
fractional `max_num_formants` (any multiple of 0.5), `subtract_mean` for
`intensity`, and `max_candidates` / `very_accurate` for `pitch_ac` /
`pitch_cc` (0.1.19; shared with praatfan-core-clean). Multi-channel files require an explicit 0-based
`"channel"` field. See `praatfan-gpl-pipe --help` for all parameters and
defaults.

## Verification

### Rust vs Praat (parselmouth)

Compare native Rust output against parselmouth ground truth:

```bash
# Requires parselmouth: pip install praat-parselmouth
cargo build --release --examples

# Compare individual analysis types
python scripts/compare_formants.py tests/fixtures/one_two_three_four_five.wav
python scripts/compare_pitch.py tests/fixtures/one_two_three_four_five.wav
python scripts/compare_intensity.py tests/fixtures/one_two_three_four_five.wav
python scripts/compare_harmonicity.py tests/fixtures/one_two_three_four_five.wav --method ac
python scripts/compare_spectrum.py tests/fixtures/one_two_three_four_five.wav
python scripts/compare_spectrogram.py tests/fixtures/one_two_three_four_five.wav
```

### WASM vs Native Rust

Verify WASM output matches native Rust binaries:

```bash
# Build WASM package for Node.js
cd wasm && wasm-pack build --target nodejs && cd ..

# Build Rust examples
cargo build --release --examples

# Run verification
node scripts/verify_wasm.mjs [audio_file]
```

This compares Pitch, Formant, Intensity, Spectrum, and Harmonicity outputs between WASM and native Rust, expecting 100% match.

### Parallel vs serial

Multi-threaded output must be bit-identical to single-threaded output.
`examples/bitdump.rs` dumps the exact f64 bits of every analysis:

```bash
cargo build --release --example bitdump && cp target/release/examples/bitdump /tmp/bitdump-serial
cargo build --release --example bitdump --features parallel
/tmp/bitdump-serial audio.wav serial.txt
for t in 1 2 8; do RAYON_NUM_THREADS=$t target/release/examples/bitdump audio.wav par$t.txt; cmp serial.txt par$t.txt; done
cargo test --features parallel --test test_parallel_bit_identity
python python/tests/test_fork_safety.py   # forked children must not deadlock
```

## Accuracy

Accuracy comparison against Praat/parselmouth using `tests/fixtures/one_two_three_four_five.wav`:

| Metric | Accuracy | Points | Mean Error | Max Error |
|--------|----------|--------|------------|-----------|
| F1 | 100.0% | 159 | 3.9e-11 Hz | 3.0e-09 Hz |
| F2 | 100.0% | 159 | 2.1e-11 Hz | 9.1e-10 Hz |
| F3 | 100.0% | 159 | 3.6e-11 Hz | 3.3e-09 Hz |
| Intensity | 100.0% | 196 | 2.8e-15 dB | 1.1e-13 dB |
| Pitch (F0) | 100.0% | 104 | 9.3e-10 Hz | 2.9e-08 Hz |
| Voicing | 100.0% | 160 | 0 | 0 |
| Spectrum CoG | 100.0% | 1 | 0% | 0% |
| Spectrum StdDev | 100.0% | 1 | 0% | 0% |
| Spectrum Skew | 100.0% | 1 | 0% | 0% |
| Spectrum Kurt | 100.0% | 1 | 2.0e-14% | 2.0e-14% |
| Total Energy | 100.0% | 1 | 2.6e-12% | 2.6e-12% |
| HNR (AC) | 100.0% | 102 | 1.2e-12 dB | 7.2e-11 dB |
| HNR (CC) | 100.0% | 106 | 3.1e-14 dB | 1.4e-12 dB |
| **OVERALL** | **100.0%** | **1150** | | |

(Default build, 2026-11-02.)

Accuracy is measured as percentage of points within tolerance (1 Hz for frequency metrics, 0.1 dB for intensity, 1 dB for HNR, 1% relative error for spectrum moments).

To regenerate this table:
```bash
# Activate a venv with parselmouth installed (pip install praat-parselmouth matplotlib)
cargo build --release --examples
python scripts/accuracy_histogram.py
```

### Known divergences

A small number of behaviours knowingly differ from Praat: notably, AC
harmonicity accepts `periods_per_window < 3` (Praat's command layer refuses
it; its C function and parselmouth do not), sounds too short for an analysis
return an empty object instead of an error, and last-bit differences remain
on frames that contain only numerical noise. **[DIVERGENCES.md](DIVERGENCES.md)**
records each one, what Praat does, what this crate does, and what it costs in
measured dB. It also records where the sibling clean-room package
(`praatfan`, MIT) has deliberately chosen different behaviour from Praat that
this crate does not adopt.

## License

GPL-3.0 - This project reimplements algorithms from [Praat](https://github.com/praat/praat), which is GPL-licensed.

## References

Background for the algorithms. For what to cite in published work, see
[Citing](#citing) below.

**Praat** (the algorithms this library reimplements; GPL-3):

> Boersma, P. & Weenink, D. *Praat: doing phonetics by computer*
> \[Computer program\]. <https://www.praat.org>

**Parselmouth** (the Python interface to Praat we validate against):

> Jadoul, Y., Thompson, B., & de Boer, B. (2018). "Introducing Parselmouth:
> A Python interface to Praat." *Journal of Phonetics, 71*, 1–15.
> <https://doi.org/10.1016/j.wocn.2018.07.001>

**FormantPath** (multi-ceiling formant analysis; relevant if you use the
`FormantPath` type / `to_formant_path_burg`):

> Weenink, D. (2015). "Improved formant frequency measurements of short
> segments." In *Proceedings of the 18th International Congress of Phonetic
> Sciences* (ICPhS 2015). Glasgow, UK.

> Escudero, P., Boersma, P., Rauber, A. S., & Bion, R. A. H. (2009).
> "A cross-dialect acoustic description of vowels: Brazilian and European
> Portuguese." *Journal of the Acoustical Society of America, 126*(3),
> 1379–1393. (Background for optimal-ceiling selection.)

**Core algorithms:**

- Pitch (AC/CC) — Boersma, P. (1993). "Accurate short-term analysis of the
  fundamental frequency and the harmonics-to-noise ratio of a sampled sound."
  *IFA Proceedings, 17*, 97–110.
- Formant (Burg LPC) — Childers, D. G. (ed.) (1978). *Modern Spectrum
  Analysis.* IEEE Press, pp. 252–255.

**Resources:**

- [Praat source code](https://github.com/praat/praat) (GPL-3)
- [Praat manual](https://www.fon.hum.uva.nl/praat/manual/)
- [Parselmouth docs](https://parselmouth.readthedocs.io/)


## Citing

If you use praatfan-gpl in published work, please cite **both praatfan-gpl
and Praat**. praatfan-gpl reimplements Praat's analyses from Praat's source
code, and was made to match Praat as exposed by parselmouth 0.4.7, which
bundles Praat 6.1.38. Its results are verified against that version.

- Boersma, P. & Weenink, D. *Praat: doing phonetics by computer*
  [Computer program]. <https://www.praat.org>
- Cohen Priva, Uriel (2026). *Praatfan-gpl: a reimplementation in Rust of a
  number of Praat functions.* <https://github.com/ucpresearch/praatfan-core-rs>

```bibtex
@misc{praatfan-gpl,
  author       = {Cohen Priva, Uriel},
  title        = {Praatfan-gpl: a reimplementation in {Rust} of a number of {Praat} functions},
  year         = {2026},
  howpublished = {\url{https://github.com/ucpresearch/praatfan-core-rs}},
  note         = {Version 0.1.18}
}
```

Please also cite Parselmouth and, if you use `FormantPath`, Weenink (2015):

- Jadoul, Y., Thompson, B., & de Boer, B. (2018). Introducing Parselmouth:
  A Python interface to Praat. *Journal of Phonetics, 71*, 1–15.
  <https://doi.org/10.1016/j.wocn.2018.07.001>
- Weenink, D. (2015). "Improved formant frequency measurements of short
  segments." *Proceedings of ICPhS 2015*, Glasgow.

## Authors

- Uriel Cohen Priva designed, tested, and vibe-coded
- Claude (Opus 4.5) by Anthropic implemented
