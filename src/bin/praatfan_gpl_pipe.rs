//! praatfan-gpl-pipe: reads one JSON request from stdin, writes one JSON response to stdout.

use std::io::{Read, Write};

const HELP: &str = r#"praatfan-gpl-pipe — JSON stdin → JSON stdout acoustic analysis

USAGE:
    praatfan-gpl-pipe             read one JSON request from stdin, write one JSON response to stdout
    praatfan-gpl-pipe --help      show this message
    praatfan-gpl-pipe --version   print version and exit

REQUEST:
    { "wav_path": "audio.wav",          // any format the library reads (WAV/FLAC/MP3/OGG/SPHERE...)
      "channel": 0,                     // optional, 0-based; required for multi-channel files
      "gapless": "praat",               // optional, MP3 only: "praat"/absent gives Praat's own
                                        //   start and length; true trims the recorded delay and
                                        //   padding (LAME/Xing tag); false keeps them (pre-0.2.0)
      "analyses": [ { "type": "...", ...params }, ... ] }

    All analyses run against the one file; results come back in request order.
    Omitted parameters take Praat's command defaults. Unknown types or
    parameter keys are errors.

ANALYSES (defaults shown):
    pitch_ac / pitch_cc
        time_step 0 (auto), pitch_floor 75, pitch_ceiling 600,
        voicing_threshold 0.45, silence_threshold 0.03, octave_cost 0.01,
        octave_jump_cost 0.35, voiced_unvoiced_cost 0.14,
        max_candidates 15 (counts the unvoiced candidate; >= 2; Praat raises it
        to floor(ceiling/floor) when lower), very_accurate false (true: Praat's
        "Very accurate", Gaussian window twice as long for ac)
        → times[], frequencies[] (0 = unvoiced), strengths[]

    formant_burg
        time_step 0 (auto), max_num_formants 5 (any positive multiple of 0.5;
        5.5 = 11 LPC poles), max_formant_hz 5500, window_length 0.025,
        pre_emphasis_from 50
        → times[], n_formants[], F1..Fk[], B1..Bk[] with k = floor(max_num_formants)
          (null = not found)

    intensity
        min_pitch 100, time_step 0 (auto), subtract_mean true
        → times[], values[] (dB)

    harmonicity_ac / harmonicity_cc
        time_step 0.01, min_pitch 75, silence_threshold 0.1,
        periods_per_window 4.5 (ac) / 1.0 (cc)
        → times[], values[] (dB)

    spectral_moments
        times[] (required), window_length 0.025, power 2
        → times[], center_of_gravity[], standard_deviation[], skewness[], kurtosis[]
          (null where the window lies outside the sound or holds no sample)

    band_energy
        times[] (required), window_length 0.025, f_min 0, f_max 0 (f_max <= f_min: whole spectrum, as Praat)
        → times[], values[] (Pa²·s, as Praat's "Get band energy"; null as above)

    spectrogram
        window_length 0.005, max_frequency 5000 (<= 0 or > Nyquist = Nyquist),
        time_step 0.002, frequency_step 20, window_shape "gaussian" | "hanning",
        dtype "f64le" | "f32le", start_time / end_time (optional; filter the
        returned frames of the full-sound grid)
        → n_times, n_freqs, time_step, frequency_step (as used), times[], freqs[],
          layout "time-major", dtype, power_b64 (base64 of n_times*n_freqs
          little-endian values, element t*n_freqs+f; linear Pa²/Hz)

    sound
        dtype "f64le" | "f32le", start_time / end_time (optional; keep the
        samples whose centre time (i + 0.5)/sample_rate is in range, inclusive)
        → sample_rate, n_samples, first_sample (0-based), x1 (centre time of
          that sample), dtype, samples_b64 (base64 of the decoded mono
          samples, little-endian, not rescaled; empty when nothing is selected)

RESPONSE:
    { "ok": true, "version": "...", "duration": ..., "sample_rate": ..., "results": [...],
      "warnings": [...] }               // warnings omitted when empty
    { "ok": false, "version": "...", "error": "..." } on any failure.
    Non-finite values (absent formants, undefined moments) are JSON null.
    A sound shorter than an analysis window gives empty arrays (Praat errors).
    Any positive pitch floor / min_pitch is accepted, as in Praat; very low
    values make the cc methods very slow (window and lag range both grow).

EXAMPLES:
    echo '{"wav_path":"audio.wav","analyses":[{"type":"pitch_ac"}]}' | praatfan-gpl-pipe

    echo '{"wav_path":"audio.wav","analyses":[
      {"type":"formant_burg","max_formant_hz":5000.0},
      {"type":"spectral_moments","times":[0.10,0.15,0.20]}]}' | praatfan-gpl-pipe
"#;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    for arg in &args {
        match arg.as_str() {
            "--help" | "-h" | "help" => {
                print!("{}", HELP);
                return;
            }
            "--version" | "-V" => {
                println!("praatfan-gpl-pipe {}", env!("CARGO_PKG_VERSION"));
                return;
            }
            other => {
                eprintln!("praatfan-gpl-pipe: unknown argument: {}", other);
                eprintln!("Try 'praatfan-gpl-pipe --help'.");
                std::process::exit(2);
            }
        }
    }

    let mut input = String::new();
    std::io::stdin().read_to_string(&mut input).unwrap_or_else(|e| {
        eprintln!("failed to read stdin: {}", e);
        std::process::exit(1);
    });

    // Stream the response: a large `sound`/`spectrogram` payload is not
    // copied into one more string first.
    let stdout = std::io::stdout();
    let mut out = std::io::BufWriter::new(stdout.lock());
    let written = praatfan_core::pipe::write_response_for_file(&input, &mut out)
        .and_then(|()| out.write_all(b"\n"))
        .and_then(|()| out.flush());
    if let Err(e) = written {
        eprintln!("failed to write the response: {}", e);
        std::process::exit(1);
    }
}
