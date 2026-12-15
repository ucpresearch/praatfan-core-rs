//! Gapless decoding: Ogg Vorbis always lines up with the source WAV; MP3 does
//! with `DecodeOptions::exact_mp3_timing`, follows Praat's own timing by
//! default (0.1.19), and keeps the untrimmed timing with `Mp3Timing::Legacy`.
//!
//! `one_two_three_four_five_lame.mp3` is an ffmpeg/LAME encode (128 kb/s) of
//! `one_two_three_four_five.wav`. Without gapless decoding the MP3 comes out
//! 1105 samples late with 1152 extra samples, and the Ogg Vorbis fixture
//! 128 samples too long.
#![cfg(feature = "file-io")]

use praatfan_core::{DecodeOptions, Mp3Timing, Sound};

const FIX: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/");

fn corr_at(a: &[f64], b: &[f64], lag: isize) -> f64 {
    // normalized correlation of a[i] with b[i + lag]
    let (mut ab, mut aa, mut bb) = (0.0, 0.0, 0.0);
    for (i, &x) in a.iter().enumerate() {
        let j = i as isize + lag;
        if j < 0 || j as usize >= b.len() {
            continue;
        }
        let y = b[j as usize];
        ab += x * y;
        aa += x * x;
        bb += y * y;
    }
    ab / (aa * bb).sqrt()
}

fn check_aligned(name: &str, opts: &DecodeOptions) {
    let wav = Sound::from_file(format!("{FIX}one_two_three_four_five.wav")).unwrap();
    let enc = Sound::from_file_with(format!("{FIX}{name}"), opts).unwrap();
    assert_eq!(enc.sample_rate(), wav.sample_rate(), "{name}");
    assert_eq!(enc.samples().len(), wav.samples().len(), "{name}: length");
    let c0 = corr_at(wav.samples(), enc.samples(), 0);
    assert!(c0 > 0.99, "{name}: correlation at lag 0 = {c0}");
    for lag in [-2isize, -1, 1, 2] {
        let c = corr_at(wav.samples(), enc.samples(), lag);
        assert!(c < c0, "{name}: lag {lag} correlates better ({c} >= {c0})");
    }
    let chans = Sound::from_file_channels_with(format!("{FIX}{name}"), opts).unwrap();
    assert_eq!(chans[0].samples(), enc.samples(), "{name}: channel loader");
    let bytes = std::fs::read(format!("{FIX}{name}")).unwrap();
    let ext = name.rsplit('.').next().unwrap();
    let mem = Sound::from_bytes_channels_with(&bytes, Some(ext), opts).unwrap();
    assert_eq!(mem[0].samples(), enc.samples(), "{name}: in-memory loader");
}

#[test]
fn mp3_exact_timing_is_gapless() {
    check_aligned(
        "one_two_three_four_five_lame.mp3",
        &DecodeOptions::default().exact_mp3_timing(true),
    );
}

#[test]
fn mp3_legacy_timing_is_untrimmed() {
    let legacy = DecodeOptions::default().mp3_timing(Mp3Timing::Legacy);
    let name = format!("{FIX}one_two_three_four_five_lame.mp3");
    let wav = Sound::from_file(format!("{FIX}one_two_three_four_five.wav")).unwrap();
    let mp3 = Sound::from_file_with(&name, &legacy).unwrap();
    assert_eq!(mp3.samples().len(), wav.samples().len() + 1152);
    let c = corr_at(wav.samples(), mp3.samples(), 1105);
    assert!(c > 0.99, "legacy MP3 should be 1105 samples late (corr {c})");
    let bytes = std::fs::read(&name).unwrap();
    let mem = Sound::from_bytes_channels_with(&bytes, Some("mp3"), &legacy).unwrap();
    assert_eq!(mem[0].samples(), mp3.samples());
}

#[test]
fn mp3_default_is_praat_timing() {
    assert_eq!(DecodeOptions::default().mp3(), Mp3Timing::Praat);
    assert_eq!(DecodeOptions::default().exact_mp3_timing(false).mp3(), Mp3Timing::Praat);
    let name = format!("{FIX}one_two_three_four_five_lame.mp3");
    let praat = DecodeOptions::default().mp3_timing(Mp3Timing::Praat);
    assert_eq!(
        Sound::from_file(&name).unwrap().samples(),
        Sound::from_file_with(&name, &praat).unwrap().samples()
    );
    let bytes = std::fs::read(&name).unwrap();
    assert_eq!(Sound::from_bytes_channels(&bytes, Some("mp3")).unwrap()[0].samples().len(), 39695);
}

#[test]
fn ogg_vorbis_is_gapless_by_default() {
    check_aligned("one_two_three_four_five.ogg", &DecodeOptions::default());
    check_aligned(
        "one_two_three_four_five.ogg",
        &DecodeOptions::default().exact_mp3_timing(true),
    );
}

/// Praat's MP3 timing: parselmouth 0.4.7 reads these files as 39695 and
/// 38543 samples. The samples are our decoder's untrimmed output, with
/// the header frame's silence put back and Praat's 625-sample delay dropped.
#[test]
fn mp3_praat_timing() {
    let praat = DecodeOptions::default().mp3_timing(Mp3Timing::Praat);
    for (name, n, header_frame) in [
        ("one_two_three_four_five_lame.mp3", 39695usize, true),
        ("one_two_three_four_five.mp3", 38543, false),
    ] {
        let path = format!("{FIX}{name}");
        let legacy =
            Sound::from_file_with(&path, &DecodeOptions::default().mp3_timing(Mp3Timing::Legacy)).unwrap();
        let p = Sound::from_file_with(&path, &praat).unwrap();
        assert_eq!(p.samples().len(), n, "{name}");
        // Index i of Praat's sound is index i + 625 - lead of ours.
        let shift = if header_frame { 625 - 576 } else { 625 };
        assert_eq!(p.samples(), &legacy.samples()[shift..shift + n], "{name}");
        let chans = Sound::from_file_channels_with(&path, &praat).unwrap();
        assert_eq!(chans[0].samples(), p.samples(), "{name}: channel loader");
        let bytes = std::fs::read(&path).unwrap();
        let mem = Sound::from_bytes_channels_with(&bytes, Some("mp3"), &praat).unwrap();
        assert_eq!(mem[0].samples(), p.samples(), "{name}: in-memory loader");
    }
    // Other formats: unchanged.
    for name in ["one_two_three_four_five.wav", "one_two_three_four_five.ogg", "one_two_three_four_five.flac"] {
        let path = format!("{FIX}{name}");
        assert_eq!(
            Sound::from_file_with(&path, &praat).unwrap().samples(),
            Sound::from_file(&path).unwrap().samples(),
            "{name}"
        );
    }
}
