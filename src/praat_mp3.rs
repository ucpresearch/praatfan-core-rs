//! Praat's MP3 timing ([`crate::Mp3Timing::Praat`]).
//!
//! Praat 6.1.38 reads MPEG audio with libmad (`external/mp3/mp3.cpp`). Its
//! sound has `frames × samples_per_frame − 625` samples, where 625 is its
//! fixed delay (`MP3F_DECODER_DELAY` 529 + `MP3F_ENCODER_DELAY` 96, dropped
//! from the start) and `frames` counts every frame libmad finds:
//!
//! - including a Xing/Info/VBRI header frame, which decodes to silence;
//! - but only frames followed by at least 8 more bytes of the file
//!   (libmad's `MAD_BUFFER_GUARD`; usually this drops the last frame);
//! - stopping at a frame whose channels, rate or frame size differ from the
//!   first frame's.
//!
//! An ID3v2 tag at the start is skipped. We get the same timeline from our
//! decoder's untrimmed output (which omits the header frame) by putting the
//! header frame's silence back, dropping 625 samples and cutting to length.
//! Sample values still come from our floating-point decoder, within ~2e-6 of
//! libmad's fixed-point ones.

/// What [`layout`] finds in an MPEG audio file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Layout {
    /// Frames Praat counts (see the module docs).
    pub counted_frames: usize,
    pub samples_per_frame: usize,
    /// The first frame is a Xing/Info/VBRI header frame (no audio).
    pub header_frame: bool,
}

/// Praat's fixed MP3 delay, in samples.
pub(crate) const PRAAT_DELAY: usize = 625;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Frame {
    offset: usize,
    len: usize,
    samples: usize,
    rate: u32,
    channels: u8,
    mpeg1: bool,
    layer: u8,
}

fn parse_header(b: &[u8], offset: usize) -> Option<Frame> {
    let h = b.get(offset..offset + 4)?;
    if h[0] != 0xFF || h[1] & 0xE0 != 0xE0 {
        return None;
    }
    let version = (h[1] >> 3) & 3; // 3 = MPEG-1, 2 = MPEG-2, 0 = MPEG-2.5
    let layer = 4 - ((h[1] >> 1) & 3); // 4 = reserved
    let bitrate_index = (h[2] >> 4) as usize;
    let rate_index = ((h[2] >> 2) & 3) as usize;
    let padding = ((h[2] >> 1) & 1) as usize;
    if version == 1 || layer == 4 || bitrate_index == 0 || bitrate_index == 15 || rate_index == 3 {
        return None; // reserved values, or free format (not supported)
    }
    let mpeg1 = version == 3;
    const BITRATES: [[u16; 15]; 6] = [
        [0, 32, 64, 96, 128, 160, 192, 224, 256, 288, 320, 352, 384, 416, 448], // MPEG-1 L1
        [0, 32, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384],    // MPEG-1 L2
        [0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320],     // MPEG-1 L3
        [0, 32, 48, 56, 64, 80, 96, 112, 128, 144, 160, 176, 192, 224, 256],    // MPEG-2 L1
        [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160],         // MPEG-2 L2
        [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160],         // MPEG-2 L3
    ];
    let table = if mpeg1 { 0 } else { 3 } + (layer as usize - 1);
    let bitrate = BITRATES[table][bitrate_index] as usize * 1000;
    let rate = [44100u32, 48000, 32000][rate_index] >> match version {
        3 => 0,
        2 => 1,
        _ => 2,
    };
    let (samples, len) = if layer == 1 {
        (384, (12 * bitrate / rate as usize + padding) * 4)
    } else {
        let samples = if layer == 3 && !mpeg1 { 576 } else { 1152 };
        (samples, samples / 8 * bitrate / rate as usize + padding)
    };
    let channels = if h[3] >> 6 == 3 { 1 } else { 2 };
    Some(Frame { offset, len, samples, rate, channels, mpeg1, layer })
}

/// Whether the frame is a Xing/Info (after the side info) or VBRI (at 32
/// bytes after the header) header frame.
fn is_header_frame(b: &[u8], f: &Frame) -> bool {
    if f.layer != 3 {
        return false;
    }
    let side = match (f.mpeg1, f.channels) {
        (true, 1) => 17,
        (true, _) => 32,
        (false, 1) => 9,
        (false, _) => 17,
    };
    let at = |o: usize| b.get(f.offset + o..f.offset + o + 4);
    matches!(at(4 + side), Some(b"Xing") | Some(b"Info")) || at(36) == Some(b"VBRI")
}

/// Praat's frame count and frame size for an MPEG audio file, or `None` if
/// no frame is found.
pub(crate) fn layout(b: &[u8]) -> Option<Layout> {
    let mut pos = 0;
    if b.len() >= 10 && &b[..3] == b"ID3" && b[6..10].iter().all(|&x| x < 0x80) {
        pos = 10 + ((b[6] as usize) << 21 | (b[7] as usize) << 14 | (b[8] as usize) << 7 | b[9] as usize);
    }
    let mut first: Option<Frame> = None;
    let mut header_frame = false;
    let mut counted = 0;
    while pos + 4 <= b.len() {
        let Some(f) = parse_header(b, pos) else {
            pos += 1; // resynchronise, as libmad does
            continue;
        };
        match first {
            None => {
                header_frame = is_header_frame(b, &f);
                first = Some(f);
            }
            Some(f0) if (f.rate, f.channels, f.samples) != (f0.rate, f0.channels, f0.samples) => break,
            Some(_) => {}
        }
        if f.offset + f.len + 8 <= b.len() {
            counted += 1;
        }
        pos += f.len.max(1);
    }
    first.map(|f0| Layout { counted_frames: counted, samples_per_frame: f0.samples, header_frame })
}

/// Turn our decoder's untrimmed samples of one channel into Praat's.
pub(crate) fn apply(samples: &[f64], layout: &Layout) -> Vec<f64> {
    let n = (layout.counted_frames * layout.samples_per_frame).saturating_sub(PRAAT_DELAY);
    // The stream as libmad sees it: the header frame's silence, then the audio.
    let lead = if layout.header_frame { layout.samples_per_frame } else { 0 };
    let mut out = Vec::with_capacity(n);
    for i in PRAAT_DELAY..PRAAT_DELAY + n {
        out.push(if i < lead { 0.0 } else { samples.get(i - lead).copied().unwrap_or(0.0) });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture(name: &str) -> Vec<u8> {
        std::fs::read(format!("{}/tests/fixtures/{}", env!("CARGO_MANIFEST_DIR"), name)).unwrap()
    }

    #[test]
    fn layouts_of_the_fixtures() {
        // parselmouth 0.4.7: 39695 and 38543 samples.
        let l = layout(&fixture("one_two_three_four_five_lame.mp3")).unwrap();
        assert_eq!(l, Layout { counted_frames: 70, samples_per_frame: 576, header_frame: true });
        assert_eq!(70 * 576 - PRAAT_DELAY, 39695);
        let l = layout(&fixture("one_two_three_four_five.mp3")).unwrap();
        assert_eq!(l, Layout { counted_frames: 68, samples_per_frame: 576, header_frame: false });
        assert_eq!(68 * 576 - PRAAT_DELAY, 38543);
    }

    #[test]
    fn not_mpeg() {
        assert_eq!(layout(b""), None);
        assert_eq!(layout(&fixture("one_two_three_four_five.flac")[..64]), None);
    }

    #[test]
    fn apply_shifts_and_cuts() {
        let l = Layout { counted_frames: 3, samples_per_frame: 576, header_frame: true };
        let x: Vec<f64> = (1..=2000).map(|i| i as f64).collect();
        let y = apply(&x, &l);
        assert_eq!(y.len(), 3 * 576 - 625);
        // Sample 625 of [576 zeros, x...] is x[49].
        assert_eq!(y[0], 50.0);
        let l = Layout { header_frame: false, ..l };
        assert_eq!(apply(&x, &l)[0], 626.0);
        // Past the decoded audio: zeros.
        let l = Layout { counted_frames: 10, samples_per_frame: 576, header_frame: false };
        assert_eq!(*apply(&x, &l).last().unwrap(), 0.0);
    }
}
