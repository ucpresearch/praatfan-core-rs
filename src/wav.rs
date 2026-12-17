//! WAV reader that follows Praat's `Melder_checkWavFile` /
//! `Melder_readAudioToFloat` (6.1.38): PCM 8/16/24/32-bit, 32/64-bit float,
//! A-law and mu-law, and the same repairs of damaged files.

use std::io::{Read, Seek, SeekFrom};

use crate::{PraatError, Result};

#[derive(Clone, Copy)]
enum Encoding {
    U8,
    I16,
    I24,
    I32,
    F32,
    F64,
    ALaw,
    MuLaw,
}

impl Encoding {
    fn new(tag: u16, bits: u16) -> Option<Self> {
        Some(match (tag, bits) {
            (1, 25..) => Self::I32,
            (1, 17..) => Self::I24,
            (1, 9..) => Self::I16,
            (1, _) => Self::U8,
            (3, 64) => Self::F64,
            (3, 32) => Self::F32,
            (6, 8) => Self::ALaw,
            (7, 8) => Self::MuLaw,
            _ => return None,
        })
    }

    fn bytes(self) -> usize {
        match self {
            Self::U8 | Self::ALaw | Self::MuLaw => 1,
            Self::I16 => 2,
            Self::I24 => 3,
            Self::I32 | Self::F32 => 4,
            Self::F64 => 8,
        }
    }

    fn decode(self, b: &[u8]) -> f64 {
        match self {
            Self::U8 => b[0] as f64 / 128.0 - 1.0,
            Self::I16 => i16::from_le_bytes([b[0], b[1]]) as f64 / 32768.0,
            Self::I24 => i32::from_le_bytes([0, b[0], b[1], b[2]]) as f64 / 2147483648.0,
            Self::I32 => i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f64 / 2147483648.0,
            Self::F32 => f32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f64,
            Self::F64 => f64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]),
            Self::ALaw => alaw(b[0]) as f64 / 32768.0,
            Self::MuLaw => mulaw(b[0]) as f64 / 32768.0,
        }
    }
}

/// ITU-T G.711 A-law to 16-bit linear.
fn alaw(code: u8) -> i32 {
    let a = code ^ 0x55;
    let mantissa = ((a & 0x0f) as i32) << 4;
    let magnitude = match (a & 0x70) >> 4 {
        0 => mantissa + 8,
        segment => (mantissa + 0x108) << (segment - 1),
    };
    if a & 0x80 != 0 { magnitude } else { -magnitude }
}

/// ITU-T G.711 mu-law to 16-bit linear.
fn mulaw(code: u8) -> i32 {
    let u = !code;
    let magnitude = ((((u & 0x0f) as i32) << 3) + 0x84) << ((u & 0x70) >> 4);
    if u & 0x80 != 0 { 0x84 - magnitude } else { magnitude - 0x84 }
}

/// Data-chunk sizes from here on mean "length unknown": Praat treats the last
/// 100 values so (ffmpeg writes 0xFFFFFFFF to a pipe). sox writes 0x7FFFF000,
/// which Praat takes literally (a billion zero samples); we do not.
const UNKNOWN_SIZES: std::ops::RangeFrom<u32> = u32::MAX - 99..;
const SOX_PIPE_SIZE: u32 = 0x7fff_f000;

/// Read exactly `buf.len()` bytes unless the stream ends; return the count.
fn read_up_to<R: Read>(reader: &mut R, buf: &mut [u8]) -> std::io::Result<usize> {
    let mut filled = 0;
    while filled < buf.len() {
        match reader.read(&mut buf[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(filled)
}

/// Decode a WAV stream into its sample rate and channels.
///
/// `Ok(None)` if it is not a WAV file or uses an encoding Praat cannot read
/// either (the caller then tries its other decoders). Like Praat, samples the
/// header announces but the file lacks are zero.
pub(crate) fn read<R: Read + Seek>(reader: &mut R) -> Result<Option<(f64, Vec<Vec<f64>>)>> {
    let mut riff = [0u8; 12];
    if read_up_to(reader, &mut riff)? < 12 || &riff[..4] != b"RIFF" || &riff[8..] != b"WAVE" {
        return Ok(None);
    }
    let mut format: Option<(usize, f64, u16, Encoding)> = None;
    let mut data: Option<(u64, u32)> = None;
    while format.is_none() || data.is_none() {
        let mut header = [0u8; 8];
        if read_up_to(reader, &mut header)? < 8 {
            return Ok(None);
        }
        let size = u32::from_le_bytes([header[4], header[5], header[6], header[7]]);
        let start = reader.stream_position()?;
        match &header[..4] {
            b"fmt " => {
                let mut fmt = [0u8; 26];
                let wanted = fmt.len().min(size as usize);
                if wanted < 16 || read_up_to(reader, &mut fmt[..wanted])? < wanted {
                    return Ok(None);
                }
                let u16_at = |i: usize| u16::from_le_bytes([fmt[i], fmt[i + 1]]);
                let mut tag = u16_at(0);
                if tag == 0xfffe {
                    tag = u16_at(24);
                }
                let channels = u16_at(2) as usize;
                let rate = i32::from_le_bytes([fmt[4], fmt[5], fmt[6], fmt[7]]);
                let bits = if u16_at(14) == 0 { 16 } else { u16_at(14) };
                let Some(encoding) = Encoding::new(tag, bits) else {
                    return Ok(None);
                };
                if channels == 0 || rate <= 0 || !(4..=64).contains(&bits) {
                    return Ok(None);
                }
                format = Some((channels, rate as f64, bits, encoding));
            }
            b"data" => data = Some((start, size)),
            _ => {}
        }
        if format.is_none() || data.is_none() {
            // Chunks are padded to an even length.
            reader.seek(SeekFrom::Start(start + size as u64 + (size & 1) as u64))?;
        }
    }
    let (Some((channels, rate, bits, encoding)), Some((start, size))) = (format, data) else {
        return Ok(None);
    };

    let available = reader.seek(SeekFrom::End(0))?.saturating_sub(start);
    let unknown = UNKNOWN_SIZES.contains(&size) || (size >= SOX_PIPE_SIZE && available < size as u64);
    let data_bytes = if unknown { available } else { size as u64 };
    let frame_bytes = channels * encoding.bytes();
    let num_frames = (data_bytes / channels as u64 / bits.div_ceil(8) as u64) as usize;
    reader.seek(SeekFrom::Start(start))?;

    // The length comes from the header, so a corrupt one must not abort.
    let mut out: Vec<Vec<f64>> = Vec::with_capacity(channels);
    for _ in 0..channels {
        let mut channel = Vec::new();
        channel.try_reserve_exact(num_frames).map_err(|_| {
            PraatError::Analysis(format!("WAV file too large: {num_frames} samples per channel"))
        })?;
        out.push(channel);
    }
    const BLOCK_FRAMES: usize = 16384;
    let mut block = vec![0u8; BLOCK_FRAMES.min(num_frames) * frame_bytes];
    let mut done = 0;
    while done < num_frames {
        let frames = BLOCK_FRAMES.min(num_frames - done);
        let wanted = frames * frame_bytes;
        let got = read_up_to(reader, &mut block[..wanted])?;
        // A sample cut in half: Praat keeps the bytes of an integer one (the
        // missing bytes are 0) and drops a float.
        let mut samples = got / encoding.bytes();
        if got % encoding.bytes() != 0 && !matches!(encoding, Encoding::F32 | Encoding::F64) {
            samples += 1;
            block[got..samples * encoding.bytes()].fill(0);
        }
        for (i, bytes) in block[..samples * encoding.bytes()].chunks_exact(encoding.bytes()).enumerate() {
            out[i % channels].push(encoding.decode(bytes));
        }
        done += frames;
        if got < wanted {
            break;
        }
    }
    for channel in &mut out {
        channel.resize(num_frames, 0.0);
    }
    Ok(Some((rate, out)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn wav(tag: u16, bits: u16, channels: u16, data: &[u8], size: u32) -> Vec<u8> {
        let align = channels * bits.div_ceil(8);
        let mut v = b"RIFF\0\0\0\0WAVEfmt \x10\0\0\0".to_vec();
        v.extend(tag.to_le_bytes());
        v.extend(channels.to_le_bytes());
        v.extend(8000u32.to_le_bytes());
        v.extend((8000 * align as u32).to_le_bytes());
        v.extend(align.to_le_bytes());
        v.extend(bits.to_le_bytes());
        v.extend(b"data");
        v.extend(size.to_le_bytes());
        v.extend(data);
        v
    }

    fn decode(bytes: Vec<u8>) -> Vec<Vec<f64>> {
        let (rate, channels) = read(&mut Cursor::new(bytes)).unwrap().unwrap();
        assert_eq!(rate, 8000.0);
        channels
    }

    #[test]
    fn truncated_data_is_zero_padded() {
        let data = [0, 0x40, 0, 0xc0, 0, 0x20, 0x80]; // 3.5 samples of 6
        let out = decode(wav(1, 16, 2, &data, 12));
        assert_eq!(out, vec![vec![0.5, 0.25, 0.0], vec![-0.5, 128.0 / 32768.0, 0.0]]);
    }

    #[test]
    fn unknown_length_runs_to_end_of_file() {
        for size in [u32::MAX, SOX_PIPE_SIZE, SOX_PIPE_SIZE + 44] {
            assert_eq!(decode(wav(1, 16, 1, &[0, 0x40, 0, 0xc0], size)), vec![vec![0.5, -0.5]]);
        }
    }

    #[test]
    fn companded_extremes() {
        assert_eq!((mulaw(0x00), mulaw(0x80), mulaw(0x7f), mulaw(0xff)), (-32124, 32124, 0, 0));
        assert_eq!((alaw(0x00), alaw(0x80), alaw(0x2a), alaw(0x55)), (-5504, 5504, -32256, -8));
        assert_eq!(decode(wav(7, 8, 1, &[0x80], 1)), vec![vec![32124.0 / 32768.0]]);
    }

    #[test]
    fn other_files_are_left_to_other_decoders() {
        assert!(read(&mut Cursor::new(b"fLaC".to_vec())).unwrap().is_none());
        assert!(read(&mut Cursor::new(wav(2, 4, 1, &[0; 8], 8))).unwrap().is_none()); // ADPCM
    }
}
