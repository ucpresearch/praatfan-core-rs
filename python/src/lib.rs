//! Python bindings for praatfan-core-rs
//!
//! This module provides Python bindings using PyO3 for the praatfan-core-rs
//! acoustic analysis library.

use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

// Import from praatfan-core-rs (use :: to disambiguate from pymodule name)
use ::praatfan_core::{
    FrequencyUnit, Interpolation, IntensityAveraging, PeakInterpolation, PitchUnit, WindowShape,
    Sound as RustSound,
    Pitch as RustPitch,
    PitchMethod as RustPitchMethod,
    Formant as RustFormant,
    FormantPath as RustFormantPath,
    Intensity as RustIntensity,
    Spectrum as RustSpectrum,
    Spectrogram as RustSpectrogram,
    Harmonicity as RustHarmonicity,
    SpeechReference as RustSpeechReference,
};

/// Python wrapper for Sound
#[pyclass(name = "Sound")]
pub struct PySound {
    inner: RustSound,
}

#[pymethods]
impl PySound {
    /// Create a Sound from raw samples
    ///
    /// Parameters
    /// ----------
    /// samples : numpy.ndarray
    ///     Audio samples as a 1D float64 array
    /// sample_rate : float
    ///     Sample rate in Hz
    #[new]
    fn new(samples: PyReadonlyArray1<f64>, sample_rate: f64) -> Self {
        let samples = samples.as_slice().unwrap().to_vec();
        PySound {
            inner: RustSound::from_samples_owned(samples, sample_rate),
        }
    }

    /// Load a Sound from an audio file
    ///
    /// Supports WAV, FLAC, MP3, OGG and NIST SPHERE (including shorten-compressed).
    ///
    /// Parameters
    /// ----------
    /// path : str
    ///     Path to the audio file
    /// exact_mp3_timing : bool, keyword-only, default False
    ///     Trim the MP3 encoder delay and padding so timestamps match the
    ///     original recording (same as ``mp3_timing="exact"``). Ogg Vorbis is
    ///     always trimmed; other formats are unaffected.
    /// mp3_timing : str, keyword-only, default None
    ///     ``"praat"`` (the default since 0.1.19): Praat's own MP3 start and
    ///     length, so the sound has as many samples, at the same times, as
    ///     Praat's ``Read from file`` (values within ~2e-6). ``"exact"``: as
    ///     ``exact_mp3_timing=True``. ``"legacy"``: the untrimmed timing of
    ///     earlier releases (e.g. 1105 samples late for LAME/ffmpeg).
    ///     Cannot be combined with ``exact_mp3_timing=True``.
    #[staticmethod]
    #[pyo3(signature = (path, *, exact_mp3_timing = false, mp3_timing = None))]
    fn from_file(path: &str, exact_mp3_timing: bool, mp3_timing: Option<&str>) -> PyResult<Self> {
        use praatfan_core::Mp3Timing;
        let timing = match (mp3_timing, exact_mp3_timing) {
            (None, on) => if on { Mp3Timing::Exact } else { Mp3Timing::default() },
            (Some(_), true) => {
                return Err(PyValueError::new_err(
                    "give either exact_mp3_timing or mp3_timing, not both",
                ))
            }
            (Some("legacy"), false) => Mp3Timing::Legacy,
            (Some("exact"), false) => Mp3Timing::Exact,
            (Some("praat"), false) => Mp3Timing::Praat,
            (Some(other), false) => {
                return Err(PyValueError::new_err(format!(
                    "mp3_timing must be \"legacy\", \"exact\" or \"praat\", got {:?}",
                    other
                )))
            }
        };
        let opts = praatfan_core::DecodeOptions::default().mp3_timing(timing);
        RustSound::from_file_with(path, &opts)
            .map(|s| PySound { inner: s })
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    /// Get the sample rate in Hz
    #[getter]
    fn sample_rate(&self) -> f64 {
        self.inner.sample_rate()
    }

    /// Get the total duration in seconds
    #[getter]
    fn duration(&self) -> f64 {
        self.inner.duration()
    }

    /// Get the number of samples
    #[getter]
    fn num_samples(&self) -> usize {
        self.inner.num_samples()
    }

    /// Get the start time (time of first sample)
    #[getter]
    fn start_time(&self) -> f64 {
        self.inner.start_time()
    }

    /// Get the end time
    #[getter]
    fn end_time(&self) -> f64 {
        self.inner.end_time()
    }

    /// Time of the first sample's centre (Praat's ``x1``). Equals
    /// ``start_time + 0.5 / sample_rate`` except after ``resample``, where
    /// Praat centres the new samples in the original time domain.
    #[getter]
    fn x1(&self) -> f64 {
        self.inner.x1()
    }

    /// Get the audio samples as a numpy array
    fn samples<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.samples().to_vec().into_pyarray_bound(py)
    }

    /// Get the sample value at a specific time.
    ///
    /// ``interpolation``: "nearest", "linear", "cubic", "sinc70" (default,
    /// as in Praat's ``Sound: Get value at time``) or "sinc700". Matches
    /// Praat's ``Vector_getValueAtX``.
    #[pyo3(signature = (time, interpolation = "sinc70"))]
    fn get_value_at_time(&self, time: f64, interpolation: &str) -> PyResult<Option<f64>> {
        let interp = parse_interpolation(interpolation)?;
        Ok(self.inner.get_value_at_time_interpolated(time, interp))
    }

    /// Extract a portion of the sound
    fn extract_part(
        &self,
        start_time: f64,
        end_time: f64,
        window_shape: &str,
        relative_width: f64,
        preserve_times: bool,
    ) -> PyResult<Self> {
        let ws = parse_window_shape(window_shape)?;
        self.inner
            .extract_part(start_time, end_time, ws, relative_width, preserve_times)
            .map(|s| PySound { inner: s })
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    /// Apply pre-emphasis filter. As Praat's "Filter (pre-emphasis)" (and
    /// parselmouth's default), the result is rescaled to a peak of 0.99
    /// unless ``normalize=False``.
    #[pyo3(signature = (from_frequency = 50.0, normalize = true))]
    fn pre_emphasis(&self, from_frequency: f64, normalize: bool) -> Self {
        let s = self.inner.pre_emphasis(from_frequency);
        PySound { inner: if normalize { s.scale_peak(0.99) } else { s } }
    }

    /// Apply de-emphasis filter (inverse of pre-emphasis); rescaled to a
    /// 0.99 peak unless ``normalize=False``, as in Praat.
    #[pyo3(signature = (from_frequency = 50.0, normalize = true))]
    fn de_emphasis(&self, from_frequency: f64, normalize: bool) -> Self {
        let s = self.inner.de_emphasis(from_frequency);
        PySound { inner: if normalize { s.scale_peak(0.99) } else { s } }
    }

    /// Get the root-mean-square amplitude
    fn rms(&self) -> f64 {
        self.inner.rms()
    }

    /// Get the peak amplitude
    fn peak(&self) -> f64 {
        self.inner.peak()
    }

    /// Compute pitch contour
    ///
    /// Parameters
    /// ----------
    /// time_step : float
    ///     Time between analysis frames (0.0 for automatic)
    /// pitch_floor : float
    ///     Minimum pitch (Hz), typically 75
    /// pitch_ceiling : float
    ///     Maximum pitch (Hz), typically 600
    /// voicing_threshold : float, optional
    ///     Voicing threshold for the Viterbi path finder (default 0.45).
    ///     Set to 0.0 to accept nearly all candidates as voiced, useful
    ///     for local voicing decisions based on per-frame strength values.
    /// silence_threshold : float, optional
    ///     Silence threshold (default 0.03)
    /// octave_cost : float, optional
    ///     Octave cost (default 0.01)
    /// octave_jump_cost : float, optional
    ///     Octave jump cost (default 0.35)
    /// voiced_unvoiced_cost : float, optional
    ///     Voiced/unvoiced transition cost (default 0.14)
    #[pyo3(signature = (time_step, pitch_floor, pitch_ceiling, voicing_threshold=0.45, silence_threshold=0.03, octave_cost=0.01, octave_jump_cost=0.35, voiced_unvoiced_cost=0.14))]
    fn to_pitch(
        &self,
        py: Python<'_>,
        time_step: f64,
        pitch_floor: f64,
        pitch_ceiling: f64,
        voicing_threshold: f64,
        silence_threshold: f64,
        octave_cost: f64,
        octave_jump_cost: f64,
        voiced_unvoiced_cost: f64,
    ) -> PyPitch {
        let inner = py.allow_threads(|| {
            RustPitch::from_sound_full(
                &self.inner,
                time_step,
                pitch_floor,
                pitch_ceiling,
                15,
                silence_threshold,
                voicing_threshold,
                octave_cost,
                octave_jump_cost,
                voiced_unvoiced_cost,
            )
        });
        PyPitch { inner }
    }

    /// Compute pitch contour using the cross-correlation (FCC) method.
    ///
    /// Equivalent to Praat's ``Sound: To Pitch (cc)``. Uses the same Viterbi
    /// path-finder as :meth:`to_pitch` but with FCC candidate scoring.
    ///
    /// Parameters
    /// ----------
    /// time_step : float
    ///     Time between analysis frames (0.0 for automatic).
    /// pitch_floor : float
    ///     Minimum pitch (Hz), typically 75.
    /// pitch_ceiling : float
    ///     Maximum pitch (Hz), typically 600.
    /// voicing_threshold : float, optional
    ///     Voicing threshold for the Viterbi path finder (default 0.45).
    /// silence_threshold : float, optional
    ///     Silence threshold (default 0.03).
    /// octave_cost : float, optional
    ///     Octave cost (default 0.01).
    /// octave_jump_cost : float, optional
    ///     Octave jump cost (default 0.35).
    /// voiced_unvoiced_cost : float, optional
    ///     Voiced/unvoiced transition cost (default 0.14).
    /// very_accurate : bool, keyword-only
    ///     Praat's "Very accurate" option (default False, as in Praat):
    ///     True refines peaks with SINC700 interpolation instead of SINC70.
    #[pyo3(signature = (time_step, pitch_floor, pitch_ceiling, voicing_threshold=0.45, silence_threshold=0.03, octave_cost=0.01, octave_jump_cost=0.35, voiced_unvoiced_cost=0.14, *, very_accurate=false))]
    fn to_pitch_cc(
        &self,
        py: Python<'_>,
        time_step: f64,
        pitch_floor: f64,
        pitch_ceiling: f64,
        voicing_threshold: f64,
        silence_threshold: f64,
        octave_cost: f64,
        octave_jump_cost: f64,
        voiced_unvoiced_cost: f64,
        very_accurate: bool,
    ) -> PyPitch {
        let method = if very_accurate { RustPitchMethod::FccAccurate } else { RustPitchMethod::FccNormal };
        let inner = py.allow_threads(|| {
            RustPitch::from_sound_with_method(
                &self.inner,
                time_step,
                pitch_floor,
                pitch_ceiling,
                15,
                silence_threshold,
                voicing_threshold,
                octave_cost,
                octave_jump_cost,
                voiced_unvoiced_cost,
                1.0,
                method,
            )
        });
        PyPitch { inner }
    }

    /// Autocorrelation pitch with a speech-referenced amplitude reference.
    ///
    /// Same analysis as :meth:`to_pitch`, except the amplitude reference used
    /// for per-frame relative intensity (the silence gate and voiced-candidate
    /// strength) is decoupled from the whole-file peak. On long conversational
    /// recordings the whole-file peak is set by whatever is loudest anywhere
    /// (a click, laugh, or interviewer burst), which forces quiet voiced
    /// frames unvoiced; this variant is robust to that.
    ///
    /// Parameters
    /// ----------
    /// (same as :meth:`to_pitch`)
    /// reference_peak : float or None, keyword-only
    ///     If a float, it is used wherever the whole-file peak is used in the
    ///     original analysis (must be finite and > 0). If None (default), a
    ///     speech reference is estimated internally with
    ///     :func:`estimate_speech_reference` default parameters.
    ///
    /// The original :meth:`to_pitch` remains byte-identical to Praat.
    #[pyo3(signature = (time_step, pitch_floor, pitch_ceiling, voicing_threshold=0.45, silence_threshold=0.03, octave_cost=0.01, octave_jump_cost=0.35, voiced_unvoiced_cost=0.14, *, reference_peak=None))]
    fn to_pitch_ac_referenced(
        &self,
        py: Python<'_>,
        time_step: f64,
        pitch_floor: f64,
        pitch_ceiling: f64,
        voicing_threshold: f64,
        silence_threshold: f64,
        octave_cost: f64,
        octave_jump_cost: f64,
        voiced_unvoiced_cost: f64,
        reference_peak: Option<f64>,
    ) -> PyResult<PyPitch> {
        let inner = py.allow_threads(|| {
            RustPitch::from_sound_with_method_referenced(
                &self.inner,
                time_step,
                pitch_floor,
                pitch_ceiling,
                15,
                silence_threshold,
                voicing_threshold,
                octave_cost,
                octave_jump_cost,
                voiced_unvoiced_cost,
                3.0,
                RustPitchMethod::AcHanning,
                reference_peak,
            )
        })
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(PyPitch { inner })
    }

    /// Cross-correlation pitch with a speech-referenced amplitude reference.
    ///
    /// Same analysis as :meth:`to_pitch_cc`; see
    /// :meth:`to_pitch_ac_referenced` for the ``reference_peak`` semantics. ``very_accurate`` is as in :meth:`to_pitch_cc`.
    #[pyo3(signature = (time_step, pitch_floor, pitch_ceiling, voicing_threshold=0.45, silence_threshold=0.03, octave_cost=0.01, octave_jump_cost=0.35, voiced_unvoiced_cost=0.14, *, reference_peak=None, very_accurate=false))]
    fn to_pitch_cc_referenced(
        &self,
        py: Python<'_>,
        time_step: f64,
        pitch_floor: f64,
        pitch_ceiling: f64,
        voicing_threshold: f64,
        silence_threshold: f64,
        octave_cost: f64,
        octave_jump_cost: f64,
        voiced_unvoiced_cost: f64,
        reference_peak: Option<f64>,
        very_accurate: bool,
    ) -> PyResult<PyPitch> {
        let method = if very_accurate { RustPitchMethod::FccAccurate } else { RustPitchMethod::FccNormal };
        let inner = py.allow_threads(|| {
            RustPitch::from_sound_with_method_referenced(
                &self.inner,
                time_step,
                pitch_floor,
                pitch_ceiling,
                15,
                silence_threshold,
                voicing_threshold,
                octave_cost,
                octave_jump_cost,
                voiced_unvoiced_cost,
                1.0,
                method,
                reference_peak,
            )
        })
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(PyPitch { inner })
    }

    /// Resample to a new sample rate.
    ///
    /// Uses Praat's FFT-based sinc interpolation (`Sound_resample`), producing
    /// bit-accurate output against parselmouth. If ``new_sample_rate`` is
    /// greater than or equal to the current rate, returns a copy without
    /// upsampling (matching Praat's behavior).
    ///
    /// Parameters
    /// ----------
    /// new_sample_rate : float
    ///     Target sample rate in Hz.
    ///
    /// Returns
    /// -------
    /// Sound
    fn resample(&self, py: Python<'_>, new_sample_rate: f64) -> Self {
        let inner = py.allow_threads(|| self.inner.resample(new_sample_rate));
        Self { inner }
    }

    /// Compute formants using Burg's LPC method
    ///
    /// Parameters
    /// ----------
    /// time_step : float
    ///     Time between analysis frames (0.0 for automatic)
    /// max_num_formants : float
    ///     Maximum number of formants (typically 5; fractional values such as
    ///     5.5 work as in Praat: LPC order = round(2 * max_num_formants))
    /// max_formant_hz : float
    ///     Maximum formant frequency (Hz). Use ~5000 for an adult male, ~5500 for an adult female
    /// window_length : float
    ///     Analysis window duration (typically 0.025)
    /// pre_emphasis_from : float
    ///     Pre-emphasis frequency (Hz), typically 50
    fn to_formant_burg(
        &self,
        py: Python<'_>,
        time_step: f64,
        max_num_formants: f64,
        max_formant_hz: f64,
        window_length: f64,
        pre_emphasis_from: f64,
    ) -> PyFormant {
        let inner = py.allow_threads(|| {
            RustFormant::from_sound_burg_f(
                &self.inner,
                time_step,
                max_num_formants,
                max_formant_hz,
                window_length,
                pre_emphasis_from,
            )
        });
        PyFormant { inner }
    }

    /// Compute Burg-LPC formants for each ceiling in ``max_formants_hz``.
    ///
    /// Equivalent to calling :meth:`to_formant_burg` once per ceiling with all
    /// other parameters fixed. Returns one ``Formant`` per ceiling in the same
    /// order. Ceilings are processed in parallel via rayon (releases the GIL).
    ///
    /// Parameters
    /// ----------
    /// time_step : float
    ///     Time between analysis frames (0.0 for automatic)
    /// max_num_formants : int
    ///     Maximum number of formants (typically 5)
    /// max_formants_hz : list[float]
    ///     Maximum formant frequencies in Hz, one per output Formant
    /// window_length : float
    ///     Analysis window duration (typically 0.025)
    /// pre_emphasis_from : float
    ///     Pre-emphasis frequency (Hz), typically 50
    ///
    /// Returns
    /// -------
    /// list[Formant]
    fn to_formant_burg_multi(
        &self,
        py: Python<'_>,
        time_step: f64,
        max_num_formants: usize,
        max_formants_hz: Vec<f64>,
        window_length: f64,
        pre_emphasis_from: f64,
    ) -> Vec<PyFormant> {
        let formants = py.allow_threads(|| {
            RustFormant::from_sound_burg_multi(
                &self.inner,
                time_step,
                max_num_formants,
                &max_formants_hz,
                window_length,
                pre_emphasis_from,
            )
        });
        formants.into_iter().map(|inner| PyFormant { inner }).collect()
    }

    /// Compute a FormantPath (multi-ceiling Burg analysis with Viterbi path selection).
    ///
    /// Mirrors Praat's ``Sound: To FormantPath (burg)``. Returns a
    /// :class:`FormantPath` whose path is initialised to the middle candidate;
    /// call :meth:`FormantPath.path_finder` to compute the optimum path.
    ///
    /// Parameters
    /// ----------
    /// time_step : float
    ///     Time between frames (seconds). Typically 0.005.
    /// max_num_formants : int
    ///     Maximum formants per frame (typically 5).
    /// middle_formant_ceiling : float
    ///     Center ceiling frequency in Hz (typically 5500 for female, 5000 for male).
    /// window_length : float
    ///     Analysis window duration (typically 0.025).
    /// pre_emphasis_from : float
    ///     Pre-emphasis frequency in Hz (typically 50).
    /// ceiling_step_size : float
    ///     Logarithmic step for ceilings (typically 0.05).
    /// number_of_steps_up_down : int
    ///     Ceilings generated: ``2 * N + 1`` around ``middle_formant_ceiling``.
    ///
    /// References
    /// ----------
    /// Boersma, P. & Weenink, D. *Praat: doing phonetics by computer.*
    /// Weenink, D. *FormantPath* (Praat: LPC/FormantPath.cpp, GPL-3).
    /// Jadoul, Y., Thompson, B., & de Boer, B. (2018). Introducing Parselmouth.
    /// *Journal of Phonetics, 71*, 1–15.
    fn to_formant_path_burg(
        &self,
        py: Python<'_>,
        time_step: f64,
        max_num_formants: usize,
        middle_formant_ceiling: f64,
        window_length: f64,
        pre_emphasis_from: f64,
        ceiling_step_size: f64,
        number_of_steps_up_down: usize,
    ) -> PyFormantPath {
        let inner = py.allow_threads(|| {
            self.inner.to_formant_path_burg(
                time_step,
                max_num_formants,
                middle_formant_ceiling,
                window_length,
                pre_emphasis_from,
                ceiling_step_size,
                number_of_steps_up_down,
            )
        });
        PyFormantPath { inner }
    }

    /// Compute intensity contour
    ///
    /// Parameters
    /// ----------
    /// min_pitch : float
    ///     Minimum expected pitch (Hz), determines window size
    /// time_step : float
    ///     Time between frames (0.0 for automatic)
    fn to_intensity(&self, py: Python<'_>, min_pitch: f64, time_step: f64) -> PyIntensity {
        let inner = py.allow_threads(|| {
            RustIntensity::from_sound(&self.inner, min_pitch, time_step, true)
        });
        PyIntensity { inner }
    }

    /// Compute spectrum (single-frame FFT)
    ///
    /// Parameters
    /// ----------
    /// fast : bool
    ///     If True, use power-of-2 FFT size for faster computation
    fn to_spectrum(&self, py: Python<'_>, fast: bool) -> PySpectrum {
        let inner = py.allow_threads(|| {
            RustSpectrum::from_sound(&self.inner, fast)
        });
        PySpectrum { inner }
    }

    /// Compute spectrogram (time-frequency representation)
    ///
    /// Parameters
    /// ----------
    /// effective_analysis_width : float
    ///     Effective window duration (seconds)
    /// max_frequency : float
    ///     Maximum frequency (Hz), 0 for Nyquist
    /// time_step : float
    ///     Time between frames (0 for automatic)
    /// frequency_step : float
    ///     Frequency resolution (Hz), 0 for automatic
    /// window_shape : str
    ///     Window function: "gaussian", "hanning", "hamming", "rectangular"
    fn to_spectrogram(
        &self,
        py: Python<'_>,
        effective_analysis_width: f64,
        max_frequency: f64,
        time_step: f64,
        frequency_step: f64,
        window_shape: &str,
    ) -> PyResult<PySpectrogram> {
        let ws = parse_window_shape(window_shape)?;
        let inner = py.allow_threads(|| {
            RustSpectrogram::from_sound(
                &self.inner,
                effective_analysis_width,
                max_frequency,
                time_step,
                frequency_step,
                ws,
            )
        });
        Ok(PySpectrogram { inner })
    }

    /// Compute harmonicity using autocorrelation method
    ///
    /// Parameters
    /// ----------
    /// time_step : float
    ///     Time between analysis frames (0.0 for automatic)
    /// min_pitch : float
    ///     Minimum expected pitch (Hz)
    /// silence_threshold : float
    ///     Threshold for silence detection (typically 0.1)
    /// periods_per_window : float
    ///     Number of periods per analysis window (typically 1.0)
    fn to_harmonicity_ac(
        &self,
        py: Python<'_>,
        time_step: f64,
        min_pitch: f64,
        silence_threshold: f64,
        periods_per_window: f64,
    ) -> PyHarmonicity {
        let inner = py.allow_threads(|| {
            RustHarmonicity::from_sound_ac(
                &self.inner,
                time_step,
                min_pitch,
                silence_threshold,
                periods_per_window,
            )
        });
        PyHarmonicity { inner }
    }

    /// Compute harmonicity using cross-correlation method
    ///
    /// Parameters
    /// ----------
    /// time_step : float
    ///     Time between analysis frames (0.0 for automatic)
    /// min_pitch : float
    ///     Minimum expected pitch (Hz)
    /// silence_threshold : float
    ///     Threshold for silence detection (typically 0.1)
    /// periods_per_window : float
    ///     Number of periods per analysis window (typically 1.0)
    fn to_harmonicity_cc(
        &self,
        py: Python<'_>,
        time_step: f64,
        min_pitch: f64,
        silence_threshold: f64,
        periods_per_window: f64,
    ) -> PyHarmonicity {
        let inner = py.allow_threads(|| {
            RustHarmonicity::from_sound_cc(
                &self.inner,
                time_step,
                min_pitch,
                silence_threshold,
                periods_per_window,
            )
        });
        PyHarmonicity { inner }
    }

    /// AC harmonicity with a speech-referenced amplitude reference.
    ///
    /// Same analysis as :meth:`to_harmonicity_ac`; see
    /// :meth:`to_pitch_ac_referenced` for the ``reference_peak`` semantics.
    #[pyo3(signature = (time_step, min_pitch, silence_threshold, periods_per_window, *, reference_peak=None))]
    fn to_harmonicity_ac_referenced(
        &self,
        py: Python<'_>,
        time_step: f64,
        min_pitch: f64,
        silence_threshold: f64,
        periods_per_window: f64,
        reference_peak: Option<f64>,
    ) -> PyResult<PyHarmonicity> {
        let inner = py.allow_threads(|| {
            RustHarmonicity::from_sound_ac_referenced(
                &self.inner,
                time_step,
                min_pitch,
                silence_threshold,
                periods_per_window,
                reference_peak,
            )
        })
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(PyHarmonicity { inner })
    }

    /// CC harmonicity with a speech-referenced amplitude reference.
    ///
    /// Same analysis as :meth:`to_harmonicity_cc`; see
    /// :meth:`to_pitch_ac_referenced` for the ``reference_peak`` semantics.
    #[pyo3(signature = (time_step, min_pitch, silence_threshold, periods_per_window, *, reference_peak=None))]
    fn to_harmonicity_cc_referenced(
        &self,
        py: Python<'_>,
        time_step: f64,
        min_pitch: f64,
        silence_threshold: f64,
        periods_per_window: f64,
        reference_peak: Option<f64>,
    ) -> PyResult<PyHarmonicity> {
        let inner = py.allow_threads(|| {
            RustHarmonicity::from_sound_cc_referenced(
                &self.inner,
                time_step,
                min_pitch,
                silence_threshold,
                periods_per_window,
                reference_peak,
            )
        })
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(PyHarmonicity { inner })
    }

    /// Create a pure tone (sine wave)
    #[staticmethod]
    fn create_tone(
        frequency: f64,
        duration: f64,
        sample_rate: f64,
        amplitude: f64,
        phase: f64,
    ) -> Self {
        PySound {
            inner: RustSound::create_tone(frequency, duration, sample_rate, amplitude, phase),
        }
    }

    /// Create silence
    #[staticmethod]
    fn create_silence(duration: f64, sample_rate: f64) -> Self {
        PySound {
            inner: RustSound::create_silence(duration, sample_rate),
        }
    }

    /// Praat's "To PointProcess (periodic, cc)": a default pitch analysis
    /// followed by cross-correlation pulse extraction.
    #[pyo3(signature = (pitch_floor = 75.0, pitch_ceiling = 600.0))]
    fn to_point_process_periodic_cc(&self, py: Python<'_>, pitch_floor: f64, pitch_ceiling: f64) -> PyPointProcess {
        let inner = py.allow_threads(|| self.inner.to_point_process_periodic_cc(pitch_floor, pitch_ceiling));
        PyPointProcess { inner }
    }

    /// Praat's "Sound & Pitch: To PointProcess (cc)".
    fn to_point_process_cc(&self, py: Python<'_>, pitch: &PyPitch) -> PyPointProcess {
        let inner = py.allow_threads(|| ::praatfan_core::PointProcess::from_sound_pitch_cc(&self.inner, &pitch.inner));
        PyPointProcess { inner }
    }
}

/// Python wrapper for Pitch
#[pyclass(name = "Pitch")]
pub struct PyPitch {
    inner: RustPitch,
}

#[pymethods]
impl PyPitch {
    /// Get pitch value at a specific time
    ///
    /// Parameters
    /// ----------
    /// time : float
    ///     Time to query
    /// unit : str
    ///     Unit for the result: "hertz", "mel", "semitones", "erb"
    /// interpolation : str
    ///     Interpolation method: "nearest", "linear", "cubic"
    ///
    /// Returns
    /// -------
    /// float or None
    ///     Pitch value, or None if unvoiced
    fn get_value_at_time(
        &self,
        time: f64,
        unit: &str,
        interpolation: &str,
    ) -> PyResult<Option<f64>> {
        let unit = parse_pitch_unit(unit)?;
        let interp = parse_interpolation(interpolation)?;
        Ok(self.inner.get_value_at_time(time, unit, interp))
    }

    /// Get the time of a specific frame
    fn get_time_from_frame(&self, frame: usize) -> f64 {
        self.inner.get_time_from_frame(frame)
    }

    /// Get all pitch values as a numpy array (NaN for unvoiced)
    fn values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        let values: Vec<f64> = self
            .inner
            .frames()
            .iter()
            .map(|f| {
                if f.candidates.is_empty() || f.candidates[0].frequency <= 0.0 {
                    f64::NAN
                } else {
                    f.candidates[0].frequency
                }
            })
            .collect();
        values.into_pyarray_bound(py)
    }

    /// Get all frame times as a numpy array
    fn times<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        let times: Vec<f64> = (0..self.inner.num_frames())
            .map(|i| self.inner.get_time_from_frame(i))
            .collect();
        times.into_pyarray_bound(py)
    }

    /// Per-frame strength of the Viterbi-selected candidate.
    ///
    /// Equivalent to parselmouth's ``Pitch.selected_array['strength']``:
    /// for voiced frames this is the autocorrelation strength of the winning
    /// candidate; for unvoiced frames it is the unvoiced-candidate penalty
    /// strength computed from the silence/voicing thresholds. Values are
    /// returned as-is (no NaN handling) so they match Praat bit-for-bit.
    fn strengths<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        let strengths: Vec<f64> = (0..self.inner.num_frames())
            .map(|i| self.inner.get_strength_at_frame(i).unwrap_or(0.0))
            .collect();
        strengths.into_pyarray_bound(py)
    }

    /// Get per-frame raw autocorrelation peak (range 0-1).
    ///
    /// Returns the maximum normalized autocorrelation value among voiced
    /// candidates in each frame. Higher = stronger periodicity.
    /// This is purely local (computed from one analysis window) and
    /// file-length independent — unlike Praat's voicing decision or
    /// parselmouth's selected_array['strength'], which depend on the
    /// global Viterbi path.
    fn raw_ac_strengths<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        let strengths: Vec<f64> = self
            .inner
            .frames()
            .iter()
            .map(|f| f.raw_ac_peak)
            .collect();
        strengths.into_pyarray_bound(py)
    }

    #[getter]
    fn num_frames(&self) -> usize {
        self.inner.num_frames()
    }

    #[getter]
    fn time_step(&self) -> f64 {
        self.inner.time_step()
    }

    #[getter]
    fn start_time(&self) -> f64 {
        self.inner.start_time()
    }

    #[getter]
    fn pitch_floor(&self) -> f64 {
        self.inner.pitch_floor()
    }

    #[getter]
    fn pitch_ceiling(&self) -> f64 {
        self.inner.pitch_ceiling()
    }

    /// Time domain start (Praat's xmin)
    #[getter]
    fn xmin(&self) -> f64 {
        self.inner.xmin()
    }

    /// Time domain end (Praat's xmax)
    #[getter]
    fn xmax(&self) -> f64 {
        self.inner.xmax()
    }

    /// Praat's "Get mean..." (``from_time == to_time``: whole domain).
    #[pyo3(signature = (from_time = 0.0, to_time = 0.0, unit = "hertz"))]
    fn get_mean(&self, from_time: f64, to_time: f64, unit: &str) -> PyResult<Option<f64>> {
        Ok(self.inner.get_mean(from_time, to_time, parse_pitch_unit(unit)?))
    }

    /// Praat's "Get standard deviation...".
    #[pyo3(signature = (from_time = 0.0, to_time = 0.0, unit = "hertz"))]
    fn get_standard_deviation(&self, from_time: f64, to_time: f64, unit: &str) -> PyResult<Option<f64>> {
        Ok(self.inner.get_standard_deviation(from_time, to_time, parse_pitch_unit(unit)?))
    }

    /// Praat's "Get quantile..." (``quantile`` in 0..1).
    #[pyo3(signature = (from_time = 0.0, to_time = 0.0, quantile = 0.5, unit = "hertz"))]
    fn get_quantile(&self, from_time: f64, to_time: f64, quantile: f64, unit: &str) -> PyResult<Option<f64>> {
        Ok(self.inner.get_quantile(from_time, to_time, quantile, parse_pitch_unit(unit)?))
    }

    /// Praat's "Get minimum..." (``interpolation``: "parabolic" or "none").
    #[pyo3(signature = (from_time = 0.0, to_time = 0.0, unit = "hertz", interpolation = "parabolic"))]
    fn get_minimum(&self, from_time: f64, to_time: f64, unit: &str, interpolation: &str) -> PyResult<Option<f64>> {
        Ok(self.inner.get_minimum(from_time, to_time, parse_pitch_unit(unit)?, parse_parabolic(interpolation)?))
    }

    /// Praat's "Get maximum...".
    #[pyo3(signature = (from_time = 0.0, to_time = 0.0, unit = "hertz", interpolation = "parabolic"))]
    fn get_maximum(&self, from_time: f64, to_time: f64, unit: &str, interpolation: &str) -> PyResult<Option<f64>> {
        Ok(self.inner.get_maximum(from_time, to_time, parse_pitch_unit(unit)?, parse_parabolic(interpolation)?))
    }

    /// Praat's "Get time of minimum...".
    #[pyo3(signature = (from_time = 0.0, to_time = 0.0, unit = "hertz", interpolation = "parabolic"))]
    fn get_time_of_minimum(&self, from_time: f64, to_time: f64, unit: &str, interpolation: &str) -> PyResult<Option<f64>> {
        Ok(self.inner.get_time_of_minimum(from_time, to_time, parse_pitch_unit(unit)?, parse_parabolic(interpolation)?))
    }

    /// Praat's "Get time of maximum...".
    #[pyo3(signature = (from_time = 0.0, to_time = 0.0, unit = "hertz", interpolation = "parabolic"))]
    fn get_time_of_maximum(&self, from_time: f64, to_time: f64, unit: &str, interpolation: &str) -> PyResult<Option<f64>> {
        Ok(self.inner.get_time_of_maximum(from_time, to_time, parse_pitch_unit(unit)?, parse_parabolic(interpolation)?))
    }

    /// Praat's "Count voiced frames".
    fn count_voiced_frames(&self) -> usize {
        self.inner.count_voiced_frames()
    }

    /// Mean F0 in Hz over the whole sound (Praat's "Get mean" defaults).
    fn mean(&self) -> Option<f64> {
        self.inner.mean()
    }

    /// Minimum F0 in Hz, parabolic (Praat's "Get minimum" defaults).
    fn min(&self) -> Option<f64> {
        self.inner.min()
    }

    /// Maximum F0 in Hz, parabolic (Praat's "Get maximum" defaults).
    fn max(&self) -> Option<f64> {
        self.inner.max()
    }
}

/// Python wrapper for Formant
#[pyclass(name = "Formant")]
pub struct PyFormant {
    inner: RustFormant,
}

#[pymethods]
impl PyFormant {
    /// Get formant value at a specific time
    ///
    /// Parameters
    /// ----------
    /// formant_number : int
    ///     Formant number (1 for F1, 2 for F2, etc.)
    /// time : float
    ///     Time to query
    /// unit : str
    ///     Unit: "hertz", "bark", "mel", "erb"
    /// interpolation : str
    ///     Interpolation: "nearest", "linear", "cubic"
    fn get_value_at_time(
        &self,
        formant_number: usize,
        time: f64,
        unit: &str,
        interpolation: &str,
    ) -> PyResult<Option<f64>> {
        let unit = parse_frequency_unit(unit)?;
        let interp = parse_interpolation(interpolation)?;
        Ok(self.inner.get_value_at_time(formant_number, time, unit, interp))
    }

    /// Get bandwidth at a specific time
    fn get_bandwidth_at_time(
        &self,
        formant_number: usize,
        time: f64,
        unit: &str,
        interpolation: &str,
    ) -> PyResult<Option<f64>> {
        let unit = parse_frequency_unit(unit)?;
        let interp = parse_interpolation(interpolation)?;
        Ok(self.inner.get_bandwidth_at_time(formant_number, time, unit, interp))
    }

    /// Get the time of a specific frame
    fn get_time_from_frame(&self, frame: usize) -> f64 {
        self.inner.get_time_from_frame(frame)
    }

    /// Get all frame times as a numpy array
    fn times<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        let times: Vec<f64> = (0..self.inner.num_frames())
            .map(|i| self.inner.get_time_from_frame(i))
            .collect();
        times.into_pyarray_bound(py)
    }

    /// Get all values for a specific formant as a numpy array
    fn formant_values<'py>(&self, py: Python<'py>, formant_number: usize) -> Bound<'py, PyArray1<f64>> {
        let values: Vec<f64> = (0..self.inner.num_frames())
            .map(|frame| {
                self.inner.get_value_at_frame(formant_number, frame)
                    .unwrap_or(f64::NAN)
            })
            .collect();
        values.into_pyarray_bound(py)
    }

    /// Get all bandwidths for a specific formant as a numpy array
    fn bandwidth_values<'py>(&self, py: Python<'py>, formant_number: usize) -> Bound<'py, PyArray1<f64>> {
        let values: Vec<f64> = (0..self.inner.num_frames())
            .map(|frame| {
                self.inner.get_bandwidth_at_frame(formant_number, frame)
                    .unwrap_or(f64::NAN)
            })
            .collect();
        values.into_pyarray_bound(py)
    }

    #[getter]
    fn num_frames(&self) -> usize {
        self.inner.num_frames()
    }

    #[getter]
    fn time_step(&self) -> f64 {
        self.inner.time_step()
    }

    #[getter]
    fn start_time(&self) -> f64 {
        self.inner.start_time()
    }

    #[getter]
    fn max_num_formants(&self) -> usize {
        self.inner.max_num_formants()
    }

    /// Time domain start (Praat's xmin)
    #[getter]
    fn xmin(&self) -> f64 {
        self.inner.xmin()
    }

    /// Time domain end (Praat's xmax)
    #[getter]
    fn xmax(&self) -> f64 {
        self.inner.xmax()
    }

    /// Praat's "Get mean..." for formant ``formant_number``.
    #[pyo3(signature = (formant_number, from_time = 0.0, to_time = 0.0, unit = "hertz"))]
    fn get_mean(&self, formant_number: usize, from_time: f64, to_time: f64, unit: &str) -> PyResult<Option<f64>> {
        Ok(self.inner.get_mean(formant_number, from_time, to_time, parse_frequency_unit(unit)?))
    }

    /// Praat's "Get standard deviation...".
    #[pyo3(signature = (formant_number, from_time = 0.0, to_time = 0.0, unit = "hertz"))]
    fn get_standard_deviation(&self, formant_number: usize, from_time: f64, to_time: f64, unit: &str) -> PyResult<Option<f64>> {
        Ok(self.inner.get_standard_deviation(formant_number, from_time, to_time, parse_frequency_unit(unit)?))
    }

    /// Praat's "Get quantile...".
    #[pyo3(signature = (formant_number, from_time = 0.0, to_time = 0.0, quantile = 0.5, unit = "hertz"))]
    fn get_quantile(&self, formant_number: usize, from_time: f64, to_time: f64, quantile: f64, unit: &str) -> PyResult<Option<f64>> {
        Ok(self.inner.get_quantile(formant_number, from_time, to_time, quantile, parse_frequency_unit(unit)?))
    }

    /// Praat's "Get quantile of bandwidth...".
    #[pyo3(signature = (formant_number, from_time = 0.0, to_time = 0.0, quantile = 0.5, unit = "hertz"))]
    fn get_quantile_of_bandwidth(&self, formant_number: usize, from_time: f64, to_time: f64, quantile: f64, unit: &str) -> PyResult<Option<f64>> {
        Ok(self.inner.get_quantile_of_bandwidth(formant_number, from_time, to_time, quantile, parse_frequency_unit(unit)?))
    }

    /// Praat's "Get minimum..." (``interpolation``: "parabolic" or "none").
    #[pyo3(signature = (formant_number, from_time = 0.0, to_time = 0.0, unit = "hertz", interpolation = "parabolic"))]
    fn get_minimum(&self, formant_number: usize, from_time: f64, to_time: f64, unit: &str, interpolation: &str) -> PyResult<Option<f64>> {
        Ok(self.inner.get_minimum(formant_number, from_time, to_time, parse_frequency_unit(unit)?, parse_parabolic(interpolation)?))
    }

    /// Praat's "Get maximum...".
    #[pyo3(signature = (formant_number, from_time = 0.0, to_time = 0.0, unit = "hertz", interpolation = "parabolic"))]
    fn get_maximum(&self, formant_number: usize, from_time: f64, to_time: f64, unit: &str, interpolation: &str) -> PyResult<Option<f64>> {
        Ok(self.inner.get_maximum(formant_number, from_time, to_time, parse_frequency_unit(unit)?, parse_parabolic(interpolation)?))
    }

    /// Praat's "Get time of minimum...".
    #[pyo3(signature = (formant_number, from_time = 0.0, to_time = 0.0, unit = "hertz", interpolation = "parabolic"))]
    fn get_time_of_minimum(&self, formant_number: usize, from_time: f64, to_time: f64, unit: &str, interpolation: &str) -> PyResult<Option<f64>> {
        Ok(self.inner.get_time_of_minimum(formant_number, from_time, to_time, parse_frequency_unit(unit)?, parse_parabolic(interpolation)?))
    }

    /// Praat's "Get time of maximum...".
    #[pyo3(signature = (formant_number, from_time = 0.0, to_time = 0.0, unit = "hertz", interpolation = "parabolic"))]
    fn get_time_of_maximum(&self, formant_number: usize, from_time: f64, to_time: f64, unit: &str, interpolation: &str) -> PyResult<Option<f64>> {
        Ok(self.inner.get_time_of_maximum(formant_number, from_time, to_time, parse_frequency_unit(unit)?, parse_parabolic(interpolation)?))
    }
}

/// Python wrapper for FormantPath (multi-ceiling Burg analysis with Viterbi).
///
/// Mirrors Praat's FormantPath. Produced by :meth:`Sound.to_formant_path_burg`.
///
/// References
/// ----------
/// Boersma, P. & Weenink, D. *Praat: doing phonetics by computer.*
/// Weenink, D. *FormantPath* (Praat: LPC/FormantPath.cpp, GPL-3).
/// Jadoul, Y., Thompson, B., & de Boer, B. (2018). Introducing Parselmouth.
/// *Journal of Phonetics, 71*, 1–15.
#[pyclass(name = "FormantPath")]
pub struct PyFormantPath {
    inner: RustFormantPath,
}

#[pymethods]
impl PyFormantPath {
    /// Number of candidate formant analyses (= ``2 * number_of_steps_up_down + 1``).
    #[getter]
    fn num_candidates(&self) -> usize {
        self.inner.num_candidates()
    }

    /// Ceiling frequencies in Hz, in ascending order.
    fn ceilings<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.ceilings().to_vec().into_pyarray_bound(py)
    }

    /// Access one candidate Formant by 0-based index.
    fn candidate(&self, index: usize) -> PyResult<PyFormant> {
        if index >= self.inner.num_candidates() {
            return Err(PyValueError::new_err(format!(
                "candidate index {} out of range (num_candidates={})",
                index, self.inner.num_candidates()
            )));
        }
        Ok(PyFormant {
            inner: self.inner.candidate(index).clone(),
        })
    }

    /// Current per-frame selected candidate (0-based) as a numpy int64 array.
    fn path<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i64>> {
        let v: Vec<i64> = self.inner.path().iter().map(|&x| x as i64).collect();
        v.into_pyarray_bound(py)
    }

    /// Force every frame overlapping ``[t_min, t_max]`` to select ``candidate`` (0-based).
    fn set_path(&mut self, t_min: f64, t_max: f64, candidate: usize) -> PyResult<()> {
        if candidate >= self.inner.num_candidates() {
            return Err(PyValueError::new_err("candidate index out of range"));
        }
        self.inner.set_path(t_min, t_max, candidate);
        Ok(())
    }

    /// Run Viterbi-optimal path selection. Mirrors Praat's ``Path finder``.
    ///
    /// Parameters
    /// ----------
    /// q_weight, frequency_change_weight, stress_weight, ceiling_change_weight : float
    ///     Cost weights (Praat defaults 1.0; some combinations with high
    ///     weights require a long enough ``path_window_length``).
    /// intensity_modulation_step_size : float
    ///     Sigmoid half-width in dB for intensity weighting. Praat default 5.0.
    /// path_window_length : float
    ///     Stress-computation window length in seconds. Praat default 0.035.
    /// parameters : list[int]
    ///     Number of Legendre coefficients per formant track. Praat default
    ///     ``[3, 3, 3, 3]``. Use an empty list to skip stress.
    /// power : float
    ///     Stress formula exponent. Praat default 1.25.
    ///
    /// Keyword-only corrections (both default ``False`` = exactly Praat):
    ///
    /// minimum_final_cost : bool
    ///     End the path at the cheapest final candidate (Praat ends it at the
    ///     most expensive one).
    /// single_static_cost : bool
    ///     Count the stress and Q terms once per frame, intensity-weighted
    ///     (Praat adds them a second, unweighted time from frame 2 on).
    ///
    /// To exclude F4 from the path search, pass ``parameters=[3, 3, 3]``.
    #[pyo3(signature = (q_weight, frequency_change_weight, stress_weight, ceiling_change_weight, intensity_modulation_step_size, path_window_length, parameters, power, *, minimum_final_cost = false, single_static_cost = false))]
    fn path_finder(
        &mut self,
        py: Python<'_>,
        q_weight: f64,
        frequency_change_weight: f64,
        stress_weight: f64,
        ceiling_change_weight: f64,
        intensity_modulation_step_size: f64,
        path_window_length: f64,
        parameters: Vec<i64>,
        power: f64,
        minimum_final_cost: bool,
        single_static_cost: bool,
    ) {
        let corrections = ::praatfan_core::PathFinderCorrections { minimum_final_cost, single_static_cost };
        py.allow_threads(|| {
            self.inner.path_finder_with_corrections(
                q_weight,
                frequency_change_weight,
                stress_weight,
                ceiling_change_weight,
                intensity_modulation_step_size,
                path_window_length,
                &parameters,
                power,
                corrections,
            );
        });
    }

    /// Build a Formant by selecting, at each frame, the formants from the
    /// candidate currently indicated by the path.
    fn extract_formant(&self) -> PyFormant {
        PyFormant {
            inner: self.inner.extract_formant(),
        }
    }

    /// Stress of one candidate over ``[t_min, t_max]``.
    ///
    /// ``from_formant`` / ``to_formant`` are 1-based formant track ranges; use
    /// ``0, 0`` for the auto-range over all tracks in ``parameters``.
    #[pyo3(signature = (t_min, t_max, from_formant, to_formant, parameters, power, candidate))]
    fn get_stress_of_candidate(
        &self,
        t_min: f64,
        t_max: f64,
        from_formant: usize,
        to_formant: usize,
        parameters: Vec<i64>,
        power: f64,
        candidate: usize,
    ) -> PyResult<f64> {
        if candidate >= self.inner.num_candidates() {
            return Err(PyValueError::new_err("candidate index out of range"));
        }
        Ok(self.inner.get_stress_of_candidate(
            t_min, t_max, from_formant, to_formant, &parameters, power, candidate,
        ))
    }

    /// Stress for every candidate over ``[t_min, t_max]``.
    #[pyo3(signature = (t_min, t_max, from_formant, to_formant, parameters, power))]
    fn get_stress_of_candidates<'py>(
        &self,
        py: Python<'py>,
        t_min: f64,
        t_max: f64,
        from_formant: usize,
        to_formant: usize,
        parameters: Vec<i64>,
        power: f64,
    ) -> Bound<'py, PyArray1<f64>> {
        let v = self.inner.get_stress_of_candidates(
            t_min, t_max, from_formant, to_formant, &parameters, power,
        );
        v.into_pyarray_bound(py)
    }

    #[getter]
    fn num_frames(&self) -> usize {
        self.inner.num_frames()
    }

    #[getter]
    fn time_step(&self) -> f64 {
        self.inner.time_step()
    }

    #[getter]
    fn start_time(&self) -> f64 {
        self.inner.start_time()
    }
}

/// Python wrapper for Intensity
#[pyclass(name = "Intensity")]
pub struct PyIntensity {
    inner: RustIntensity,
}

#[pymethods]
impl PyIntensity {
    /// Get intensity value at a specific time
    fn get_value_at_time(&self, time: f64, interpolation: &str) -> PyResult<Option<f64>> {
        let interp = parse_interpolation(interpolation)?;
        Ok(self.inner.get_value_at_time(time, interp))
    }

    /// Get all intensity values as a numpy array
    fn values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.values().to_vec().into_pyarray_bound(py)
    }

    /// Get all frame times as a numpy array
    fn times<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        let times: Vec<f64> = (0..self.inner.num_frames())
            .map(|i| self.inner.get_time_from_frame(i))
            .collect();
        times.into_pyarray_bound(py)
    }

    #[getter]
    fn num_frames(&self) -> usize {
        self.inner.num_frames()
    }

    #[getter]
    fn time_step(&self) -> f64 {
        self.inner.time_step()
    }

    #[getter]
    fn start_time(&self) -> f64 {
        self.inner.start_time()
    }

    /// Minimum over the whole domain, parabolic (Praat's "Get minimum" defaults)
    fn min(&self) -> Option<f64> {
        self.inner.min()
    }

    /// Maximum over the whole domain, parabolic (Praat's "Get maximum" defaults)
    fn max(&self) -> Option<f64> {
        self.inner.max()
    }

    /// Energy-averaged mean over the whole domain (Praat's "Get mean" defaults)
    fn mean(&self) -> Option<f64> {
        self.inner.mean()
    }

    /// Praat's "Get mean..." (``averaging``: energy (default), sones, dB;
    /// ``from_time == to_time``: whole domain).
    #[pyo3(signature = (from_time = 0.0, to_time = 0.0, averaging = "energy"))]
    fn get_average(&self, from_time: f64, to_time: f64, averaging: &str) -> PyResult<Option<f64>> {
        let method = match averaging.to_lowercase().as_str() {
            "energy" => IntensityAveraging::Energy,
            "sones" => IntensityAveraging::Sones,
            "db" => IntensityAveraging::Db,
            _ => return Err(PyValueError::new_err(format!(
                "Unknown averaging: '{}'. Valid options: energy, sones, dB", averaging))),
        };
        Ok(self.inner.get_average(from_time, to_time, method))
    }

    /// Praat's "Get minimum..." (``from_time == to_time``: whole domain;
    /// ``interpolation``: none, parabolic (default), cubic, sinc70, sinc700).
    #[pyo3(signature = (from_time = 0.0, to_time = 0.0, interpolation = "parabolic"))]
    fn get_minimum(&self, from_time: f64, to_time: f64, interpolation: &str) -> PyResult<Option<f64>> {
        Ok(self.inner.get_minimum(from_time, to_time, parse_peak_interpolation(interpolation)?))
    }

    /// Praat's "Get maximum...".
    #[pyo3(signature = (from_time = 0.0, to_time = 0.0, interpolation = "parabolic"))]
    fn get_maximum(&self, from_time: f64, to_time: f64, interpolation: &str) -> PyResult<Option<f64>> {
        Ok(self.inner.get_maximum(from_time, to_time, parse_peak_interpolation(interpolation)?))
    }

    /// Praat's "Get time of minimum...".
    #[pyo3(signature = (from_time = 0.0, to_time = 0.0, interpolation = "parabolic"))]
    fn get_time_of_minimum(&self, from_time: f64, to_time: f64, interpolation: &str) -> PyResult<Option<f64>> {
        Ok(self.inner.get_time_of_minimum(from_time, to_time, parse_peak_interpolation(interpolation)?))
    }

    /// Praat's "Get time of maximum...".
    #[pyo3(signature = (from_time = 0.0, to_time = 0.0, interpolation = "parabolic"))]
    fn get_time_of_maximum(&self, from_time: f64, to_time: f64, interpolation: &str) -> PyResult<Option<f64>> {
        Ok(self.inner.get_time_of_maximum(from_time, to_time, parse_peak_interpolation(interpolation)?))
    }

    /// Time domain start (Praat's xmin)
    #[getter]
    fn xmin(&self) -> f64 {
        self.inner.xmin()
    }

    /// Time domain end (Praat's xmax)
    #[getter]
    fn xmax(&self) -> f64 {
        self.inner.xmax()
    }
}

/// Python wrapper for Spectrum
#[pyclass(name = "Spectrum")]
pub struct PySpectrum {
    inner: RustSpectrum,
}

#[pymethods]
impl PySpectrum {
    /// Get band energy between two frequencies
    fn get_band_energy(&self, freq_min: f64, freq_max: f64) -> f64 {
        self.inner.get_band_energy(freq_min, freq_max)
    }

    /// Get spectral center of gravity
    fn get_center_of_gravity(&self, power: f64) -> f64 {
        self.inner.get_center_of_gravity(power)
    }

    /// Get spectral standard deviation
    fn get_standard_deviation(&self, power: f64) -> f64 {
        self.inner.get_standard_deviation(power)
    }

    /// Get spectral skewness
    fn get_skewness(&self, power: f64) -> f64 {
        self.inner.get_skewness(power)
    }

    /// Get spectral kurtosis
    fn get_kurtosis(&self, power: f64) -> f64 {
        self.inner.get_kurtosis(power)
    }

    /// Get total energy
    fn get_total_energy(&self) -> f64 {
        self.inner.get_total_energy()
    }

    #[getter]
    fn num_bins(&self) -> usize {
        self.inner.num_bins()
    }

    #[getter]
    fn df(&self) -> f64 {
        self.inner.df()
    }

    #[getter]
    fn max_frequency(&self) -> f64 {
        self.inner.max_frequency()
    }
}

/// Python wrapper for Spectrogram
#[pyclass(name = "Spectrogram")]
pub struct PySpectrogram {
    inner: RustSpectrogram,
}

#[pymethods]
impl PySpectrogram {
    /// Get the spectrogram data as a 2D numpy array [freq, time]
    fn values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        // values() returns &Vec<Vec<f64>> where inner[freq_bin][time_frame]
        let inner_data = self.inner.values();
        let n_freqs = inner_data.len();
        let n_times = if n_freqs > 0 { inner_data[0].len() } else { 0 };

        // Flatten to row-major order [freq_0, time_0..n], [freq_1, time_0..n], ...
        let mut data = Vec::with_capacity(n_freqs * n_times);
        for freq_row in inner_data {
            data.extend_from_slice(freq_row);
        }

        // Create 2D array using from_vec2_bound
        let nested: Vec<Vec<f64>> = inner_data.clone();
        PyArray2::from_vec2_bound(py, &nested).expect("Failed to create 2D array")
    }

    #[getter]
    fn num_frames(&self) -> usize {
        self.inner.num_frames()
    }

    #[getter]
    fn num_freq_bins(&self) -> usize {
        self.inner.num_freq_bins()
    }

    #[getter]
    fn time_step(&self) -> f64 {
        self.inner.time_step()
    }

    #[getter]
    fn freq_step(&self) -> f64 {
        self.inner.freq_step()
    }

    #[getter]
    fn start_time(&self) -> f64 {
        self.inner.start_time()
    }

    #[getter]
    fn freq_min(&self) -> f64 {
        self.inner.freq_min()
    }

    #[getter]
    fn freq_max(&self) -> f64 {
        self.inner.freq_max()
    }

    fn get_time_from_frame(&self, frame: usize) -> f64 {
        self.inner.get_time_from_frame(frame)
    }

    fn get_frequency_from_bin(&self, bin: usize) -> f64 {
        self.inner.get_frequency_from_bin(bin)
    }
}

/// Python wrapper for Harmonicity
#[pyclass(name = "Harmonicity")]
pub struct PyHarmonicity {
    inner: RustHarmonicity,
}

#[pymethods]
impl PyHarmonicity {
    /// Get HNR value at a specific time
    fn get_value_at_time(&self, time: f64, interpolation: &str) -> PyResult<Option<f64>> {
        let interp = parse_interpolation(interpolation)?;
        Ok(self.inner.get_value_at_time(time, interp))
    }

    /// Get all HNR values as a numpy array
    fn values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.values().to_vec().into_pyarray_bound(py)
    }

    /// Get all frame times as a numpy array
    fn times<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        let times: Vec<f64> = (0..self.inner.num_frames())
            .map(|i| self.inner.get_time_from_frame(i))
            .collect();
        times.into_pyarray_bound(py)
    }

    #[getter]
    fn num_frames(&self) -> usize {
        self.inner.num_frames()
    }

    #[getter]
    fn time_step(&self) -> f64 {
        self.inner.time_step()
    }

    #[getter]
    fn start_time(&self) -> f64 {
        self.inner.start_time()
    }

    /// Minimum over the whole domain, parabolic; -200 frames take part
    /// (Praat's "Get minimum" defaults)
    fn min(&self) -> Option<f64> {
        self.inner.min()
    }

    /// Maximum over the whole domain, parabolic (Praat's "Get maximum" defaults)
    fn max(&self) -> Option<f64> {
        self.inner.max()
    }

    /// Mean of the sounding (not -200) frames (Praat's "Get mean")
    fn mean(&self) -> Option<f64> {
        self.inner.mean()
    }

    /// Praat's "Get mean..." over [from_time, to_time] (sounding frames).
    #[pyo3(signature = (from_time = 0.0, to_time = 0.0))]
    fn get_mean(&self, from_time: f64, to_time: f64) -> Option<f64> {
        self.inner.get_mean(from_time, to_time)
    }

    /// Praat's "Get standard deviation..." (sounding frames).
    #[pyo3(signature = (from_time = 0.0, to_time = 0.0))]
    fn get_standard_deviation(&self, from_time: f64, to_time: f64) -> Option<f64> {
        self.inner.get_standard_deviation(from_time, to_time)
    }

    /// Praat's "Get minimum..." (``from_time == to_time``: whole domain;
    /// ``interpolation``: none, parabolic (default), cubic, sinc70, sinc700).
    #[pyo3(signature = (from_time = 0.0, to_time = 0.0, interpolation = "parabolic"))]
    fn get_minimum(&self, from_time: f64, to_time: f64, interpolation: &str) -> PyResult<Option<f64>> {
        Ok(self.inner.get_minimum(from_time, to_time, parse_peak_interpolation(interpolation)?))
    }

    /// Praat's "Get maximum...".
    #[pyo3(signature = (from_time = 0.0, to_time = 0.0, interpolation = "parabolic"))]
    fn get_maximum(&self, from_time: f64, to_time: f64, interpolation: &str) -> PyResult<Option<f64>> {
        Ok(self.inner.get_maximum(from_time, to_time, parse_peak_interpolation(interpolation)?))
    }

    /// Praat's "Get time of minimum...".
    #[pyo3(signature = (from_time = 0.0, to_time = 0.0, interpolation = "parabolic"))]
    fn get_time_of_minimum(&self, from_time: f64, to_time: f64, interpolation: &str) -> PyResult<Option<f64>> {
        Ok(self.inner.get_time_of_minimum(from_time, to_time, parse_peak_interpolation(interpolation)?))
    }

    /// Praat's "Get time of maximum...".
    #[pyo3(signature = (from_time = 0.0, to_time = 0.0, interpolation = "parabolic"))]
    fn get_time_of_maximum(&self, from_time: f64, to_time: f64, interpolation: &str) -> PyResult<Option<f64>> {
        Ok(self.inner.get_time_of_maximum(from_time, to_time, parse_peak_interpolation(interpolation)?))
    }

    /// Time domain start (Praat's xmin)
    #[getter]
    fn xmin(&self) -> f64 {
        self.inner.xmin()
    }

    /// Time domain end (Praat's xmax)
    #[getter]
    fn xmax(&self) -> f64 {
        self.inner.xmax()
    }
}

// Helper functions for parsing string arguments

/// Praat's Pitch/Formant extremum queries take "None" or "Parabolic".
fn parse_parabolic(s: &str) -> PyResult<bool> {
    match s.to_lowercase().as_str() {
        "parabolic" => Ok(true),
        "none" => Ok(false),
        _ => Err(PyValueError::new_err(format!(
            "Unknown interpolation: '{}'. Valid options: parabolic, none", s))),
    }
}

fn parse_peak_interpolation(s: &str) -> PyResult<PeakInterpolation> {
    match s.to_lowercase().as_str() {
        "none" => Ok(PeakInterpolation::None),
        "parabolic" => Ok(PeakInterpolation::Parabolic),
        "cubic" => Ok(PeakInterpolation::Cubic),
        "sinc70" => Ok(PeakInterpolation::Sinc70),
        "sinc700" => Ok(PeakInterpolation::Sinc700),
        _ => Err(PyValueError::new_err(format!(
            "Unknown interpolation: '{}'. Valid options: none, parabolic, cubic, sinc70, sinc700",
            s
        ))),
    }
}

fn parse_window_shape(s: &str) -> PyResult<WindowShape> {
    match s.to_lowercase().as_str() {
        "rectangular" | "rect" | "square" => Ok(WindowShape::Rectangular),
        "triangular" | "tri" | "bartlett" => Ok(WindowShape::Triangular),
        "parabolic" | "para" | "welch" => Ok(WindowShape::Parabolic),
        "hanning" | "hann" => Ok(WindowShape::Hanning),
        "hamming" => Ok(WindowShape::Hamming),
        "gaussian" | "gauss" => Ok(WindowShape::Gaussian),
        "kaiser" => Ok(WindowShape::Kaiser),
        _ => Err(PyValueError::new_err(format!(
            "Unknown window shape: '{}'. Valid options: rectangular, triangular, parabolic, hanning, hamming, gaussian, kaiser",
            s
        ))),
    }
}

fn parse_interpolation(s: &str) -> PyResult<Interpolation> {
    match s.to_lowercase().as_str() {
        "nearest" | "none" => Ok(Interpolation::Nearest),
        "linear" => Ok(Interpolation::Linear),
        "cubic" => Ok(Interpolation::Cubic),
        "sinc70" => Ok(Interpolation::Sinc70),
        "sinc700" => Ok(Interpolation::Sinc700),
        _ => Err(PyValueError::new_err(format!(
            "Unknown interpolation: '{}'. Valid options: nearest, linear, cubic, sinc70, sinc700",
            s
        ))),
    }
}

fn parse_pitch_unit(s: &str) -> PyResult<PitchUnit> {
    match s.to_lowercase().as_str() {
        "hertz" | "hz" => Ok(PitchUnit::Hertz),
        "mel" => Ok(PitchUnit::Mel),
        "semitones" | "st" => Ok(PitchUnit::Semitones),
        "semitones_re_100hz" | "st100" => Ok(PitchUnit::SemitonesRe100Hz),
        "semitones_re_200hz" | "st200" => Ok(PitchUnit::SemitonesRe200Hz),
        "semitones_re_440hz" | "st440" => Ok(PitchUnit::SemitonesRe440Hz),
        "erb" => Ok(PitchUnit::Erb),
        _ => Err(PyValueError::new_err(format!(
            "Unknown pitch unit: '{}'. Valid options: hertz, mel, erb, semitones (re 1 Hz), semitones_re_100hz, semitones_re_200hz, semitones_re_440hz",
            s
        ))),
    }
}

fn parse_frequency_unit(s: &str) -> PyResult<FrequencyUnit> {
    match s.to_lowercase().as_str() {
        "hertz" | "hz" => Ok(FrequencyUnit::Hertz),
        "bark" => Ok(FrequencyUnit::Bark),
        "mel" => Ok(FrequencyUnit::Mel),
        "erb" => Ok(FrequencyUnit::Erb),
        _ => Err(PyValueError::new_err(format!(
            "Unknown frequency unit: '{}'. Valid options: hertz, bark, mel, erb",
            s
        ))),
    }
}

/// praatfan_gpl - Praat-compatible acoustic analysis in Python
///
/// This module provides exact reimplementations of Praat's acoustic analysis
/// algorithms, designed to produce bit-accurate output matching Praat/parselmouth.
///
/// Result of :func:`estimate_speech_reference`.
#[pyclass(name = "SpeechReference", frozen)]
pub struct PySpeechReference {
    inner: RustSpeechReference,
}

#[pymethods]
impl PySpeechReference {
    /// Per-frame "this looks like speech" flags (hop grid), bool array.
    #[getter]
    fn speech_mask<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<bool>> {
        self.inner.speech_mask.to_vec().into_pyarray_bound(py)
    }

    /// Frame centers in seconds, float64 array.
    #[getter]
    fn frame_times<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.frame_times.to_vec().into_pyarray_bound(py)
    }

    /// Median per-frame mean over speech frames (DC reference).
    #[getter]
    fn mean(&self) -> f64 {
        self.inner.mean
    }

    /// Median per-frame RMS over speech frames (the z-norm scale; never <= 0).
    #[getter]
    fn std(&self) -> f64 {
        self.inner.std
    }

    /// Typical-speech peak: a percentile of per-frame peak |x| over speech
    /// frames. The Praat-``global_peak`` replacement for the ``*_referenced``
    /// analysis methods.
    #[getter]
    fn reference_peak(&self) -> f64 {
        self.inner.reference_peak
    }

    /// Fraction of frames in the speech mask.
    #[getter]
    fn speech_fraction(&self) -> f64 {
        self.inner.speech_fraction
    }

    fn __repr__(&self) -> String {
        format!(
            "SpeechReference(reference_peak={}, std={}, mean={}, frames={}, speech_fraction={:.3})",
            self.inner.reference_peak,
            self.inner.std,
            self.inner.mean,
            self.inner.speech_mask.len(),
            self.inner.speech_fraction
        )
    }
}

/// Estimate speech-referenced norming standards for a signal.
///
/// Frames the signal, marks frames whose level is within ``speech_floor_db``
/// of the 95th-percentile frame level as speech, and derives **frame-level**
/// robust standards over those frames: ``std`` (median per-frame RMS), ``mean``
/// (median per-frame mean), and ``reference_peak`` (``reference_percentile``-ile of
/// per-frame peak |x| — a typical-speech peak). Frame-level statistics, unlike
/// sample-level moments, are not dominated by a short loud burst.
///
/// Pass ``reference_peak`` to the ``*_referenced`` analysis methods (here or in
/// any other praatfan-family package — the estimator definition is shared) to
/// make voicing decisions robust to loud one-off events in long recordings.
///
/// Parameters
/// ----------
/// samples : numpy.ndarray
///     Mono audio samples (float64).
/// sample_rate : float
///     Sample rate in Hz.
/// frame_s : float, keyword-only
///     Analysis frame length in seconds (default 0.05).
/// hop_s : float, keyword-only
///     Hop between frames in seconds (default 0.01).
/// speech_floor_db : float, keyword-only
///     Speech-mask floor below the 95th-percentile frame level (default 30.0).
/// reference_percentile : float, keyword-only
///     Percentile (across frames) of per-frame peak |x| over speech frames
///     (default 75.0). The contamination cliff is ``(100 - p)%`` of
///     speech-masked time; p=75 → 25%. Raise toward 90–95 for a "loud-speech
///     peak" closer to Praat's original global-peak semantics.
///
/// Returns
/// -------
/// SpeechReference
///     With ``speech_mask``, ``frame_times``, ``mean``, ``std``,
///     ``reference_peak``, and ``speech_fraction``.
#[pyfunction]
#[pyo3(signature = (samples, sample_rate, *, frame_s=0.05, hop_s=0.01, speech_floor_db=30.0, reference_percentile=75.0))]
fn estimate_speech_reference(
    py: Python<'_>,
    samples: PyReadonlyArray1<f64>,
    sample_rate: f64,
    frame_s: f64,
    hop_s: f64,
    speech_floor_db: f64,
    reference_percentile: f64,
) -> PyResult<PySpeechReference> {
    let samples = samples.as_slice()?.to_vec();
    let inner = py.allow_threads(|| {
        ::praatfan_core::estimate_speech_reference(
            &samples,
            sample_rate,
            frame_s,
            hop_s,
            speech_floor_db,
            reference_percentile,
        )
    });
    Ok(PySpeechReference { inner })
}

/// Main classes:
/// - Sound: Audio data with loading, filtering, and analysis methods
/// - Pitch: F0 contour from autocorrelation analysis
/// - Formant: LPC-based formant tracks (F1-F4 + bandwidths)
/// - Intensity: RMS energy contour in dB
/// - Spectrum: Single-frame FFT magnitude spectrum
/// - Spectrogram: Time-frequency representation
/// - Harmonicity: HNR (harmonics-to-noise ratio) contour

// ---------------------------------------------------------------------------
// PointProcess, jitter, shimmer, voice report
// ---------------------------------------------------------------------------

/// Glottal pulses (Praat's PointProcess), with jitter and shimmer queries.
///
/// Period arguments follow Praat's dialogs: ``period_floor`` (s, default
/// 0.0001), ``period_ceiling`` (s, default 0.02), ``max_period_factor``
/// (default 1.3), ``max_amplitude_factor`` (shimmer, default 1.6);
/// ``from_time == to_time`` means the whole pulse train.
#[pyclass(name = "PointProcess")]
pub struct PyPointProcess {
    inner: ::praatfan_core::PointProcess,
}

fn shimmer_dict<'py>(py: Python<'py>, sh: &::praatfan_core::Shimmer) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
    let d = pyo3::types::PyDict::new_bound(py);
    d.set_item("local", sh.local)?;
    d.set_item("local_db", sh.local_db)?;
    d.set_item("apq3", sh.apq3)?;
    d.set_item("apq5", sh.apq5)?;
    d.set_item("apq11", sh.apq11)?;
    d.set_item("dda", sh.dda)?;
    Ok(d)
}

#[pymethods]
impl PyPointProcess {
    /// Build from pulse times on the domain [xmin, xmax].
    #[new]
    fn new(times: Vec<f64>, xmin: f64, xmax: f64) -> Self {
        Self { inner: ::praatfan_core::PointProcess::from_times(xmin, xmax, &times) }
    }

    /// Pulse times (s) as a numpy array
    fn times<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.times().to_vec().into_pyarray_bound(py)
    }

    #[getter]
    fn num_points(&self) -> usize {
        self.inner.num_points()
    }

    #[getter]
    fn xmin(&self) -> f64 {
        self.inner.xmin()
    }

    #[getter]
    fn xmax(&self) -> f64 {
        self.inner.xmax()
    }

    /// Praat's "Get number of periods...".
    #[pyo3(signature = (from_time = 0.0, to_time = 0.0, period_floor = 0.0001, period_ceiling = 0.02, max_period_factor = 1.3))]
    fn get_number_of_periods(&self, from_time: f64, to_time: f64, period_floor: f64, period_ceiling: f64, max_period_factor: f64) -> usize {
        self.inner.get_number_of_periods(from_time, to_time, period_floor, period_ceiling, max_period_factor)
    }

    /// Praat's "Get mean period...".
    #[pyo3(signature = (from_time = 0.0, to_time = 0.0, period_floor = 0.0001, period_ceiling = 0.02, max_period_factor = 1.3))]
    fn get_mean_period(&self, from_time: f64, to_time: f64, period_floor: f64, period_ceiling: f64, max_period_factor: f64) -> Option<f64> {
        self.inner.get_mean_period(from_time, to_time, period_floor, period_ceiling, max_period_factor)
    }

    /// Praat's "Get stdev period...".
    #[pyo3(signature = (from_time = 0.0, to_time = 0.0, period_floor = 0.0001, period_ceiling = 0.02, max_period_factor = 1.3))]
    fn get_stdev_period(&self, from_time: f64, to_time: f64, period_floor: f64, period_ceiling: f64, max_period_factor: f64) -> Option<f64> {
        self.inner.get_stdev_period(from_time, to_time, period_floor, period_ceiling, max_period_factor)
    }

    /// Praat's "Get jitter (local)..." (a fraction; Praat prints it as %).
    #[pyo3(signature = (from_time = 0.0, to_time = 0.0, period_floor = 0.0001, period_ceiling = 0.02, max_period_factor = 1.3))]
    fn get_jitter_local(&self, from_time: f64, to_time: f64, period_floor: f64, period_ceiling: f64, max_period_factor: f64) -> Option<f64> {
        self.inner.get_jitter_local(from_time, to_time, period_floor, period_ceiling, max_period_factor)
    }

    /// Praat's "Get jitter (local, absolute)..." (seconds).
    #[pyo3(signature = (from_time = 0.0, to_time = 0.0, period_floor = 0.0001, period_ceiling = 0.02, max_period_factor = 1.3))]
    fn get_jitter_local_absolute(&self, from_time: f64, to_time: f64, period_floor: f64, period_ceiling: f64, max_period_factor: f64) -> Option<f64> {
        self.inner.get_jitter_local_absolute(from_time, to_time, period_floor, period_ceiling, max_period_factor)
    }

    /// Praat's "Get jitter (rap)...".
    #[pyo3(signature = (from_time = 0.0, to_time = 0.0, period_floor = 0.0001, period_ceiling = 0.02, max_period_factor = 1.3))]
    fn get_jitter_rap(&self, from_time: f64, to_time: f64, period_floor: f64, period_ceiling: f64, max_period_factor: f64) -> Option<f64> {
        self.inner.get_jitter_rap(from_time, to_time, period_floor, period_ceiling, max_period_factor)
    }

    /// Praat's "Get jitter (ppq5)...".
    #[pyo3(signature = (from_time = 0.0, to_time = 0.0, period_floor = 0.0001, period_ceiling = 0.02, max_period_factor = 1.3))]
    fn get_jitter_ppq5(&self, from_time: f64, to_time: f64, period_floor: f64, period_ceiling: f64, max_period_factor: f64) -> Option<f64> {
        self.inner.get_jitter_ppq5(from_time, to_time, period_floor, period_ceiling, max_period_factor)
    }

    /// Praat's "Get jitter (ddp)...".
    #[pyo3(signature = (from_time = 0.0, to_time = 0.0, period_floor = 0.0001, period_ceiling = 0.02, max_period_factor = 1.3))]
    fn get_jitter_ddp(&self, from_time: f64, to_time: f64, period_floor: f64, period_ceiling: f64, max_period_factor: f64) -> Option<f64> {
        self.inner.get_jitter_ddp(from_time, to_time, period_floor, period_ceiling, max_period_factor)
    }

    /// All six of Praat's shimmer measures (Sound & PointProcess "Get shimmer
    /// (...)"): dict with keys local, local_db, apq3, apq5, apq11, dda.
    #[pyo3(signature = (sound, from_time = 0.0, to_time = 0.0, period_floor = 0.0001, period_ceiling = 0.02, max_period_factor = 1.3, max_amplitude_factor = 1.6))]
    fn get_shimmer<'py>(&self, py: Python<'py>, sound: &PySound, from_time: f64, to_time: f64, period_floor: f64, period_ceiling: f64, max_period_factor: f64, max_amplitude_factor: f64) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        let sh = self.inner.get_shimmer(&sound.inner, from_time, to_time, period_floor, period_ceiling, max_period_factor, max_amplitude_factor);
        shimmer_dict(py, &sh)
    }

    /// Praat's "Get shimmer (local)..." (a fraction).
    #[pyo3(signature = (sound, from_time = 0.0, to_time = 0.0, period_floor = 0.0001, period_ceiling = 0.02, max_period_factor = 1.3, max_amplitude_factor = 1.6))]
    fn get_shimmer_local(&self, sound: &PySound, from_time: f64, to_time: f64, period_floor: f64, period_ceiling: f64, max_period_factor: f64, max_amplitude_factor: f64) -> Option<f64> {
        self.inner.get_shimmer(&sound.inner, from_time, to_time, period_floor, period_ceiling, max_period_factor, max_amplitude_factor).local
    }

    /// Praat's "Get shimmer (local_dB)..." (dB).
    #[pyo3(signature = (sound, from_time = 0.0, to_time = 0.0, period_floor = 0.0001, period_ceiling = 0.02, max_period_factor = 1.3, max_amplitude_factor = 1.6))]
    fn get_shimmer_local_db(&self, sound: &PySound, from_time: f64, to_time: f64, period_floor: f64, period_ceiling: f64, max_period_factor: f64, max_amplitude_factor: f64) -> Option<f64> {
        self.inner.get_shimmer(&sound.inner, from_time, to_time, period_floor, period_ceiling, max_period_factor, max_amplitude_factor).local_db
    }

    /// Praat's "Get shimmer (apq3)...".
    #[pyo3(signature = (sound, from_time = 0.0, to_time = 0.0, period_floor = 0.0001, period_ceiling = 0.02, max_period_factor = 1.3, max_amplitude_factor = 1.6))]
    fn get_shimmer_apq3(&self, sound: &PySound, from_time: f64, to_time: f64, period_floor: f64, period_ceiling: f64, max_period_factor: f64, max_amplitude_factor: f64) -> Option<f64> {
        self.inner.get_shimmer(&sound.inner, from_time, to_time, period_floor, period_ceiling, max_period_factor, max_amplitude_factor).apq3
    }

    /// Praat's "Get shimmer (apq5)...".
    #[pyo3(signature = (sound, from_time = 0.0, to_time = 0.0, period_floor = 0.0001, period_ceiling = 0.02, max_period_factor = 1.3, max_amplitude_factor = 1.6))]
    fn get_shimmer_apq5(&self, sound: &PySound, from_time: f64, to_time: f64, period_floor: f64, period_ceiling: f64, max_period_factor: f64, max_amplitude_factor: f64) -> Option<f64> {
        self.inner.get_shimmer(&sound.inner, from_time, to_time, period_floor, period_ceiling, max_period_factor, max_amplitude_factor).apq5
    }

    /// Praat's "Get shimmer (apq11)...".
    #[pyo3(signature = (sound, from_time = 0.0, to_time = 0.0, period_floor = 0.0001, period_ceiling = 0.02, max_period_factor = 1.3, max_amplitude_factor = 1.6))]
    fn get_shimmer_apq11(&self, sound: &PySound, from_time: f64, to_time: f64, period_floor: f64, period_ceiling: f64, max_period_factor: f64, max_amplitude_factor: f64) -> Option<f64> {
        self.inner.get_shimmer(&sound.inner, from_time, to_time, period_floor, period_ceiling, max_period_factor, max_amplitude_factor).apq11
    }

    /// Praat's "Get shimmer (dda)...".
    #[pyo3(signature = (sound, from_time = 0.0, to_time = 0.0, period_floor = 0.0001, period_ceiling = 0.02, max_period_factor = 1.3, max_amplitude_factor = 1.6))]
    fn get_shimmer_dda(&self, sound: &PySound, from_time: f64, to_time: f64, period_floor: f64, period_ceiling: f64, max_period_factor: f64, max_amplitude_factor: f64) -> Option<f64> {
        self.inner.get_shimmer(&sound.inner, from_time, to_time, period_floor, period_ceiling, max_period_factor, max_amplitude_factor).dda
    }
}

/// Praat's "Voice report" for Sound + Pitch + PointProcess, as a dict of the
/// numbers Praat prints (fractions, not percentages; seconds for periods).
#[pyfunction]
#[pyo3(signature = (sound, pitch, pulses, from_time = 0.0, to_time = 0.0, pitch_floor = 75.0, pitch_ceiling = 600.0, max_period_factor = 1.3, max_amplitude_factor = 1.6, silence_threshold = 0.03, voicing_threshold = 0.45))]
fn voice_report<'py>(
    py: Python<'py>, sound: &PySound, pitch: &PyPitch, pulses: &PyPointProcess,
    from_time: f64, to_time: f64, pitch_floor: f64, pitch_ceiling: f64,
    max_period_factor: f64, max_amplitude_factor: f64, silence_threshold: f64, voicing_threshold: f64,
) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
    let r = ::praatfan_core::voice_report(&sound.inner, &pitch.inner, &pulses.inner, from_time, to_time,
        pitch_floor, pitch_ceiling, max_period_factor, max_amplitude_factor, silence_threshold, voicing_threshold);
    let d = pyo3::types::PyDict::new_bound(py);
    d.set_item("from_time", r.from_time)?;
    d.set_item("to_time", r.to_time)?;
    d.set_item("median_pitch", r.median_pitch)?;
    d.set_item("mean_pitch", r.mean_pitch)?;
    d.set_item("stdev_pitch", r.stdev_pitch)?;
    d.set_item("minimum_pitch", r.minimum_pitch)?;
    d.set_item("maximum_pitch", r.maximum_pitch)?;
    d.set_item("number_of_pulses", r.number_of_pulses)?;
    d.set_item("number_of_periods", r.number_of_periods)?;
    d.set_item("mean_period", r.mean_period)?;
    d.set_item("stdev_period", r.stdev_period)?;
    d.set_item("unvoiced_frames", r.unvoiced_frames)?;
    d.set_item("total_frames", r.total_frames)?;
    d.set_item("fraction_of_locally_unvoiced_frames", r.fraction_of_locally_unvoiced_frames)?;
    d.set_item("number_of_voice_breaks", r.number_of_voice_breaks)?;
    d.set_item("voice_breaks_duration", r.voice_breaks_duration)?;
    d.set_item("degree_of_voice_breaks", r.degree_of_voice_breaks)?;
    d.set_item("jitter_local", r.jitter_local)?;
    d.set_item("jitter_local_absolute", r.jitter_local_absolute)?;
    d.set_item("jitter_rap", r.jitter_rap)?;
    d.set_item("jitter_ppq5", r.jitter_ppq5)?;
    d.set_item("jitter_ddp", r.jitter_ddp)?;
    d.set_item("shimmer", shimmer_dict(py, &r.shimmer)?)?;
    d.set_item("mean_autocorrelation", r.mean_autocorrelation)?;
    d.set_item("mean_noise_to_harmonics_ratio", r.mean_noise_to_harmonics_ratio)?;
    d.set_item("mean_harmonics_to_noise_ratio", r.mean_harmonics_to_noise_ratio)?;
    Ok(d)
}

/// Which transcendental-function backend this build uses: "libm" (pure Rust,
/// identical on every platform) or "system" (the platform C library, which
/// matches Praat's last bits on the same host).
#[pyfunction]
fn math_backend() -> &'static str {
    praatfan_core::math::BACKEND
}

#[pymodule]
fn praatfan_gpl(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PySound>()?;
    m.add_class::<PyPitch>()?;
    m.add_class::<PyFormant>()?;
    m.add_class::<PyFormantPath>()?;
    m.add_class::<PyIntensity>()?;
    m.add_class::<PySpectrum>()?;
    m.add_class::<PySpectrogram>()?;
    m.add_class::<PyHarmonicity>()?;
    m.add_class::<PySpeechReference>()?;
    m.add_class::<PyPointProcess>()?;
    m.add_function(wrap_pyfunction!(voice_report, m)?)?;
    m.add_function(wrap_pyfunction!(math_backend, m)?)?;
    m.add_function(wrap_pyfunction!(estimate_speech_reference, m)?)?;
    Ok(())
}
