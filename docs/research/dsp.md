# DSP library design across ecosystems (filters, convolution, resampling, synthesis, loudness)

Scope: processing and analysis APIs only. Sample types, buffers and codecs are covered by another researcher. Research date: December 2026. Sources are official docs (docs.scipy.org, docs.rs, pkg.go.dev, MDN, W3C spec) and project READMEs.

## 1. Processor abstraction: whole-array functions vs stateful processors vs combinator graphs; how filter state is carried

### Takeaway
There are three clear shapes. scipy and Go's numeric packages use pure functions on whole arrays, and state is passed explicitly in and out (`zi` in, `zf` out). Rust crates and Web Audio use stateful objects with `process(block)` and `reset()`, and keep the state inside. fundsp, dasp and Tone.js add combinator graphs on top of those objects. A new library can offer both layers: pure design functions plus small stateful processors. The scipy `zi`/`zf` idea maps neatly onto a `state` value the processor owns.

### Cited Findings
**Whole-array functions with explicit state (scipy, Go)**
- `scipy.signal.sosfilt(sos, x, axis=-1, zi=None)` works on N-dimensional arrays along `axis`. `zi` has shape `(n_sections, ..., 2)`, with the 2 in place of `x.shape[axis]`. If `zi` is None, the filter starts at rest. When `zi` is given, it also returns `zf`, the final delay values. These are "not the same as the initial conditions given by lfiltic or lfilter_zi." — [scipy sosfilt](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.sosfilt.html)
- scipy's filtering group includes `lfilter`, `lfiltic`, `lfilter_zi`, `filtfilt`, `sosfilt`, `sosfilt_zi` and `sosfiltfilt`. So the state helpers (`*_zi` for steady-state initial conditions, `lfiltic` for building state from past input and output) are separate functions, not methods. — [scipy.signal reference](https://docs.scipy.org/doc/scipy/reference/signal.html)
- Go `go-audio/transforms` is a set of free functions that act on a buffer. Examples: `Gain(buf *audio.FloatBuffer, multiplier float64) error`, `MonoDownmix`, `NormalizeMax`, `BitCrush`, `MonoRMS(b, windowSize)`, `StereoPan`. It has no filter functions and no state objects. — [pkg.go.dev go-audio/transforms](https://pkg.go.dev/github.com/go-audio/transforms)
- gonum `dsp/window` functions such as `Hann(seq []float64) []float64` change the slice in place and return it. Each has a `...Complex` twin. A precomputed `Values` table (`NewValues(fn, n)`) offers `Transform` (in place) and `TransformTo(dst, src)` (no aliasing). Windows with a parameter are structs with a `Transform` method, such as `Gaussian{Sigma}` and `Tukey{Alpha}`. — [pkg.go.dev gonum dsp/window](https://pkg.go.dev/gonum.org/v1/gonum/dsp/window)
- go-dsp `spectral.Pwelch(x []float64, Fs float64, o *PwelchOptions) (Pxx, freqs []float64)` takes an options struct. Its fields are `NFFT` (default 256), `Noverlap`, a `Window func(int) []float64` (default Hann), `Pad` and `Scale_off`. The defaults copy MATLAB, and the docs note that this convention is the opposite of matplotlib's. — [pkg.go.dev go-dsp/spectral](https://pkg.go.dev/github.com/mjibson/go-dsp/spectral)

**Stateful processor objects (Rust crates, Web Audio, beep)**
- `biquad` 0.6.0: `Coefficients::<f32>::from_params(Type::LowPass, fs, f0, Q_BUTTERWORTH_F32)` returns a `Result`. It fails if the cutoff is above Nyquist or Q is negative. `DirectForm1` and `DirectForm2Transposed` hold coefficients plus state, are built with `new(coeffs)`, and run one sample at a time through the `Biquad` trait's `run()`. DF1 is described as best for retuning while running with few artifacts. DF2T is described as cheaper and more numerically stable for static filters. — [docs.rs biquad](https://docs.rs/biquad/latest/biquad/)
- `fft-convolver`: `init(block_size, ir)` allocates. `process(input, output)` accepts any buffer size through internal buffering. `reset()` clears state, for example on seek. — [docs.rs fft-convolver](https://docs.rs/fft-convolver/latest/fft_convolver/)
- `rubato` 5.1: the `Resampler` trait has `process`, `process_into_buffer` (the real-time path), `process_all` and `process_all_into_buffer`. It also has `reset`. `process_all` resets on its own, but `process_all_into_buffer` needs an explicit `reset`. — [docs.rs rubato](https://docs.rs/rubato/latest/rubato/)
- beep effects: each effect wraps a `beep.Streamer` and implements `Stream(samples [][2]float64) (n int, ok bool)` plus `Err() error`. Examples are `Gain{Streamer, Gain}`, `Pan`, `Volume{Base, Volume, Silent}`, `Mono(s)`, `Swap(s)`, `Transition(s, len, startGain, endGain, fn)` and `NewEqualizer(st, sr, sections)`. This is a pull model. The format is fixed to stereo float64. — [pkg.go.dev beep/v2/effects](https://pkg.go.dev/github.com/gopxl/beep/v2/effects)
- Web Audio `AudioWorkletProcessor.process(inputs, outputs, parameters)`: blocks are "currently" 128 frames. MDN says "you must always check the size of the sample array," because the size may change, even over time. — [MDN AudioWorkletProcessor.process](https://developer.mozilla.org/en-US/docs/Web/API/AudioWorkletProcessor/process)
- The W3C spec now has a `renderSizeHint` with "default" (128 frames) and "hardware" (the user agent picks). The spec notes that "hardware" can be used for fingerprinting. — [W3C Web Audio API](https://webaudio.github.io/web-audio-api/)
- In the Web Audio worklet, the return value of `process` is a lifetime protocol. `true` keeps the node alive. `false` lets the browser collect it. Tail nodes such as a delay return `true` during their tail. A missing `return` evaluates to `undefined` and "may cause hard-to-detect problems." If `process()` throws an uncaught error, the node fires `processorerror` and outputs silence for the rest of its life. — [MDN process](https://developer.mozilla.org/en-US/docs/Web/API/AudioWorkletProcessor/process)
- Parameters arrive per block. An a-rate param gives 128 values, or 1 value if it is constant over the block. A k-rate param gives 1 value. — [MDN process](https://developer.mozilla.org/en-US/docs/Web/API/AudioWorkletProcessor/process)

**Combinator graphs (fundsp, dasp, Tone.js)**
- fundsp has two layers. `AudioNode` is static: dispatch is inlined, memory is on the stack, and the input and output counts are `typenum` types, so "Connectivity is checked during compilation." `AudioUnit` is dynamic: object safe, heap allocated, with counts fixed at construction. `An` wraps a node, and `unit::<I,O>()` converts back. — [fundsp README](https://github.com/SamiPerttu/fundsp)
- fundsp operators, from highest precedence: `-A`, `!A` (thru), `* + -` (per-channel arithmetic, constants broadcast), `>>` (pipe), `&` (bus: shared inputs, outputs summed), `^` (branch: one input fanned out, outputs joined), `|` (stack: side by side). Combinators take ownership of their arguments, which rules out cycles, and the result is "packed, monomorphized and inlined." — [fundsp README](https://github.com/SamiPerttu/fundsp)
- fundsp's `Net` is a dynamic graph of `Box<dyn AudioUnit>`. It splits into a frontend for edits and "the real-time safe backend renders audio." `Sequencer` mixes nodes with sample-accurate start and stop times and applies edits through `commit`. — [fundsp README](https://github.com/SamiPerttu/fundsp)
- fundsp nodes have `tick` (one frame) and `process` (a block of up to `MAX_BUFFER_SIZE` = 64, not interleaved, SIMD `f32x8`), plus `reset`, `set_sample_rate` (default 44.1 kHz) and `allocate` (to preallocate before real-time use). — [fundsp README](https://github.com/SamiPerttu/fundsp)
- fundsp parameter control: `shared()`/`var()` provide thread-safe values read inside the graph, and `follow` smooths them. `listen(node)` returns a `(sender, node)` pair for sending `Setting` messages, which can target nested nodes. — [fundsp README](https://github.com/SamiPerttu/fundsp)
- dasp `Signal` is a pull-based trait like an iterator. `next()` always returns a `Frame` and never `None`. An exhausted signal yields `EQUILIBRIUM` (silence). Combinators include `map`, `zip_map`, `add_amp`, `mul_amp`, `scale_amp`, `offset_amp`, `clip_amp`, `delay`, `inspect`, `fork`, `buffered`, `by_ref`, and the rate changers `mul_hz`, `from_hz_to_hz` and `scale_hz`, which return a `Converter` built on an `Interpolator`. — [docs.rs dasp_signal Signal](https://docs.rs/dasp_signal/latest/dasp_signal/trait.Signal.html)
- Tone.js: `Filter` wraps the native `BiquadFilterNode`. `frequency`, `detune`, `Q` and `gain` are `Signal` objects with units ("frequency", "cents", "decibels"), and they ramp with `filter.frequency.rampTo(20000, 10)`. Routing uses `connect`, `chain(...nodes)`, `fan(...nodes)` and `toDestination()`. `toMaster()` is deprecated in favor of `toDestination()`. — [Tone.js Filter docs](https://tonejs.github.io/docs/15.1.22/classes/Filter.html)

### Inferences
- Pure functions with explicit `zi`/`zf` are the easiest to test and to run in parallel. scipy's blocks still need the caller to carry `zf` between calls, which is error prone. A processor object can hide that while staying a thin wrapper over the same kernel, for example `Sosfilt { sos, state }` with `process(&mut self, x, y)`.
- Two separate lessons come from Web Audio. First, never hard-code the block size. Second, a boolean "keep alive" return is a weak way to signal tail and lifetime. An explicit `tail_samples()` query is clearer.
- fundsp's static/dynamic split (compile-time channel counts, and a boxed dynamic layer for runtime graphs) fits a statically typed language with generics. Without type-level integers, a dynamic `Net`-style graph with counts checked at construction is the fallback.

### Gaps
- I did not verify the full `Biquad` trait method list in the current `biquad` docs (`update_coefficients`, `replace_coefficients`, `reset_state`). The fetched page showed only `run()`.
- I did not fetch dsp-chain or synthrs. In my experience both are inactive, but that is unverified.

## 2. Filter design vs application; coefficient formats (ba/zpk/sos); numerical stability; RBJ cookbook vs analog prototypes

### Takeaway
scipy separates design (`butter`, `cheby1/2`, `ellip`, `bessel`, `iirfilter`, `iirdesign`, `firwin`, `remez` and others) from application (`lfilter`, `sosfilt`, `filtfilt`). A single `output=` switch picks the format: `'ba'`, `'zpk'` or `'sos'`. scipy keeps `'ba'` as the default only for backward compatibility and tells users to use `'sos'`. Real-time ecosystems (Web Audio, the `biquad` crate, Tone.js, beep) skip analog-prototype design. They offer a fixed menu of RBJ-style biquad types with frequency, Q and gain parameters, and build higher orders by cascading.

### Cited Findings
- `butter(N, Wn, btype='low', analog=False, output='ba', fs=None)`. `'ba'` is the default "for backwards compatibility, but 'sos' should be used for general-purpose filtering." For `ba`, "numerical problems can occur" even at N >= 4. "Designing high-order and narrowband IIR filters in TF form can result in unstable or incorrect filtering." `fs` was added in 1.2.0. Before that, `Wn` was normalized to Nyquist = 1. — [scipy butter](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.butter.html)
- The scipy tutorial says the transfer-function form "suffers from numerical error at higher orders, so other formats are preferred when possible." SOS realizes "a higher-order filter with minimal numerical error." — [scipy signal tutorial](https://docs.scipy.org/doc/scipy/tutorial/signal.html)
- `sosfilt` (added in 0.16.0) runs a cascade of second-order sections, each in direct-form II transposed. It is "designed to minimize numerical precision errors for high-order filters." The doc example runs a 13th-order elliptic filter through `lfilter`, where poles move outside the unit circle and the filter becomes unstable. The same filter is fine through `sosfilt`. — [scipy sosfilt](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.sosfilt.html)
- scipy groups its design functions as "Matlab-style IIR" (`butter`, `cheby1`, `cheby2`, `ellip`, `bessel` and their order-selection helpers) and general ones (`iirfilter`, `iirdesign`, `firwin`, `firwin2`, `firls`, `remez`, `kaiserord`, `minimum_phase`). `sosfreqz` is now marked "legacy". — [scipy.signal reference](https://docs.scipy.org/doc/scipy/reference/signal.html)
- SciPy 1.12 deprecated passing keyword arguments by position for `firls`, `firwin`, `firwin2` and `remez`, with errors slated for 1.14. It also deprecated all wavelet functions in favor of PyWavelets. — [SciPy 1.12.0 release notes](https://docs.scipy.org/doc/scipy/release/1.12.0-notes.html)
- Web Audio `BiquadFilterNode` has a fixed set of types: `lowpass`, `highpass` (12 dB/oct, Q sets the resonant peak), `bandpass`, `lowshelf`, `highshelf`, `peaking`, `notch` and `allpass`. `gain` is "Not used" for lowpass, highpass, bandpass, notch and allpass. `Q` is "Not used" for the shelf types. All four params (`frequency`, `detune`, `Q`, `gain`) are a-rate AudioParams. — [MDN BiquadFilterNode](https://developer.mozilla.org/en-US/docs/Web/API/BiquadFilterNode)
- Web Audio `IIRFilterNode` takes feedforward and feedback arrays. Each holds at most 20 values. An empty or longer array throws NotSupportedError. All-zero feedforward values or `feedback[0] == 0` throw InvalidStateError. — [W3C Web Audio API](https://webaudio.github.io/web-audio-api/)
- MDN: "Once the node has been created, you can't change its coefficients." MDN also says it is "typically … best to use the BiquadFilterNode interface to implement higher-order filters", because biquads "are typically less sensitive to numeric quirks", "can be automated", and "All even-ordered IIR filters can be created using BiquadFilterNode." IIRFilterNode is needed only for odd orders or when automation is not needed. — [MDN IIRFilterNode](https://developer.mozilla.org/en-US/docs/Web/API/IIRFilterNode)
- Both Web Audio filters offer `getFrequencyResponse()`, which "uses the filter's current parameter settings to calculate the response for frequencies specified in the provided array." — [MDN IIRFilterNode](https://developer.mozilla.org/en-US/docs/Web/API/IIRFilterNode), [MDN BiquadFilterNode](https://developer.mozilla.org/en-US/docs/Web/API/BiquadFilterNode)
- Tone.js `Filter` adds `rolloff` (-12 default, -24, -48, with -96 also accepted), "Implemented internally by cascading filters." Its `getFrequencyResponse(len=128)` returns magnitudes from 20 Hz to 20 kHz. The docs disagree on whether -96 is supported. — [Tone.js Filter](https://tonejs.github.io/docs/15.1.22/classes/Filter.html)
- beep's equalizer uses parametric sections with fields `F0` (Hz), `Bf` (bandwidth in Hz), `GB` (the gain in dB at which bandwidth is measured), `G0` (reference gain in dB) and `G` (boost or cut in dB). It comes in mono and stereo section sets. — [pkg.go.dev beep effects](https://pkg.go.dev/github.com/gopxl/beep/v2/effects)
- fundsp `response` computes analytic frequency responses for linear networks by composing transfer functions. Nonlinear filters have none. — [fundsp README](https://github.com/SamiPerttu/fundsp)

### Inferences
- A useful split for the new library:
  - A `design` module returns a coefficient value. SOS should be the main type, with ba and zpk convertible to it.
  - A `filter` module applies coefficients.
  - An RBJ `Biquad::lowpass(fs, f0, q)`-style helper exists for real-time retuning.
- Make the frequency unit explicit. Hz plus `fs` is better than scipy's old normalized `Wn`, which needed a retrofit in 1.2.0.
- Don't copy scipy's `output='ba'` default. Return an SOS type and offer conversions. A typed return also removes the `output=` string switch, whose result type changes with the string.
- Provide `frequency_response(coeffs, freqs)` as a pure function on the coefficient type, not only on the live node. Both Web Audio and fundsp found this worth having.
- Separate coefficients from state, as the `biquad` crate does. That allows retuning without clicks (DF1) and sharing coefficients across channels.

### Gaps
- I did not fetch the W3C spec text that cites the RBJ Audio EQ Cookbook, or the dB interpretation of Q for lowpass and highpass. The spec page was too long to reach that section. In my experience the spec says the formulas come from the RBJ cookbook, but that is not verified here.
- I did not verify whether scipy has plans or discussion about changing the `output='ba'` default.

## 3. Convolution APIs: direct, FFT, overlap-add, uniformly partitioned; automatic method choice

### Takeaway
scipy offers offline convolution with automatic method choice (`convolve(method='auto')` calls `choose_conv_method`) and a separate `oaconvolve` for inputs of very different sizes. Streaming and reverb libraries use uniformly partitioned FFT convolution with allocation only at setup. Long impulse responses use a two-stage head/tail partition. Web Audio's `ConvolverNode` hides the algorithm completely.

### Cited Findings
- `scipy.signal.convolve(in1, in2, mode='full', method='auto')`: `'direct'` computes the sums, `'fft'` calls `fftconvolve`, and `'auto'` "Automatically chooses direct or Fourier method based on an estimate of which is faster". `choose_conv_method` uses precomputed values and can also measure timings. `method` was added in 0.19.0. The FFT path with NaN or Inf in the input makes the whole output NaN or Inf, so `method='direct'` is advised there. — [scipy convolve](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.convolve.html)
- `oaconvolve` (overlap-add) "is generally faster when the inputs are large and differ significantly in size." — [scipy convolve](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.convolve.html)
- `fft-convolver` (a pure Rust port of HiFi-LoFi FFTConvolver) is "Fast, real-time safe FFT-based convolution" and generic over f32 and f64. `FFTConvolver` uses uniform partitions, giving "consistent per-block processing time and predictable latency." "All memory allocation happens during initialization." `process`, `set_response` (the new IR must be no longer than the original) and `reset` are real-time safe. `init` is not. — [docs.rs fft-convolver](https://docs.rs/fft-convolver/latest/fft_convolver/)
- `TwoStageFFTConvolver` uses a small head block for low latency and a large tail block for long IRs. `init_default` picks the tail size with García's formula (AES 2002). The docs say it beats the single-stage version from about 16k-sample IRs. — [docs.rs fft-convolver](https://docs.rs/fft-convolver/latest/fft_convolver/)
- Web Audio `ConvolverNode`:
  - `buffer` is a mono, stereo or 4-channel IR.
  - `normalize` controls "equal-power normalization when the buffer attribute is set."
  - Channel count is 1, 2 or 4.
  - `channelCountMode` is "clamped-max".

  — [MDN ConvolverNode](https://developer.mozilla.org/en-US/docs/Web/API/ConvolverNode)

### Inferences
- Two separate APIs make sense:
  - An offline `convolve(a, b, mode, method=Auto)` for whole arrays. Its auto choice is a cost model based on lengths.
  - A streaming `Convolver` that is built (and allocates) with `(block, ir)` and then processes without allocating.
- The facts that `normalize` is read when the buffer is assigned and that a replacement IR must be no longer than the original show the same thing. IR swaps need to be specified with care: preallocate for a maximum length, and make it clear when normalization applies.
- Since FFT sits in a separate package, the convolver should depend on a real-FFT plan interface (as the `realfft`-based crates do) and not on one concrete implementation.

### Gaps
- I did not verify whether the W3C spec requires or names a convolution algorithm, or the default of `normalize`. In my experience the default is `true`, but that is unverified.
- I did not fetch the docs of other realfft-based crates (for example `aloe-convolver` or `rustfft` examples).

## 4. Resampling API shapes

### Takeaway
scipy offers two offline functions with different assumptions: `resample`, which is FFT-based and periodic, and `resample_poly(up, down)`, which is a polyphase FIR. rubato is the most worked-out streaming design. It separates sync (fixed rational ratio) from async (variable ratio), lets the caller pick which side has a fixed chunk size, reports frame counts and delay, and moved optional abilities into capability traits.

### Cited Findings
- `resample_poly(x, up, down, axis=0, window=('kaiser', 5.0), padtype='constant', cval=None)` upsamples, applies a zero-phase FIR (designed through `get_window` + `firwin`), then downsamples using `upfirdn`. It assumes zeros beyond the signal ends by default, and `padtype` changes that. It is likely faster than the FFT method when the length is a large prime. — [scipy resample_poly](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.resample_poly.html)
- rubato 5.1 types:
  - `Async` handles variable ratios, with constructors `new_sinc` (anti-aliased) and `new_poly` (faster, no anti-alias filter).
  - `Fft` is synchronous with a fixed ratio.
  - `Slip` "is not a true sample rate converter". It inserts or drops frames to absorb clock drift of a few ppm.

  — [docs.rs rubato](https://docs.rs/rubato/latest/rubato/)
- rubato chunk sizing: `FixedAsync::{Input, Output}`, because async resamplers "must allow one side to vary". `FixedSync::{Input, Output, Both}`, where `Both` rounds chunks to the exact ratio, for example multiples of 147 and 160 for 44.1 to 48 kHz. Callers ask `input_frames_next`, `output_frames_next` and `output_frames_max`, plus an output-delay query. — [docs.rs rubato](https://docs.rs/rubato/latest/rubato/)
- rubato API history:
  - 1.0.0 merged FixedIn, FixedOut and FixedInOut into single types, and merged the sinc and poly async resamplers.
  - 4.0.0 changed `process` to take `Option<&Indexing>`, with partial last chunks through `partial_len`. It moved `set_resample_ratio`, `set_resample_ratio_relative` and `set_chunk_size` into `Adjustable` and `Resizable` capability traits. It removed the `SyncNotAdjustable` and `ChunkSizeNotAdjustable` errors, made error enums `#[non_exhaustive]`, and made `f_cutoff` an `Option` that is derived automatically.
  - 5.0 switched buffers to `audioadapter` `Adapter`/`AdapterMut` traits so that any memory layout works.

  — [docs.rs rubato](https://docs.rs/rubato/latest/rubato/)
- Async resamplers take a ratio (for example `48000.0/44100.0`) and a bound on how far it may be adjusted (for example `1.1`). Sinc defaults since 4.0 are `sinc_len` 256, oversampling 128, Cubic interpolation and a BlackmanHarris2 window. — [docs.rs rubato](https://docs.rs/rubato/latest/rubato/)
- dasp offers resampling as signal combinators (`from_hz_to_hz`, `mul_hz`, `scale_hz`) that return a `Converter` with a pluggable `Interpolator`. — [docs.rs dasp_signal](https://docs.rs/dasp_signal/latest/dasp_signal/trait.Signal.html)

### Inferences
- rubato's 4.0 change from runtime errors ("not adjustable") to capability traits is a lesson for a typed language. Encode what a resampler can do in its type, not in error cases.
- Expose frame-count queries and the output delay as first-class methods. That lets callers allocate once and trim startup delay. rubato 5.0.1 had to fix delay trimming in `process_all`, so whole-clip helpers need tests on short clips.
- Offer both input forms: `(up, down)` integers for sync and polyphase, and a `ratio: f64` for async. scipy shows that offline whole-array helpers are still wanted next to the streaming types.

### Gaps
- librosa's resampling backends (`res_type`, soxr default) could not be fetched. The librosa doc URLs returned 404.

## 5. Loudness and analysis APIs (EBU R128 / BS.1770)

### Takeaway
libebur128 is the reference shape: one state object built from `(channels, samplerate, mode bitflags)`, streaming `add_frames_*` calls, and queries at any time for momentary, short-term, integrated, LRA, sample peak and true peak. The mode flags imply each other and limit cost. The Rust `ebur128` crate keeps this shape and adds planar input and "seed" frames. pyloudnorm is a whole-array function design with no streaming. Its main measurement is integrated loudness, plus LRA.

### Cited Findings
- libebur128:
  - `ebur128_init(channels, samplerate, mode)` returns NULL on error.
  - `ebur128_add_frames_{short,int,float,double}` take interleaved data, counted in frames.
  - Queries are `loudness_global`, `_global_multiple`, `_momentary` (400 ms), `_shortterm` (3 s), `_window(ms)`, `_range`, `_range_multiple` and `relative_threshold`.
  - Peaks are `sample_peak` and `true_peak` (whole history), and `prev_sample_peak` and `prev_true_peak` (the last `add_frames` call only).

  — [libebur128 ebur128.h](https://raw.githubusercontent.com/jiixyj/libebur128/master/ebur128/ebur128.h)
- libebur128 mode flags imply others: S includes M, I includes M, LRA includes S, SAMPLE_PEAK includes M, and TRUE_PEAK includes M and SAMPLE_PEAK. There is also HISTOGRAM. The header says "Use the lowest mode that meets your needs." Errors are NOMEM, INVALID_MODE (a query without its flag), INVALID_CHANNEL_INDEX and NO_CHANGE. — [ebur128.h](https://raw.githubusercontent.com/jiixyj/libebur128/master/ebur128/ebur128.h)
- libebur128 true peak uses "an implementation defined algorithm" and "Will oversample 4x for sample rates < 96000 Hz, 2x for sample rates < 192000 Hz". It does not oversample at 192 kHz. `set_max_history`: "More history provides more accurate results, but requires more resources." Channels are typed by BS.1770-4 position (LEFT/Mp030 and so on, UNUSED for LFE, DUAL_MONO counted twice). — [ebur128.h](https://raw.githubusercontent.com/jiixyj/libebur128/master/ebur128/ebur128.h)
- Rust `ebur128` 0.1.11:
  - `EbuR128::new(channels, rate, mode) -> Result`.
  - Input through `add_frames_{i16,i32,f32,f64}` and `add_frames_planar_*`.
  - `seed_frames_*` warm the filters without counting toward the measurement, "for parallel chunked processing."
  - Queries are `loudness_momentary/shortterm/window/global/global_multiple/range/range_multiple`, `gating_block_count_and_energy() -> Option<(u64, f64)>`, `sample_peak`, `true_peak` and `prev_*`.
  - Errors include `Error::InvalidMode`.

  — [docs.rs ebur128 EbuR128](https://docs.rs/ebur128/latest/ebur128/struct.EbuR128.html)
- The Rust port "produces the same results as the C library and has comparable performance." It passes all EBU Tech 3341 and 3342 tests and has an optional C API that is API and ABI compatible with libebur128. — [sdroege/ebur128 README](https://github.com/sdroege/ebur128)
- pyloudnorm:
  - `pyln.Meter(rate)` defaults to 400 ms blocks. It takes `block_size` and `filter_class` (BS.1770 default, "DeMan" described as "fully compliant", "Fenton/Lee 1/2", "Dash et al.", "custom").
  - `meter.integrated_loudness(data)` takes (samples, channels).
  - `meter.loudness_range(data)` follows EBU 3342.
  - Helpers are `pyln.normalize.peak(data, dB)` and `pyln.normalize.loudness(data, measured, target)`.
  - Custom filters are set through the private `meter._filters`.
  - The README does not mention momentary, short-term, streaming or true peak.

  — [pyloudnorm README](https://github.com/csteinmetz1/pyloudnorm)
- Web Audio `AnalyserNode` is described as "Efficient real-time time-domain and frequency-domain analysis / music visualizer support." `DynamicsCompressorNode` exposes a read-only `reduction` float as its only metering value. — [W3C Web Audio API](https://webaudio.github.io/web-audio-api/), [MDN DynamicsCompressorNode](https://developer.mozilla.org/en-US/docs/Web/API/DynamicsCompressorNode)
- scipy `ShortTimeFFT(win, hop, fs, *, fft_mode='onesided', mfft=None, dual_win=None, scale_to=None, phase_shift=0)` is a configured object. Its methods are `stft`, `istft(S, k0, k1)`, `spectrogram`, `stft_detrend`, `from_window`, `from_dual` and `from_win_equals_dual`, plus index helpers (`p_min`, `k_min`, `p_max(n)`, `k_max(n)`, `lower_border_end`, `upper_border_begin(n)`, `extent(n)`, `t(n)`). Negative indices mean positions before t=0, not counting from the end. — [scipy ShortTimeFFT](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.ShortTimeFFT.html)

### Inferences
- For the new library, copy the libebur128 shape:
  - `LoudnessMeter::new(channels, rate, features)` with a typed feature set.
  - `add(frames)` for streaming input.
  - Queries that return `Result`, or are typed so that a missing mode cannot compile.
  - `merge`/`*_multiple` for combining several meters.
  - `seed` for chunks processed in parallel.
- Return linear peaks and document the dB conversion, as both C and Rust do. Alternatively, offer typed `Lufs`/`Dbtp` units.
- pyloudnorm's private `_filters` hook is a warning. If custom weighting is supported, make it a public constructor argument.

### Gaps
- I did not verify the Rust `Mode` bitflag names beyond M, LRA and HISTOGRAM from the fetched page. They likely mirror C (S, I, SAMPLE_PEAK, TRUE_PEAK, HISTOGRAM), but that is unconfirmed.
- I did not fetch summaries of the EBU Tech 3341/3342 or ITU-R BS.1770-5 text (gating at -70 LUFS absolute and -10 LU relative, 75% block overlap). These are known values, but no source was retrieved here.
- I did not fetch AnalyserNode details (fftSize, smoothingTimeConstant, Blackman window).

## 6. Numeric types, channel handling, latency and tail reporting, real-time safety

### Takeaway
The Rust crates are generic over f32 and f64, or keep f32 samples with configurable state precision (fundsp). Go and scipy use float64 throughout. Channels are handled in three ways:
- typed in the signature: fundsp typenum, dasp `Frame`, beep fixed `[2]float64`;
- given at construction: ebur128, rubato, Web Audio `channelCount`;
- an array axis: scipy `axis=`.

Real-time safety follows one rule everywhere: allocate in `new`/`init`/`allocate`, never in `process`. Latency reporting is uneven. Only fundsp (automatic latency analysis) and rubato (output delay) report it as a first-class value.

### Cited Findings
- fundsp: "All components use f32 samples." `prelude64` uses 64-bit internal state for quality and `prelude32` uses 32-bit for speed. — [fundsp README](https://github.com/SamiPerttu/fundsp)
- fundsp signal flow analysis tracks causal latency and automatically removes pre-delay from effect chains. "voluntarily placed delay elements do not count as latency." — [fundsp README](https://github.com/SamiPerttu/fundsp)
- `fft-convolver` is generic: `FFTConvolver::<f32>::default()`, with f64 also supported. — [docs.rs fft-convolver](https://docs.rs/fft-convolver/latest/fft_convolver/)
- `biquad` coefficients are typed `Coefficients::<f32>`, and its frequency helpers panic on negative f32/f64 input. — [docs.rs biquad](https://docs.rs/biquad/latest/biquad/)
- rubato: "designed with real-time safety in mind, avoiding allocations during processing". The `log` feature should be off in real-time use because logging allocates. `process_into_buffer` is the path that does not allocate. Buffer layout is abstracted with `audioadapter`. — [docs.rs rubato](https://docs.rs/rubato/latest/rubato/)
- `fft-convolver`: "All memory allocation happens during initialization." — [docs.rs fft-convolver](https://docs.rs/fft-convolver/latest/fft_convolver/)
- fundsp provides `allocate()` to preallocate before real-time use, and `Net`/`Sequencer` split into a frontend and a real-time backend. — [fundsp README](https://github.com/SamiPerttu/fundsp)
- The W3C spec has an "AudioNode Tail-Time" section, and worklets signal tail by returning `true`. — [W3C Web Audio API](https://webaudio.github.io/web-audio-api/), [MDN process](https://developer.mozilla.org/en-US/docs/Web/API/AudioWorkletProcessor/process)
- Web Audio DynamicsCompressorNode params `threshold`, `knee` (dB), `ratio`, `attack` and `release` (seconds, defined as the time to change gain by 10 dB) are all k-rate. — [MDN DynamicsCompressorNode](https://developer.mozilla.org/en-US/docs/Web/API/DynamicsCompressorNode)
- beep effects are fixed to stereo `[][2]float64`, and `NewEqualizer` needs a sample rate that "must match the wrapped streamer's sample rate". Nothing checks that match. — [pkg.go.dev beep effects](https://pkg.go.dev/github.com/gopxl/beep/v2/effects)
- libebur128 and Rust ebur128 have `change_parameters(channels, rate)`, which resets the channel map and discards the unfinished block. — [ebur128.h](https://raw.githubusercontent.com/jiixyj/libebur128/master/ebur128/ebur128.h), [docs.rs ebur128](https://docs.rs/ebur128/latest/ebur128/struct.EbuR128.html)

### Inferences
- A useful common contract for every stateful processor:
  - `new(config) -> Result`, which allocates;
  - `process(in, out)`, which does not allocate and accepts any block length;
  - `reset()`;
  - `latency() -> frames`;
  - `tail() -> frames or Infinite`;
  - optionally `set_sample_rate`.

  Each of these exists somewhere, but no single library has them all.
- Making the sample type generic is cheap for filters and convolution. Loudness meters take several input types (i16, i32, f32, f64) at the edge but compute in double internally.
- Store the sample rate in the processor, or pass it typed. The beep "must match" rule shows the cost of leaving it unchecked.

### Gaps
- I found no cited statement on denormal handling (flush-to-zero) in these libraries.

## 7. Lessons, regrets, deprecations

### Takeaway
The clearest documented regrets are these:
- scipy's `ba` default for filter design, kept only for compatibility;
- scipy's legacy `stft`/`istft`/`spectrogram`, replaced in 1.12 by the `ShortTimeFFT` class because dual windows "could not be done in a sane way without breaking compatibility";
- Web Audio's `ScriptProcessorNode`, deprecated for `AudioWorkletNode`;
- Web Audio's fixed 128-frame block, now being relaxed;
- rubato's repeated reshaping of types and traits across major versions.

### Cited Findings
- SciPy 1.12.0: "A new class, ShortTimeFFT, provides a more versatile implementation of the short-time Fourier transform." Also: "The functions stft, istft and spectrogram have been marked as legacy." — [SciPy 1.12.0 release notes](https://docs.scipy.org/doc/scipy/release/1.12.0-notes.html)
- The scipy tutorial gives these reasons for the change:
  - "integrating dual windows could not be done in a sane way without breaking compatibility."
  - Legacy `spectrogram` starts slices at `nperseg//2` and drops slices that stick out on the right. The new class includes all slices that touch the signal, which makes the ISTFT more robust.
  - Legacy `istft` returned a signal longer than the original.
  - "the scaling behavior of the legacy spectrogram is not straightforward" because it depends on `mode`, `scaling` and `return_onesided`. The new class has only 'magnitude', 'psd' or None.

  — [scipy signal tutorial](https://docs.scipy.org/doc/scipy/tutorial/signal.html)
- scipy also labels `check_COLA` and `sosfreqz` as legacy. — [scipy.signal reference](https://docs.scipy.org/doc/scipy/reference/signal.html)
- `ScriptProcessorNode` "is intended to be replaced by AudioWorkletNode". Some features are "deprecated from the Web Audio API but not yet removed, pending implementation experience of their replacements." — [W3C Web Audio API](https://webaudio.github.io/web-audio-api/)
- MDN warns that the worklet block size "may even be allowed to change over time", and that a missing `return` in `process` causes "hard-to-detect problems". — [MDN process](https://developer.mozilla.org/en-US/docs/Web/API/AudioWorkletProcessor/process)
- IIRFilterNode coefficients cannot change after creation, and MDN steers users to biquads. — [MDN IIRFilterNode](https://developer.mozilla.org/en-US/docs/Web/API/IIRFilterNode)
- Tone.js deprecated `toMaster()` in favor of `toDestination()`. — [Tone.js Filter](https://tonejs.github.io/docs/15.1.22/classes/Filter.html)
- rubato's history:
  - 1.0 merged FixedIn, FixedOut and FixedInOut, and merged sinc and poly;
  - 4.0 moved to capability traits, added `Indexing`, and made errors non-exhaustive;
  - 5.0 adopted `audioadapter`.

  — [docs.rs rubato](https://docs.rs/rubato/latest/rubato/)
- scipy's FFT convolution turns the whole output into NaN or Inf if any input is NaN or Inf. — [scipy convolve](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.convolve.html)

### Inferences
- When a function's configuration keeps growing (window, hop, padding, scaling, onesided, dual window), turn it into a configured object with explicit index and time helpers early. scipy needed a parallel API to fix this.
- Pick the stable coefficient format (SOS) as the default from the start. Changing a default later costs a long compatibility period.
- Separate "what a processor can do" (adjustable ratio, resizable chunk, retunable coefficients) into types or traits from the first version. Runtime "not supported" errors were removed later in rubato.

### Gaps
- I did not research public complaint threads (GitHub issues, forums) about fundsp compile times from deep typenum graphs, or about Web Audio filter differences across browsers. These are anecdotal and unverified here.
- I did not fetch go-dsp `window`/`fft`, gonum `dsp/fourier` in depth, synthrs or dsp-chain. gonum's FFT appears only in an example (`fourier.NewFFT(n)`, `fft.Coefficients(nil, src)`, `fft.Freq(i)`) on the [gonum window page](https://pkg.go.dev/gonum.org/v1/gonum/dsp/window).
- I did not cover OscillatorNode, PeriodicWave beyond `disableNormalization` ("If not given, the waveform is normalized"; [W3C spec](https://webaudio.github.io/web-audio-api/)), or WaveShaperNode `oversample`.
