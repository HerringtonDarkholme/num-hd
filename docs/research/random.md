# Random numbers: how NumPy, Rust, Julia, Go, JAX and C++ do them

Notes behind the `random` package. The questions: what to promise about
reproducibility, how to seed, how to give parallel workers their own
streams, and which algorithm to use for each distribution.

## NumPy `numpy.random`

- **Two layers.** A `BitGenerator` produces raw bits; `Generator` turns
  them into distributions [NEP19].
- **What NumPy promises.** A bit generator's stream is the "firmer"
  promise. `Generator`'s values are promised only for the same build,
  machine and call sequence. Changes that break streams ship in X.Y
  releases, never X.Y.Z [compat].
- **Why the old `RandomState` was frozen** (NEP 19). Promising identical
  streams forever "overpromises compatibility": a different LAPACK
  already changed `multivariate_normal`. The promise also blocked better
  algorithms. `RandomState` now gets no changes, "not even to fix
  correctness bugs" [NEP19, compat].
- **`SeedSequence`.** It hashes the seed and the spawn path into a 128-bit
  pool, so small or nearby seeds give unrelated states. It fixes the
  `seed + worker_id` pattern, where different runs can share worker
  seeds. `spawn(n)` derives children from the parent's seed and their
  position, not from draws [parallel].
- **PCG64DXSM.** PCG64's XSL-RR output is "too weak to cover up for the
  58-bit collision of the underlying LCG": interleaved streams sharing
  the low 58 bits fail PractRand after a few GB, likely by about 2²⁹
  streams. DXSM's stronger output and 64-bit multiplier fix that. NumPy
  calls it "a good, safe upgrade" that "will eventually become the new
  default"; `default_rng` still uses PCG64 [upgrade, dxsm].
- **Algorithms**, read from NumPy 2.5.5's
  `numpy/random/src/distributions/distributions.c` [npdist]:
  - Uniform doubles take the top 53 bits; f32 the top 24 of a 32-bit draw.
    PCG64 splits one 64-bit draw into two 32-bit draws, low half first.
  - Bounded integers: Lemire's method on 32 bits when the range fits,
    else on 64 bits. Shuffling and the hypergeometric use masked
    rejection instead.
  - Normal and exponential: 256-strip ziggurats with tables in
    `ziggurat_constants.h`. The normal takes the strip index from the low
    8 bits and the value from the next 52, so they don't overlap.
  - Gamma: Marsaglia–Tsang for shape ≥ 1, an Ahrens–Dieter rejection
    below. Beta: Jöhnk below 1, else a ratio of gammas.
  - Poisson: multiplication of uniforms below λ = 10, Hörmann's PTRS from
    10. Binomial: inversion when n·p ≤ 30, BTPE above.
  - Hypergeometric: counting draws below 10 samples, Stadlober's ratio of
    uniforms (HRUA) above, with a log-factorial table.
  - `choice` without replacement: Floyd's algorithm with an
    open-addressing set, or a partial shuffle for large samples.

## Rust `rand`, `rand_distr`, `rand_pcg`

- **Distributions are values**: `Distribution<T>::sample(&self, rng)`
  [guide].
- **Value stability.** Portable generators reproduce across platforms
  and patch releases; minor releases may change distribution values,
  with a changelog note. `StdRng` and `SmallRng` may change at any time.
  Float results through transcendental functions may not be portable
  [reprod].
- **`usize` sampling was dropped** from `StandardUniform` in 0.9 for
  portability [CL #1487].
- **Algorithms**: ziggurat (Doornik's ZIGNOR) for normal and exponential;
  Marsaglia–Tsang gamma; BTPE for binomial above n·p = 10 (the source
  notes Ranlib uses 30, GSL 14); no PTRS for Poisson [normal.rs,
  gamma.rs, binom.rs, pois.rs].
- **Bugs they fixed**: biased bounded integers (#662, #809), a panic on
  full integer ranges (#1087), float ranges that can return `high`
  (#1462) [CL].

## Julia, Go, JAX and C++

- **Julia** defaults to Xoshiro256++ with per-task state. Child tasks
  derive their streams from the task tree, not from the parent's draws
  (PR #49110). An additive mixing step gave correlated child states and
  was replaced with a non-linear one (PR #53408) [jl, #49110,
  disc110454].
- **Go `math/rand/v2`** redesigned v1 because seeded v1 had to repeat its
  values forever, so no algorithm could improve. The global `Seed` was
  "clearly a mistake to follow the C standard library", and it is gone.
  `Source` is now just `Uint64()`. PCG-DXSM is the seeded simulation
  source [blog, #61716]. ChaCha8 beats PCG on 32-bit targets because PCG
  needs 128-bit multiplies [chacha].
- **JAX** has no hidden state: keys are values, split with `split` and
  `fold_in`. Results match across CPU, GPU and TPU [jep263, jaxrand].
- **C++ `<random>`** leaves distribution algorithms to the
  implementation, so the same seed gives different numbers on different
  standard libraries [P2059]. `seed_seq` is not a bijection and can
  produce an all-zero state [oneill].

## What we found building it

- **NumPy's own builds don't agree with its source.** The arm64 macOS
  wheel lets clang fuse `a*b + c` into one FMA. In BTPE,
  `fm = n*r + r` for n = 692, r = 1/7 is 99.0 fused and
  98.99999999999999 unfused, so the mode changes and so does the draw.
  This came up in 2 of 20 multinomial rows. hd rounds every operation, as
  the C source is written and as an x86-64 build without FMA computes.
  The fixture script replays those rows through an operation-by-operation
  port of NumPy's binomial and records both.
- **libm differences reach the stream only through accept/reject tests
  and `floor`.** Every distribution matched NumPy's integers exactly and
  its floats to 4 ulps, except von Mises. There `acos` of a value near ±1
  turns a one-ulp difference in `cos` into about 1e-14.
- **No 128-bit multiply.** hd has no `u128` and no widening multiply,
  and Wasm32 has neither natively. PCG64's step and 64-bit Lemire build
  the high word from four 32-bit products. That costs 5.0 ns against
  1.4 ns for a plain multiply, most of a 5.3 ns draw
  ([hd-lang#3023](https://github.com/HerringtonDarkholme/hd-lang/issues/3023)).
- **`require` costs about 10 ns in release builds**, though it checks
  nothing there: the condition closure's environment is allocated
  anyway ([hd-lang#3022](https://github.com/HerringtonDarkholme/hd-lang/issues/3022)).
  `integers` spends 14 of its 19.7 ns there.

## Decisions for hd

1. **NumPy's streams, exactly.** The same seed gives NumPy's numbers, so
   a simulation can move between the two and be checked against NumPy.
   This means NumPy's algorithms, not the fastest known (McFarland's
   ziggurat, PTRS against Rust's Poisson), and NumPy's tables, copied.
2. **The NumPy promise, not more.** Bit generators and `SeedSequence`
   are stable. Distribution values are tied to NumPy 2.5.5's algorithms
   and may change in a minor release, as NumPy's may.
3. **No global state, no OS entropy.** Seeds are explicit; the package
   has no effects. Copying a generator replays it; `spawn` follows
   NumPy's `SeedSequence` tree.
4. **Generic over the bit generator** (`Generator[B < BitGenerator]`),
   not boxed behind `*dyn`, so draws dispatch statically. PCG64 is the
   default, as `default_rng`; PCG64DXSM is there for many parallel
   streams.
5. **Methods, not distribution values.** NumPy's API is methods on the
   generator, and lists come from comprehensions:
   `[for _ in 0..n => rng.normal(0.0, 1.0)]`. The fills NumPy offers as
   `size=` draw the same values one at a time.
6. **64-bit integers everywhere.** Results are `i64` or `u64`, never
   `usize`, which is 32 bits on Wasm32. Index results from `choice` and
   `permutation` are `usize` because they index lists.

## Sources

- [NEP19] https://numpy.org/neps/nep-0019-rng-policy.html
- [compat] https://numpy.org/doc/stable/reference/random/compatibility.html
- [parallel] https://numpy.org/doc/stable/reference/random/parallel.html
- [upgrade] https://numpy.org/doc/stable/reference/random/upgrading-pcg64.html
- [dxsm] https://numpy.org/doc/stable/reference/random/bit_generators/pcg64dxsm.html
- [npdist] https://github.com/numpy/numpy/blob/v2.5.5/numpy/random/src/distributions/distributions.c
  (also `bit_generator.pyx`, `_generator.pyx`, `src/pcg64/pcg64.h`,
  `random_hypergeometric.c` at the same tag)
- [guide] https://rust-random.github.io/book/guide-dist.html
- [reprod] https://rust-random.github.io/book/crate-reprod.html
- [CL] https://github.com/rust-random/rand/blob/master/CHANGELOG.md
- [normal.rs] https://github.com/rust-random/rand_distr/blob/master/src/normal.rs
- [gamma.rs] https://github.com/rust-random/rand_distr/blob/master/src/gamma.rs
- [binom.rs] https://github.com/rust-random/rand_distr/blob/master/src/binomial.rs
- [pois.rs] https://github.com/rust-random/rand_distr/blob/master/src/poisson.rs
- [jl] https://docs.julialang.org/en/v1/stdlib/Random/
- [#49110] https://github.com/JuliaLang/julia/pull/49110
- [disc110454] https://discourse.julialang.org/t/linear-relationship-between-xoshiro-tasks/110454
- [blog] https://go.dev/blog/randv2
- [chacha] https://go.dev/blog/chacha8rand
- [#61716] https://github.com/golang/go/issues/61716
- [jep263] https://docs.jax.dev/en/latest/jep/263-prng.html
- [jaxrand] https://docs.jax.dev/en/latest/jax.random.html
- [P2059] https://www.open-std.org/jtc1/sc22/wg21/docs/papers/2020/p2059r0.pdf
- [oneill] https://www.pcg-random.org/posts/cpp-seeding-surprises.html
- Lemire, "Fast random integer generation in an interval", https://arxiv.org/abs/1805.10941
- Doornik, "An improved ziggurat method", https://www.doornik.com/research/ziggurat.pdf
- McFarland, "A modified ziggurat algorithm", https://arxiv.org/abs/1403.6870
