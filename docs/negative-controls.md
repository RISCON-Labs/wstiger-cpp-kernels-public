# Negative Controls and Refutation Suite

This document lists the explicit failure modes, invalid inputs, and boundary conditions tested in `tests/test_negative_controls.cpp` and `tests/test_alloc_controls.cpp`. Invalid inputs and runtime faults below must be rejected fail-closed without mutating prior valid state; other controls verify exact outputs, corruption-sensitivity localization against known originals, and boundary behavior as specified below.

`test_negative_controls` builds with `-DQC_MC_INTERNAL_TEST_HOOKS` so internal branch and certification probes can be asserted directly. `test_aad`, `bench_aad`, and the CI `add_subdirectory()` consumer check build without test hooks. Exact-equality Core 22 fixtures that call host `libm` assume a `<= 1 ULP` host `libm` library (see [`core22-notes.md`](core22-notes.md)).

---

## NC-01: Core 21 Bit-Packing and Column Structural Integrity

Targets: `qc/bitpack.hpp`, `qc/column.hpp`.

- **Single-bit fault localization:** Flips word 5 bit 16 in a 12-bit packed block (lane 1, stream bit 48) and verifies exact XOR `1` at row 17 bit 0 with exact equality on all other 127 rows. (This checks corruption sensitivity against the original array, not integrity of an unknown payload.)
- **Width bounds:** `pack<B>`, `unpack<B>`, and `unpack_apply<B>` enforce `requires (B <= 32)` at compile time. Runtime `pack_rt` and `unpack_rt` reject widths `33`, `40`, `100`, and `255` with `std::out_of_range` (`"exceeds 32"`).
- **Addressable-size wrap guards:** `PackedColumn::build`, `from_raw`, and all four plain filters reject `SIZE_MAX` and `SIZE_MAX / sizeof(T) + 1` with `std::length_error` before allocating or mutating caller bitmaps.
- **Metadata immutability and move/copy safety:** `PackedColumn` keeps metadata private, leaves moved-from columns canonically empty (`n = 0`, `blocks = 0`), preserves prior data across `std::bad_alloc` in copy assignment (`tests/test_alloc_controls.cpp`), and deep-copies caller buffers in `from_raw()` so caller edits cannot alias validated storage.
- **Malformed `from_raw()` rejection:** Rejects invalid per-block widths (`33`, `40`, `255`), width-32 isolated `min > max`, widths disagreeing with `bits_needed(max - min)`, width-preserving zone-map tampering (`maxs[0] = 6` vs decoded `7` and `maxs[0] = 7` vs decoded `6`), past-end offsets (including constant-block zero-width past-end offsets), aliased offsets, isolated non-anchored offsets (`{4w, 8w, 12w}`), trailing packed-word mismatches, inconsistent row counts, and truncated metadata with `std::out_of_range`.

---

## NC-02: Core 21 Range Filtering and Checked Aggregation

Targets: `qc/column.hpp`.

- **Empty and inverted ranges:** Tests inverted bounds inside full block 0 (`[1501, 1500]`), at partial (`n = 131`) and singleton (`n = 513`) tail boundaries (`[tail_start + 1, tail_start]`), straddling ranges, decoded-but-empty gaps (`[1001, 1004]`), and strictly out-of-range queries.
- **Exact `ScanStats` and bitmap zeroing:** Every empty query returns `count == 0`, `sum == 0`, and exact-length all-zero bitmaps (starting from `~0ull`-prefilled buffers). Decoded-empty `[1001, 1004]` yields `decoded == 1, full == 0, skipped == exp_blocks - 1`; inverted and out-of-range queries yield `decoded == 0, full == 0, skipped == exp_blocks`.
- **Positive boundary hits:** Tail-only and block-0 interior hits match scalar reference counts, sums, and bitmaps across all four kernels.
- **Overflow and block-range guards:** `checked_add_u64` throws `std::overflow_error` on `uint64_t` sum wrap; invalid block slices (`b0 > b1` or `b1 > blocks()`) on `filter_blocks` and `sum_where_blocks` throw `std::out_of_range` without writing output words.

---

## NC-03 / NC-03b: Core 22 AAD Tape Safety and Exact Monte Carlo Rounding

Targets: `qc/aad.hpp`, `qc/mc_asian.hpp`.

### Tape Lifecycle, Handle Safety, and Capacity Bounds
- **Inactive and stale handles:** Foreign, stale, address-reused, and no-active-tape (`Tape::active() == nullptr`) handles and invalid/pre-clear/foreign `Tape::Mark` objects throw `std::logic_error` (distinct from `std::out_of_range`) without mutating logical tape state or `allocated_bytes()`.
- **Inactive branch short-circuiting:** `max(sqrt(x * x), 1.0)` at active `x = 0` yields exact gradient `0.0` (never NaN) while still rejecting stale leaves inside inactive branches.
- **Nested `UseTape` lifetime:** Destroying an outer `Tape` clears `Tape::active()` and every nested `UseTape` guard's saved pointer (covering A/B/A nesting and non-LIFO guards). Both `make_input()` and materializing `AD y = x * x` (and eager `naive::Var` ops) throw `std::logic_error` afterward.
- **Monotone 64-bit counters:** Both node identity and `Tape::clear()` epoch counters issue `UINT64_MAX` once and throw `std::overflow_error` on later calls before mutating state.
- **Non-copyable tape and bounded capacity:** `Tape` is compile-time non-copyable and non-movable. `Tape(max_nodes, max_entries)` enforces limits in `new_input()`, `AD::assign`, and `naive::Var` without growing backing storage. Mid-path `path_payoff` capacity overflows unwind cleanly and restore prior logical tape state and seeded nonzero prefix adjoints.

### Public `Setup` and Input Validation
- **Invalid `make_setup` and `path_payoff` arguments:** Rejects empty, mismatched, foreign-tape, or non-finite curves; malformed `Setup` invariants (`abs(e_dt) > 1200`, `abs(sdt_exp) > 700`, out-of-range `rate_shift`, noncanonical `q_dt` outside `(0.5, 2.0)`, noncanonical `sdt_man` outside `[0.5, 1.0)`, nonzero primal centered rates when `has_rate_centered` is set, nonzero or active terminal rate suffixes); mismatched `z` span lengths; non-finite draws (`-inf`, `+inf`, `NaN`); and negative or `NaN` strikes across `double`, `AD`, and `naive::Var` with `std::invalid_argument` and unchanged `TapeSnap`.

### Exact Summation, Moneyness Certification, and Rate Sensitivity Recovery
- **`ExactScaledPos` and `ExactSum` tie-breaking:** Verifies single-slab (`2^510 + 2^457 + 1` in all 6 orders), deep-carry (`1 + sum_{j=54..3400} 2^-j + 8*2^-3402` vs `+1*2^-3402` across 3 insertion orders), mixed non-finite latching (`1 + inf`, `1 + NaN`), aliased `add_from(self)` and `subtract_signed`, and wide-gap (`2^(64*10^12) - 1`) single-rounding binary64 conversion.
- **Moneyness sign certification (`certify_moneyness_sign`):** Covers `|delta_i| <= 1.0` across `SmallDelta`, `ScaledRate`, and `ExtremeNearTie` branches. Degree-4 OTM controls emit `CertifiedNonExercise` with exact `0.0` price and zero spot delta on both tapes; `ln(1.5)` and `abs(delta) = 2^-39` emit `CertifiedITM` matching analytic payoffs and deltas; `Inconclusive` `ln(2)` fails closed with `std::overflow_error("mc_asian: payoff exercise sign could not be certified")` and RAII rollback.
- **Adaptive rate-prefix Taylor refinement (`4 -> 8 -> 12 -> 16`):** Recovers cancelling rate-bracket prefixes (`drate[1]`, sub-`denorm_min()` `-2^-1075`, quadratic residual `2^-116`, degree-6 `59*d^6/360`, degree-12 `2.5114471510100982e-105`) to `<= 1e-10..1e-12` relative error on both tapes. Degree-16 exhaustion and uncertified `dd_exp` brackets fail closed with `std::overflow_error("mc_asian: rate sensitivity could not be certified")` and rollback.
- **Extreme scales and empty `Setup::vol` / `Setup::rate` recovery:** Tests `DBL_MAX`, `denorm_min()`, huge-vol/tiny-maturity (`vol = 1e160`, `maturity = 1e-320`), overflowing local vega (`V = 2^1023`), exponent-scaled observations (`1e300 * exp(-800)`, `denorm_min() * exp(+701)`), subnormal ATM/ITM ties, overflowing integrated rates (`exp(-inf) = 0`), negative-overflowing observations (`std::overflow_error` unless cancelled by cumulative log), and cross-role bridged rounding (shared rate+vol, aliased spot+diff).
- **Multi-worker parity and `ExactMeanAcc` reductions:** Verifies 1 vs 2 vs 4 thread parity (`< 1e-12`), concurrent shifted-worker replay (`TapeStats::shifted_workers`, tested under TSan), `merge_mean` exact 64-bit count midpoint ties, unrounded cross-worker `ExactMeanAcc` sums, and `UINT64_MAX` `path_partition` overflow safety.

---

## NC-04: Core 24 Sparse LDLT and ADMM QP Guards

Targets: `qc/sparse.hpp`, `qc/ldl.hpp`, `qc/qp_admm.hpp`.

- **64-bit index wrap and malformed CSC guards:** Rejects `size_t -> idx` wrap at `n + 2^32` (`size_matches_idx`, `Ldl::validate_signs_size`, `Ldl::validate_rhs_size`), malformed CSC/triplets, non-finite `K.x`, invalid `LdlOptions`, and pattern changes (`same-p/diff-i`, `same-i/diff-p`) on already-factored `Ldl` objects without corrupting prior factors.
- **Strong exception safety on allocation and numeric breakdown:** `tests/test_alloc_controls.cpp` sweeps `std::bad_alloc` during `factor()` and verifies the prior factor still solves its nonuniform RHS. Finite-input numeric breakdown (`[[0.5, DBL_MAX], [DBL_MAX, 1]]` across all 4 orderings) and direct KKT assembly overflow (`P = [DBL_MAX]`, `sigma = DBL_MAX`) throw `std::overflow_error` without committing a non-finite factor (`PsdStatus::Inconclusive`, `solve_qp` reports `numerical_failure = true, objective_failure = false, iters = 0`).
- **Move semantics and post-scope refinement:** Moving a factored `Ldl` transfers the factor intact and resets the moved-from instance (`solve()` throws `std::runtime_error`). A swap-matrix oracle verifies residual-monitored refinement after caller matrix scope exit (`< 1e-12`).
- **3-way PSD Hessian check:** Classifies negative curvature (`P = -1`, `P = -5e-10`, saddle `[[1, 1+1e-10], [1+1e-10, 1]]`, `[[0, 1], [1, 1]]`) as `PsdStatus::Indefinite` (`nonconvex = true`), singular rank-1 PSD (`2^30`) as `PsdStatus::Inconclusive`, and SPD/nonnegative-diagonal as `PsdStatus::Psd`.
- **Objective overflow, boundaries, and infeasibility:** Finite-input objective overflow sets `objective_failure = true` and `numerical_failure = true` with verified finite-iterate stopping predicates (cross-architecture CI check on `x86_64` and `arm64`). The `5e154` interior fixture converges with `0 < iters < max_iter`; separated bounds (`x >= 2, x <= -2`) exhaust `max_iter` with exact direct `prim_res > 1.0`.
