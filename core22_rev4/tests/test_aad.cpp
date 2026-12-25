// SPDX-License-Identifier: MIT OR Apache-2.0
// Correctness tests for core 22: AAD gradients against analytic derivatives,
// finite differences with common random numbers, and Black-Scholes formulas.
// Layout revision 2 adds adversarial tests of the identity-segment table, stale / foreign /
// no-tape handles, index limits on the recorder fast path, extreme exponents, cancellation,
// NaN / Inf propagation, the adjoint-carry sweep, complex-step and finite-difference
// cross-checks over every operation, and concurrent tapes. Layout revision 3 adds tests of the
// packed counter, the single-run identity test, the make_input() fast path, the cached-run
// node_id() and sin/cos from one sincos call. `test_aad --digest` prints a bit-level digest of a
// fixed mixed workload for optimization-level determinism checks.
#include <algorithm>
#include <bit>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <numbers>
#include <set>
#include <stdexcept>
#include <thread>
#include <vector>

#include "qc/mc_asian.hpp"

using std::int32_t;
using std::int64_t;
using std::size_t;
using std::uint16_t;
using std::uint32_t;
using std::uint64_t;
using std::uint8_t;
using namespace qc;
using aad::AD;
static int g_fail = 0;
#define CHECK(cond, ...)                                          \
  do {                                                            \
    if (!(cond)) {                                                \
      ++g_fail;                                                   \
      std::printf("FAIL %s:%d: ", __FILE__, __LINE__);            \
      std::printf(__VA_ARGS__);                                   \
      std::printf("\n");                                          \
      if (g_fail > 20) std::exit(1);                              \
    }                                                             \
  } while (0)

static bool close(double a, double b, double tol) {
  if (!std::isfinite(a) || !std::isfinite(b)) return false;
  return std::fabs(a - b) <= tol * std::max(1.0, std::fabs(b));
}

static void test_close_comparator() {
  const double inf = std::numeric_limits<double>::infinity();
  const double nan = std::numeric_limits<double>::quiet_NaN();
  CHECK(!close(1.0, inf, 1e-5) && !close(1.0, -inf, 1e-5), "close accepted infinite reference");
  CHECK(!close(inf, 1.0, 1e-5) && !close(-inf, 1.0, 1e-5), "close accepted infinite candidate");
  CHECK(!close(inf, inf, 1e-5) && !close(-inf, -inf, 1e-5), "close accepted inf==inf");
  CHECK(!close(nan, 1.0, 1e-5) && !close(1.0, nan, 1e-5), "close accepted NaN");
  CHECK(close(10.0, 10.0 + 1e-9, 1e-8), "close rejected valid finite pair");
}

static void test_scalar_rules() {
  aad::Tape tape;
  aad::UseTape use(tape);
  AD x = 1.3, y = 0.7;
  x.make_input(); y.make_input();
  // f = x*y + exp(x)/y - log(y)*sqrt(x) + sin(x*y) + pow(x,3) + 2.5*x - y/4 + x*x
  AD f = x * y + exp(x) / y - log(y) * sqrt(x) + sin(x * y) + pow(x, 3.0) + 2.5 * x - y / 4.0 + x * x;
  const double X = 1.3, Y = 0.7;
  const double fx = Y + std::exp(X) / Y - std::log(Y) * 0.5 / std::sqrt(X) + std::cos(X * Y) * Y + 3 * X * X + 2.5 + 2 * X;
  const double fy = X - std::exp(X) / (Y * Y) - std::sqrt(X) / Y + std::cos(X * Y) * X - 0.25;
  tape.adjoint(f.node()) = 1.0;
  tape.propagate_all();
  CHECK(tape.nodes() == 3, "statement compression: expected 3 nodes (2 inputs + 1), got %zu", tape.nodes());
  CHECK(close(x.adjoint(), fx, 1e-13) && close(y.adjoint(), fy, 1e-13), "df/dx %g vs %g, df/dy %g vs %g",
        x.adjoint(), fx, y.adjoint(), fy);

  // Reduced expression on the operation-level tape, checked against its own analytic derivatives.
  aad::Tape t2;
  aad::UseTape use2(t2);
  aad::naive::Var a = 1.3, b = 0.7;
  a.make_input(); b.make_input();
  aad::naive::Var g = a * b + exp(a) / b + a * a;
  t2.adjoint(g.n) = 1.0;
  t2.propagate_all();
  CHECK(close(t2.adjoint_or_zero(a.n), Y + std::exp(X) / Y + 2 * X, 1e-13), "naive dx");
  CHECK(close(t2.adjoint_or_zero(b.n), X - std::exp(X) / (Y * Y), 1e-13), "naive dy");
}

static void test_compound_and_passive() {
  aad::Tape tape;
  aad::UseTape use(tape);
  AD x = 2.0;
  x.make_input();
  AD c = 5.0;          // passive constant
  AD k = c * 3.0;      // passive expression: must not touch the tape
  CHECK(!k.active() && tape.nodes() == 1, "passive values recorded");
  AD y = x;
  y += x * x;  // y = x + x^2
  y *= 3.0;    // y = 3x + 3x^2
  y -= k;      // constant shift
  y /= x;      // y = 3 + 3x - 15/x
  tape.adjoint(y.node()) = 1.0;
  tape.propagate_all();
  const double want = 3.0 + 15.0 / 4.0;
  CHECK(close(x.adjoint(), want, 1e-13), "compound dx %g vs %g", x.adjoint(), want);

  // Mark / rewind: two sweeps after a rewind must each match exact analytic derivative.
  tape.clear();
  AD u = 0.5;
  u.make_input();
  const auto m = tape.mark();
  const double want_du = std::exp(0.5 * 0.5) * (1.0 + 2.0 * 0.5 * 0.5);  // d/du (u * exp(u^2))
  double first = 0;
  for (int r = 0; r < 2; ++r) {
    AD v = exp(u * u) * u;
    tape.adjoint(v.node()) = 1.0;
    tape.propagate_to(m);
    if (r == 0) {
      first = tape.adjoint_or_zero(u.node());
      CHECK(close(first, want_du, 1e-13), "rewind first sweep %g vs analytic %g", first, want_du);
    }
    tape.rewind(m);
  }
  CHECK(close(tape.adjoint_or_zero(u.node()), 2.0 * want_du, 1e-13),
        "adjoints accumulate across rewinds: %g vs %g", tape.adjoint_or_zero(u.node()), 2.0 * want_du);

  // Power rule edge case: pow(0.0, 0.0) == 1.0 with derivative 0.0 (not NaN).
  tape.clear();
  AD z = 0.0;
  z.make_input();
  AD p0 = pow(z, 0.0);
  tape.adjoint(p0.node()) = 1.0;
  tape.propagate_all();
  CHECK(p0.value() == 1.0 && std::isfinite(z.adjoint()) && z.adjoint() == 0.0,
        "pow(0,0) value=%g adjoint=%g", p0.value(), z.adjoint());
}

static double bs_call(double S, double K, double r, double s, double T) {
  const double d1 = (std::log(S / K) + (r + 0.5 * s * s) * T) / (s * std::sqrt(T)), d2 = d1 - s * std::sqrt(T);
  return S * 0.5 * std::erfc(-d1 / std::sqrt(2.0)) - K * std::exp(-r * T) * 0.5 * std::erfc(-d2 / std::sqrt(2.0));
}

static void test_bs_formula_aad() {
  // Differentiate the closed-form Black-Scholes price itself.
  aad::Tape tape;
  aad::UseTape use(tape);
  AD S = 100, s = 0.2, r = 0.03;
  S.make_input(); s.make_input(); r.make_input();
  const double K = 105, T = 0.75;
  AD d1 = (log(S / K) + (r + 0.5 * s * s) * T) / (s * std::sqrt(T));
  AD d2 = d1 - s * std::sqrt(T);
  AD c = S * ncdf(d1) - K * exp(-(r * T)) * ncdf(d2);
  tape.adjoint(c.node()) = 1.0;
  tape.propagate_all();
  const double h = 1e-5;
  const double dS = (bs_call(100 + h, K, .03, .2, T) - bs_call(100 - h, K, .03, .2, T)) / (2 * h);
  const double dv = (bs_call(100, K, .03, .2 + h, T) - bs_call(100, K, .03, .2 - h, T)) / (2 * h);
  const double dr = (bs_call(100, K, .03 + h, .2, T) - bs_call(100, K, .03 - h, .2, T)) / (2 * h);
  CHECK(close(S.adjoint(), dS, 1e-8) && close(s.adjoint(), dv, 1e-7) && close(r.adjoint(), dr, 1e-7),
        "BS greeks: delta %g/%g vega %g/%g rho %g/%g", S.adjoint(), dS, s.adjoint(), dv, r.adjoint(), dr);
}

static void test_mc_vs_fd() {
  mc::AsianMarket mk;
  mk.vol.assign(12, 0.0); mk.rate.assign(12, 0.0);
  for (int i = 0; i < 12; ++i) { mk.vol[i] = 0.15 + 0.01 * i; mk.rate[i] = 0.02 + 0.001 * i; }
  const uint64_t N = 20000;
  auto g = mc::price_and_greeks<AD>(mk, N, 2);
  auto gn = mc::price_and_greeks<aad::naive::Var>(mk, N, 3);
  const double p0 = mc::price(mk, N, 4);
  CHECK(close(g.price, p0, 1e-12), "AAD price %g vs plain %g", g.price, p0);
  const double h = 1e-6;
  auto bump = [&](auto setter) {
    mc::AsianMarket up = mk, dn = mk;
    setter(up, +h); setter(dn, -h);
    return (mc::price(up, N, 4) - mc::price(dn, N, 4)) / (2 * h);
  };
  const double fd_spot = bump([](mc::AsianMarket& m, double e) { m.spot += e; });
  const double fd_v5 = bump([](mc::AsianMarket& m, double e) { m.vol[5] += e; });
  const double fd_r9 = bump([](mc::AsianMarket& m, double e) { m.rate[9] += e; });
  CHECK(close(g.dspot, fd_spot, 1e-5), "MC delta AAD %g FD %g", g.dspot, fd_spot);
  CHECK(close(g.dvol[5], fd_v5, 1e-5), "MC vega_5 AAD %g FD %g", g.dvol[5], fd_v5);
  CHECK(close(g.drate[9], fd_r9, 1e-5), "MC rho_9 AAD %g FD %g", g.drate[9], fd_r9);
  for (int i = 0; i < 12; ++i)
    CHECK(close(g.dvol[i], gn.dvol[i], 1e-11) && close(g.drate[i], gn.drate[i], 1e-11), "AD vs naive tape at %d", i);
  CHECK(close(g.dspot, gn.dspot, 1e-12), "AD vs naive delta");
}

static void test_mc_european_vs_bs() {
  // One step + average of one = European call: compare with the formula.
  mc::AsianMarket mk;
  mk.spot = 100; mk.strike = 100; mk.maturity = 1.0;
  mk.vol = {0.25}; mk.rate = {0.04};
  const uint64_t N = 400000;
  auto g = mc::price_and_greeks<AD>(mk, N, 4);
  const double S = 100, K = 100, r = 0.04, s = 0.25, T = 1;
  const double d1 = (std::log(S / K) + (r + 0.5 * s * s) * T) / (s * std::sqrt(T));
  const double delta = 0.5 * std::erfc(-d1 / std::sqrt(2.0));
  const double vega = S * std::exp(-0.5 * d1 * d1) / std::sqrt(2.0 * std::numbers::pi) * std::sqrt(T);
  const double price = bs_call(S, K, r, s, T);
  CHECK(std::fabs(g.price - price) < 0.06, "MC price %g vs BS %g", g.price, price);
  CHECK(std::fabs(g.dspot - delta) < 0.004, "MC delta %g vs BS %g", g.dspot, delta);
  CHECK(std::fabs(g.dvol[0] - vega) < 0.25, "MC vega %g vs BS %g", g.dvol[0], vega);
}

static void test_mc_large_rate_zero_strike() {
  // Deterministic edge case: 1 step, T=1, vol=0, rate=1000, strike=0.
  // Exact discounted payoff is spot (100.0), delta=1.0, rho=0.0 without inf*0 NaN.
  mc::AsianMarket mk;
  mk.spot = 100.0; mk.strike = 0.0; mk.maturity = 1.0;
  mk.vol = {0.0}; mk.rate = {1000.0};
  const double p = mc::price(mk, 16, 1);
  auto g = mc::price_and_greeks<AD>(mk, 16, 1);
  auto gn = mc::price_and_greeks<aad::naive::Var>(mk, 16, 1);
  CHECK(close(p, 100.0, 1e-12), "large-rate price %g vs 100", p);
  CHECK(close(g.price, 100.0, 1e-12) && close(g.dspot, 1.0, 1e-12) && close(g.drate[0], 0.0, 1e-12),
        "large-rate AAD price=%g delta=%g rho=%g", g.price, g.dspot, g.drate[0]);
  CHECK(close(gn.price, 100.0, 1e-12) && close(gn.dspot, 1.0, 1e-12) && close(gn.drate[0], 0.0, 1e-12),
        "large-rate naive price=%g delta=%g rho=%g", gn.price, gn.dspot, gn.drate[0]);
}


// ================================================================================================
// Layout revision 2: adversarial tests
// ================================================================================================
template <class F>
static bool throws_logic(F&& f) {
  try { f(); } catch (const std::logic_error&) { return true; } catch (...) { return false; }
  return false;
}
template <class F>
static bool throws_overflow(F&& f) {
  try { f(); } catch (const std::overflow_error&) { return true; } catch (...) { return false; }
  return false;
}
static uint64_t bits(double x) { uint64_t u; std::memcpy(&u, &x, sizeof u); return u; }
static uint64_t mix(uint64_t h, uint64_t v) { h ^= v + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2); return h; }
struct Lcg {
  uint64_t s;
  uint64_t next() { s = s * 6364136223846793005ull + 1442695040888963407ull; return s >> 33; }
  double u01() { return (double(next() & 0xFFFFFF) + 0.5) / double(1 << 24); }
};
// Observable tape state (the comparison a rejected operation must leave unchanged).
struct Snap {
  size_t nodes, entries, bytes, alloc;
  aad::Tape::Capacities caps;
  std::vector<uint64_t> ids;
  std::vector<double> adj;
  bool operator==(const Snap&) const = default;
};
static Snap snap(const aad::Tape& t) {
  Snap s{t.nodes(), t.entries(), t.bytes(), t.allocated_bytes(), t.capacities(), {}, {}};
  for (size_t k = 0; k < s.nodes; ++k) {
    s.ids.push_back(t.node_id(aad::Tape::Node(k)));
    s.adj.push_back(t.adjoint_or_zero(aad::Tape::Node(k)));
  }
  return s;
}

// Differential test of the run-length identity table against a per-node shadow model, through
// random statements, marks, rewinds and clears, across identity-block boundaries, with a second
// tape interleaved so that reserved blocks are NOT adjacent. Checks after every step:
//   every live node reports the identity it was issued with; identities are nonzero, never
//   reissued and disjoint between tapes; a handle to a discarded node is rejected (statement
//   use and adjoint()) without changing the tape; a handle to a surviving node still records.
static void test_identity_segments_vs_shadow_model() {
  aad::Tape ta, tb;
  std::set<uint64_t> ever;  // every identity ever issued on either tape
  ever.insert(ta.uid());
  ever.insert(tb.uid());
  Lcg rng{0x1234567ull};
  struct Live { AD h; };
  std::vector<Live> live;             // handles of tape A's live nodes, by node index
  std::vector<AD> dead;               // handles whose node was discarded
  std::vector<std::pair<aad::Tape::Mark, size_t>> marks;
  size_t issued = 0;
  auto issue = [&](const AD& h, aad::Tape& t) {
    CHECK(h.id() != 0 && ever.insert(h.id()).second, "identity %llu reissued or zero", (unsigned long long)h.id());
    const aad::Tape& other = &t == &ta ? tb : ta;
    CHECK(t.is_live(h.node(), h.id()) && !other.is_live(h.node(), h.id()), "handle provenance");
    ++issued;
  };
  auto check_all = [&](int step) {
    CHECK(ta.nodes() == live.size(), "step %d: node count %zu vs shadow %zu", step, ta.nodes(), live.size());
    for (size_t k = 0; k < live.size() && g_fail == 0; ++k)
      CHECK(ta.node_id(aad::Tape::Node(k)) == live[k].h.id() && ta.is_live(live[k].h.node(), live[k].h.id()),
            "step %d: node %zu identity %llu vs shadow %llu", step, k,
            (unsigned long long)ta.node_id(aad::Tape::Node(k)), (unsigned long long)live[k].h.id());
    CHECK(ta.node_id(aad::Tape::Node(live.size())) == 0, "identity reported beyond the live prefix");
  };
  for (int step = 0; step < 4000 && g_fail == 0; ++step) {
    const uint64_t r = rng.next() % 100;
    if (r < 3) {  // interleave tape B so that A's next identity block is not adjacent
      aad::UseTape ub(tb);
      for (int j = 0; j < 3; ++j) { AD x = 1.0 + j; x.make_input(); issue(x, tb); }
      if (rng.next() % 4 == 0) {
        std::vector<AD> burst(70000);  // push B across a whole identity block
        for (auto& x : burst) { x = 2.0; x.make_input(); }
        for (size_t j = 0; j < burst.size(); j += 9973) issue(burst[j], tb);
        tb.clear();
      }
    }
    aad::UseTape ua(ta);
    if (r < 50 || live.size() < 2) {  // a new input or a statement on live handles
      AD y;
      if (live.size() < 2 || r < 8) {
        y = rng.u01(); y.make_input();
      } else {
        const AD& a = live[rng.next() % live.size()].h;
        const AD& b = live[rng.next() % live.size()].h;
        const AD& c = live[rng.next() % live.size()].h;  // three leaves from arbitrary runs
        y = a * b + c * 0.5 - a;
      }
      issue(y, ta);
      live.push_back({y});
    } else if (r < 60) {
      marks.push_back({ta.mark(), live.size()});
    } else if (r < 85 && !marks.empty()) {  // rewind to a random mark that is still valid
      const size_t mi = rng.next() % marks.size();
      const size_t keep = marks[mi].second;
      if (keep <= live.size()) {
        ta.rewind(marks[mi].first);
        for (size_t k = keep; k < live.size(); ++k) dead.push_back(live[k].h);
        live.resize(keep);
        // marks taken beyond the surviving prefix are now invalid and must be rejected
        std::vector<std::pair<aad::Tape::Mark, size_t>> still;
        for (auto& m : marks) {
          if (m.second <= keep) { still.push_back(m); continue; }
          CHECK(throws_logic([&] { ta.rewind(m.first); }), "discarded mark accepted by rewind()");
        }
        marks.swap(still);
      }
    } else if (r < 87) {
      for (auto& l : live) dead.push_back(l.h);
      live.clear();
      const auto old_marks = marks;
      marks.clear();
      ta.clear();
      for (auto& m : old_marks) CHECK(throws_logic([&] { ta.rewind(m.first); }), "pre-clear mark accepted");
    } else if (r < 96 || live.size() > 200000) {
      // no structural change this step
    } else {  // a long burst that crosses identity-block boundaries
      const size_t n = 20000 + rng.next() % 60000;
      for (size_t j = 0; j < n; ++j) {
        AD x = 0.5; x.make_input();
        if (j % 4099 == 0) issue(x, ta); else ever.insert(x.id());
        live.push_back({x});
      }
    }
    if (step % 37 == 0 || live.size() < 64) check_all(step);
    if (!dead.empty() && step % 11 == 0) {  // stale handles are rejected and change nothing
      const AD& d = dead[rng.next() % dead.size()];
      const Snap before = snap(ta);
      const bool ok = throws_logic([&] { (void)d.adjoint(); }) &&
                      throws_logic([&] { AD z = d * 2.0; (void)z; }) &&
                      (live.empty() || throws_logic([&] { AD z = live[0].h + d; (void)z; })) &&
                      (live.empty() || throws_logic([&] { AD z = d + live.back().h; (void)z; }));
      CHECK(ok && snap(ta) == before, "step %d: stale handle accepted or tape changed by a rejected statement", step);
      if (dead.size() > 4096) dead.erase(dead.begin(), dead.begin() + 2048);
    }
  }
  check_all(-1);
  CHECK(issued > 1000, "identity model test issued too few handles (%zu)", issued);
}

// Handles and marks across mark boundaries, nested tapes, missing tapes and destroyed tapes.
static void test_stale_foreign_and_no_tape() {
  {  // a mark is an identity-run boundary; handles on both sides stay valid until a rewind
    aad::Tape t; aad::UseTape u(t);
    AD a = 2.0, b = 3.0; a.make_input(); b.make_input();
    const auto m1 = t.mark();
    AD c = a * b;
    const auto m2 = t.mark();
    AD d = c + a;                      // leaves from two runs
    const auto m3 = t.mark();
    AD e = d * c + b * a;              // leaves from three runs (two of them older than the newest)
    t.adjoint(e.node()) = 1.0;
    t.propagate_all();
    // e = (ab + a) * ab + ab = a^2 b^2 + a^2 b + ab
    CHECK(close(a.adjoint(), 2 * 2.0 * 9.0 + 2 * 2.0 * 3.0 + 3.0, 1e-14) && close(b.adjoint(), 2 * 4.0 * 3.0 + 4.0 + 2.0, 1e-14),
          "multi-run statement gradient %g %g", a.adjoint(), b.adjoint());
    t.rewind(m3);
    CHECK(throws_logic([&] { AD z = e + 1.0; (void)z; }) && throws_logic([&] { (void)e.adjoint(); }), "rewound handle accepted");
    AD e2 = d * 2.0;                   // reuses e's node index with a new identity
    CHECK(e2.node() == e.node() && e2.id() != e.id() && e2.id() > e.id(), "reused slot must get a new, larger identity");
    CHECK(throws_logic([&] { AD z = e * e2; (void)z; }), "stale handle accepted after slot reuse");
    t.rewind(m2);
    CHECK(throws_logic([&] { t.rewind(m3); }) && throws_logic([&] { t.propagate_to(m3); }), "discarded mark accepted");
    t.rewind(m1); t.rewind(m1);
    CHECK(t.nodes() == 2 && throws_logic([&] { AD z = c + d; (void)z; }), "rewind to first mark");
    aad::Tape::Mark dflt;
    CHECK(throws_logic([&] { t.rewind(dflt); }), "default mark accepted");
  }
  {  // nested tapes: an outer handle is foreign on the inner tape and usable again afterwards
    aad::Tape outer; aad::UseTape uo(outer);
    AD x = 1.5; x.make_input();
    {
      aad::Tape inner; aad::UseTape ui(inner);
      AD y = 2.5; y.make_input();
      const Snap bi = snap(inner), bo = snap(outer);
      CHECK(throws_logic([&] { AD z = x * y; (void)z; }) && throws_logic([&] { AD z = y / x; (void)z; }) &&
                throws_logic([&] { (void)x.adjoint(); }) && throws_logic([&] { x.require_live_if_active(); }),
            "foreign handle accepted on nested tape");
      CHECK(snap(inner) == bi && snap(outer) == bo, "rejected foreign statement changed a tape");
      CHECK(throws_logic([&] { inner.rewind(outer.mark()); }), "foreign mark accepted");
      AD w = y * y;
      inner.adjoint(w.node()) = 1.0; inner.propagate_all();
      CHECK(y.adjoint() == 5.0, "inner tape still records after rejections");
    }
    AD z = x * x;
    outer.adjoint(z.node()) = 1.0; outer.propagate_all();
    CHECK(x.adjoint() == 3.0, "outer tape usable after nested scope");
  }
  {  // no active tape: fail closed for active operands, passive arithmetic stays legal
    AD x = 4.0, keep;
    {
      aad::Tape t; aad::UseTape u(t);
      x.make_input();
      keep = x * 2.0;
    }
    CHECK(aad::Tape::active() == nullptr, "tape still active after scope");
    CHECK(throws_logic([&] { AD z = x + 1.0; (void)z; }) && throws_logic([&] { AD z = keep * keep; (void)z; }) &&
              throws_logic([&] { x += 1.0; }) && throws_logic([&] { (void)x.adjoint(); }) &&
              throws_logic([&] { AD in = 1.0; in.make_input(); }),
          "active operand accepted with no active tape");
    AD p = AD(2.0) * 3.0 + 1.0;
    CHECK(!p.active() && p.value() == 7.0 && x.value() == 4.0, "passive arithmetic without a tape");
  }
  {  // a new tape at the same address rejects every handle and mark of the destroyed one
    alignas(aad::Tape) unsigned char buf[sizeof(aad::Tape)];
    AD old_h; aad::Tape::Mark old_m; const void* old_addr = nullptr;
    {
      auto* t0 = new (buf) aad::Tape();
      old_addr = t0;
      { aad::UseTape u(*t0); old_h = 3.0; old_h.make_input(); AD q = old_h * old_h; old_h = q; old_m = t0->mark(); }
      t0->~Tape();
    }
    auto* t1 = new (buf) aad::Tape();
    struct D { aad::Tape* p; ~D() { p->~Tape(); } } guard{t1};
    aad::UseTape u(*t1);
    AD f = 1.0; f.make_input(); AD g = f * f;
    CHECK(old_addr == t1 && old_h.node() == g.node() && !t1->is_live(old_h.node(), old_h.id()), "address-reuse fixture");
    const Snap before = snap(*t1);
    CHECK(throws_logic([&] { AD z = old_h + f; (void)z; }) && throws_logic([&] { (void)old_h.adjoint(); }) &&
              throws_logic([&] { t1->rewind(old_m); }) && throws_logic([&] { t1->propagate_to(old_m); }) &&
              snap(*t1) == before,
          "destroyed-tape handle or mark accepted at a reused address");
  }
  {  // naive::Var has public fields: a tampered field is rejected by the full check
    aad::Tape t; aad::UseTape u(t);
    aad::naive::Var a = 2.0, b = 3.0; a.make_input(); b.make_input();
    const Snap before = snap(t);
    auto forged = a; forged.id = b.id;
    auto forged2 = a; forged2.tape_uid ^= 1;
    auto forged3 = a; forged3.owner_addr += 8;
    auto forged4 = a; forged4.n = 1;
    CHECK(throws_logic([&] { auto z = forged * b; (void)z; }) && throws_logic([&] { auto z = b + forged2; (void)z; }) &&
              throws_logic([&] { auto z = forged3 * forged3; (void)z; }) && throws_logic([&] { (void)forged4.adjoint(); }) &&
              snap(t) == before,
          "tampered naive::Var accepted");
    auto ok = a * b;
    t.adjoint(ok.n) = 1.0; t.propagate_all();
    CHECK(a.adjoint() == 3.0 && b.adjoint() == 2.0, "naive tape after tamper rejections");
  }
}

// Per-instance index limits are enforced exactly on both recorder paths, before any mutation.
static void test_index_limits_on_recorder_paths() {
  {
    aad::Tape t(1000, 10); aad::UseTape u(t);
    AD a = 1.0, b = 2.0, c = 3.0; a.make_input(); b.make_input(); c.make_input();
    AD s1 = a * b + c, s2 = s1 * a + b, s3 = s2 * b + c;  // 3 + 3 + 3 = 9 entries
    CHECK(t.entries() == 9 && t.nodes() == 6, "entry-limit fixture");
    const Snap full = snap(t);
    CHECK(throws_overflow([&] { AD z = a + b; (void)z; }) && throws_overflow([&] { AD z = a * b * c; (void)z; }) && snap(t) == full,
          "statement beyond the entry limit not rejected or tape changed");
    AD one = s3 * 2.0;  // exactly at the limit
    CHECK(t.entries() == 10 && one.active(), "statement exactly at the entry limit rejected");
    const Snap at = snap(t);
    AD pass = 5.0;       // a passive AD leaf next to an active one: one dependency, still over the limit
    CHECK(throws_overflow([&] { AD z = one + pass; (void)z; }) && throws_overflow([&] { AD z = one * 1.0; (void)z; }) && snap(t) == at,
          "statement beyond the entry limit accepted at the limit");
    AD still_passive = pass * 2.0 + 1.0;  // no dependencies: never limited
    CHECK(!still_passive.active() && snap(t) == at, "passive statement touched a full tape");
    t.adjoint(one.node()) = 1.0; t.propagate_all();
    CHECK(std::isfinite(a.adjoint()), "sweep on a full tape");
  }
  {
    aad::Tape t(5, 1000); aad::UseTape u(t);
    AD a = 1.0, b = 2.0; a.make_input(); b.make_input();
    AD s1 = a * b, s2 = s1 + a, s3 = s2 * s1;
    CHECK(t.nodes() == 5, "node-limit fixture");
    const Snap full = snap(t);
    AD x = 9.0;
    CHECK(throws_overflow([&] { AD z = s3 + a; (void)z; }) && throws_overflow([&] { x.make_input(); }) && !x.active() && snap(t) == full,
          "node limit not enforced or tape changed");
    const auto m = t.mark();
    CHECK(throws_overflow([&] { AD z = s3 * s3; (void)z; }) && snap(t) == full, "node limit after mark()");
    t.rewind(m);
    CHECK(snap(t) == full, "rewind to the tip changed a full tape");
  }
  {  // reserve() pre-sizes storage and changes no logical state
    aad::Tape t; aad::UseTape u(t);
    AD a = 1.0; a.make_input();
    const size_t n0 = t.nodes(), e0 = t.entries(), b0 = t.bytes();
    t.reserve(5000, 20000);
    const auto caps = t.capacities();
    CHECK(t.nodes() == n0 && t.entries() == e0 && t.bytes() == b0 && caps.end >= 5000 && caps.arg >= 20000 && caps.partial >= 20000,
          "reserve() changed logical state or did not reserve");
    AD acc = a;
    for (int i = 0; i < 4000; ++i) acc = acc * 1.0001 + a;
    CHECK(t.capacities() == caps, "recording within reserved storage reallocated");
  }
}

// Extreme exponents, exact cancellation, zero weights in front of infinite partials, NaN / Inf.
static void test_extreme_values_and_nonfinite() {
  aad::Tape t; aad::UseTape u(t);
  auto grad1 = [&](auto f, double x0) {
    t.clear();
    AD x = x0; x.make_input();
    AD y = f(x);
    if (y.active()) { y.adjoint() = 1.0; t.propagate_all(); return x.adjoint(); }
    return 0.0;
  };
  // products across the whole exponent range stay exact powers of two
  CHECK(grad1([](const AD& x) { return x * 1e300 * 1e-300; }, 1e-300) == 1e300 * 1e-300, "1e300 * 1e-300 scaling");
  CHECK(grad1([](const AD& x) { return (x * 0x1p-1000) * 0x1p+1000; }, 3.0) == 1.0, "2^-1000 * 2^+1000 chain rule");
  CHECK(grad1([](const AD& x) { return x * x; }, 1e-300) == 2e-300, "subnormal-range square");
  CHECK(grad1([](const AD& x) { return x * x; }, 1e300) == 2e300, "large square derivative");
  CHECK(std::isinf(grad1([](const AD& x) { return x * x * x; }, 1e300)), "overflowing derivative must be inf, not garbage");
  // exact cancellation: derivative is exactly 1 although the value loses every digit
  CHECK(grad1([](const AD& x) { return (x + 1e16) - 1e16; }, 0.25) == 1.0, "cancellation (x + 1e16) - 1e16");
  // Contributions of ONE statement are added in reverse recording order (rightmost operand
  // first). Pinned here with partials that cancel: ((-1e200 + 1e200) + 1) is exactly 1, the
  // mirrored statement adds ((1 - 1e200) + 1e200) and is exactly 0. Both are deterministic.
  CHECK(grad1([](const AD& x) { return x + (x * 1e200 - x * 1e200); }, 7.0) == 1.0, "cancelling partials (rightmost first)");
  CHECK(grad1([](const AD& x) { return (x * 1e200 - x * 1e200) + x; }, 7.0) == 0.0, "cancelling partials (mirrored order)");
  {  // d/dx (1 - cos x) / x^2 near 0 against the series -x/12 + x^3/180. The primal 1 - cos x
     // carries an absolute rounding error of about 1e-16, amplified by 2 / x^3 = 2e9 in the
     // derivative, so agreement to a few 1e-7 is all the expression itself supports.
    const double x0 = 1e-3;
    const double g = grad1([](const AD& x) { return (1.0 - cos(x)) / (x * x); }, x0);
    CHECK(std::fabs(g - (-x0 / 12.0 + x0 * x0 * x0 / 180.0)) < 1e-6, "(1 - cos x)/x^2 derivative %.17g", g);
  }
  // a zero weight in front of an infinite local partial records an exact zero, never NaN
  CHECK(grad1([](const AD& x) { return max(sqrt(x), 2.0) * 3.0; }, 0.0) == 0.0, "0 * inf partial (inactive max over sqrt(0))");
  {
    t.clear();
    AD x = 0.0; x.make_input();
    AD r = sqrt(x);                 // partial +inf
    AD y = r * 0.0 + x * 2.0;       // adjoint of r is exactly 0: its infinite partial must be skipped
    y.adjoint() = 1.0; t.propagate_all();
    CHECK(x.adjoint() == 2.0, "zero adjoint in front of an infinite partial gave %g", x.adjoint());
  }
  {  // pow(0, 0) keeps derivative 0; abs at 0 uses +1; max ties resolve to the constant branch
    CHECK(grad1([](const AD& x) { return pow(x, 0.0); }, 0.0) == 0.0, "pow(0,0)'");
    CHECK(grad1([](const AD& x) { return abs(x); }, 0.0) == 1.0 && grad1([](const AD& x) { return abs(x); }, -2.0) == -1.0, "abs'");
    CHECK(grad1([](const AD& x) { return max(x, 1.0); }, 1.0) == 0.0 && grad1([](const AD& x) { return max(x, 1.0); }, 1.5) == 1.0, "max'");
  }
  // NaN and Inf propagate as values and as derivatives without exceptions or tape damage
  const double inf = std::numeric_limits<double>::infinity(), nan = std::numeric_limits<double>::quiet_NaN();
  CHECK(std::isnan(grad1([](const AD& x) { return x * x; }, nan)), "NaN input derivative");
  CHECK(std::isinf(grad1([](const AD& x) { return exp(x); }, 800.0)), "exp overflow derivative");
  CHECK(grad1([](const AD& x) { return exp(x); }, -800.0) == 0.0, "exp underflow derivative");
  CHECK(std::isnan(grad1([](const AD& x) { return (x - x) * x; }, inf)), "inf - inf derivative must be NaN");
  {
    t.clear();
    AD x = inf, w = 2.0; x.make_input(); w.make_input();
    AD y = x * 0.0;                 // value NaN, d/dx = 0
    AD z = w * 3.0 + exp(-x);       // exp(-inf) = 0 with derivative -0
    CHECK(std::isnan(y.value()) && z.value() == 6.0, "inf values");
    z.adjoint() = 1.0; t.propagate_all();
    CHECK(w.adjoint() == 3.0 && x.adjoint() == 0.0, "finite gradient next to non-finite statements (%g %g)", w.adjoint(), x.adjoint());
    AD after = w * w;               // the tape still records
    CHECK(after.active() && after.value() == 4.0, "tape unusable after non-finite values");
  }
}

// The reverse sweep carries the previous node's adjoint in a register. Every position of the
// previous node among a statement's operands (leftmost, middle, rightmost, repeated, absent),
// zero adjoints in between and partial sweeps must agree with the operation-level tape.
static void test_sweep_carry_against_operation_tape() {
  Lcg rng{0xC0FFEEull};
  for (int trial = 0; trial < 300 && g_fail == 0; ++trial) {
    const int n_in = 3 + int(rng.next() % 4), n_st = 5 + int(rng.next() % 40);
    std::vector<double> x0(size_t(n_in), 0.0);
    for (auto& v : x0) v = 0.5 + rng.u01();
    std::vector<uint32_t> prog;
    for (int sidx = 0; sidx < n_st; ++sidx) for (int j = 0; j < 4; ++j) prog.push_back(uint32_t(rng.next()));
    auto run = [&](auto mk, auto val) {
      using T = decltype(mk(0.0));
      std::vector<T> v;
      for (double xi : x0) { v.push_back(mk(xi)); }
      for (int sidx = 0; sidx < n_st; ++sidx) {
        const uint32_t* q = &prog[size_t(sidx) * 4];
        const size_t m = v.size();
        // operand picks biased towards the most recent values so that "previous node" hits are common
        auto pick = [&](uint32_t r) -> const T& { return (r % 3 == 0) ? v[m - 1] : (r % 3 == 1 ? v[m - 1 - (r / 3) % std::min<size_t>(m, 3)] : v[(r / 3) % m]); };
        const T& a = pick(q[0]); const T& b = pick(q[1]); const T& c = pick(q[2]);
        T y;
        // every statement is scaled so that values stay O(1) over the whole program
        switch (q[3] % 7) {
          case 0: y = (a * b + c) * 0.3; break;
          case 1: y = (a + b * c - a * 0.25) * 0.3; break;     // repeated operand
          case 2: y = (b * a * a + c * 0.5) * 0.3; break;       // repeated operand in the middle
          case 3: y = (c - a / (b * b + 2.0)) * 0.3; break;
          case 4: y = a * 0.0 + b * 0.5; break;                 // exact-zero partial
          case 5: y = (exp(a * 0.1) * b + c * c) * 0.2; break;
          default: y = (a + b) * 0.4; break;
        }
        v.push_back(y);
      }
      return std::make_pair(v, val);
    };
    std::vector<double> g_ad(size_t(n_in), 0.0), g_nv(size_t(n_in), 0.0), g_part(size_t(n_in), 0.0);
    double v_ad = 0, v_nv = 0;
    {
      aad::Tape t; aad::UseTape u(t);
      auto r = run([](double z) { AD h = z; h.make_input(); return h; }, 0);
      auto& v = r.first;
      v_ad = v.back().value();
      if (v.back().active()) {
        v.back().adjoint() = 1.0; t.propagate_all();
        for (int i = 0; i < n_in; ++i) g_ad[size_t(i)] = v[size_t(i)].adjoint();
        // the same gradient from two partial sweeps split at an arbitrary node
        t.zero_adjoints();
        v.back().adjoint() = 1.0;
        const aad::Tape::Node last = aad::Tape::Node(t.nodes() - 1), mid = aad::Tape::Node(rng.next() % t.nodes());
        t.propagate(last, mid);
        if (mid > 0) t.propagate(mid - 1, 0);
        for (int i = 0; i < n_in; ++i) g_part[size_t(i)] = v[size_t(i)].adjoint();
      }
    }
    {
      aad::Tape t; aad::UseTape u(t);
      auto r = run([](double z) { aad::naive::Var h = z; h.make_input(); return h; }, 0);
      auto& v = r.first;
      v_nv = v.back().v;
      if (v.back().active()) {
        v.back().adjoint() = 1.0; t.propagate_all();
        for (int i = 0; i < n_in; ++i) g_nv[size_t(i)] = t.adjoint_or_zero(v[size_t(i)].n);
      }
    }
    CHECK(close(v_ad, v_nv, 1e-13), "trial %d value %.17g vs %.17g", trial, v_ad, v_nv);
    for (int i = 0; i < n_in; ++i) {
      CHECK(close(g_ad[size_t(i)], g_nv[size_t(i)], 1e-11), "trial %d d/dx%d statement %.17g operation %.17g", trial, i, g_ad[size_t(i)], g_nv[size_t(i)]);
      CHECK(bits(g_ad[size_t(i)]) == bits(g_part[size_t(i)]), "trial %d d/dx%d split sweep differs bitwise", trial, i);
    }
  }
}

// Every differentiable operation against complex-step (where std::complex provides it),
// central finite differences and closed-form derivatives.
template <class T> static T op_mix(const T& x, const T& y) {
  using std::cos; using std::exp; using std::log; using std::sin; using std::sqrt;
  return x * y + exp(x * 0.3) / (y + 2.0) - log(y) * sqrt(x) + sin(x * y) * cos(x - y) - (x - y) / (x + y) + 1.5 * x - y / 4.0;
}
static void test_complex_step_fd_and_analytic() {
  aad::Tape t; aad::UseTape u(t);
  Lcg rng{77};
  for (int trial = 0; trial < 50; ++trial) {
    const double X = 0.3 + 2.0 * rng.u01(), Y = 0.3 + 2.0 * rng.u01();
    t.clear();
    AD x = X, y = Y; x.make_input(); y.make_input();
    AD f = op_mix(x, y);
    f.adjoint() = 1.0; t.propagate_all();
    const double h = 1e-30;
    using C = std::complex<double>;
    const double cx = op_mix(C(X, h), C(Y, 0.0)).imag() / h, cy = op_mix(C(X, 0.0), C(Y, h)).imag() / h;
    CHECK(close(x.adjoint(), cx, 1e-13) && close(y.adjoint(), cy, 1e-13) && close(f.value(), op_mix(X, Y), 1e-15),
          "complex-step: dx %.17g vs %.17g, dy %.17g vs %.17g", x.adjoint(), cx, y.adjoint(), cy);
    const double e = 1e-6;
    const double fx = (op_mix(X + e, Y) - op_mix(X - e, Y)) / (2 * e), fy = (op_mix(X, Y + e) - op_mix(X, Y - e)) / (2 * e);
    CHECK(close(x.adjoint(), fx, 1e-7) && close(y.adjoint(), fy, 1e-7), "finite difference: dx %.12g vs %.12g", x.adjoint(), fx);
  }
  struct Case { const char* name; double x; double want; double got; };
  auto d1 = [&](auto f, double x0) {
    t.clear();
    AD x = x0; x.make_input();
    AD yv = f(x);
    yv.adjoint() = 1.0; t.propagate_all();
    return x.adjoint();
  };
  const double X = 0.7;
  const Case cases[] = {
      {"expm1", X, std::exp(X), d1([](const AD& x) { return expm1(x); }, X)},
      {"pow 2.5", X, 2.5 * std::pow(X, 1.5), d1([](const AD& x) { return pow(x, 2.5); }, X)},
      {"pow -1", X, -1.0 / (X * X), d1([](const AD& x) { return pow(x, -1.0); }, X)},
      {"ncdf", X, std::exp(-0.5 * X * X) / std::sqrt(2.0 * std::numbers::pi), d1([](const AD& x) { return ncdf(x); }, X)},
      {"abs(-x)", X, 1.0, d1([](const AD& x) { return abs(-x) ; }, X)},
      {"max(x, 0.5)", X, 1.0, d1([](const AD& x) { return max(x, 0.5); }, X)},
      {"max(2, x)", X, 0.0, d1([](const AD& x) { return max(2.0, x) + x * 0.0; }, X)},
      {"neg", X, -1.0, d1([](const AD& x) { return -x; }, X)},
      {"x / x", X, 0.0, d1([](const AD& x) { return x / x; }, X)},
      {"compound", X, 2.0 * X * 3.0 - 1.0 / (X * X) * 0.0 + 0.5, d1([](const AD& x) { AD yv = x; yv *= x; yv *= 3.0; yv += x * 0.5; yv -= 1.0; yv /= 1.0; return yv; }, X)},
      {"sqrt(x) * sqrt(x)", X, 1.0, d1([](const AD& x) { return sqrt(x) * sqrt(x); }, X)},
      {"log(exp(x))", X, 1.0, d1([](const AD& x) { return log(exp(x)); }, X)},
      {"sin^2 + cos^2", X, 0.0, d1([](const AD& x) { return sin(x) * sin(x) + cos(x) * cos(x); }, X)},
  };
  for (const Case& c : cases)
    CHECK(std::fabs(c.got - c.want) <= 2e-15 * std::max(1.0, std::fabs(c.want)), "analytic %s: %.17g vs %.17g", c.name, c.got, c.want);
}

// A fixed mixed workload whose gradient bits must not depend on the optimization level
// (-O0 vs -O3 under -ffp-contract=off). Also used by concurrent-tape and digest tests.
static uint64_t mixed_workload_digest(uint64_t seed, std::vector<uint64_t>* ids_out) {
  aad::Tape t; aad::UseTape u(t);
  Lcg rng{seed};
  const size_t n = 24;
  std::vector<AD> x(n);
  for (auto& v : x) { v = 0.5 + rng.u01(); v.make_input(); }
  if (ids_out) for (auto& v : x) ids_out->push_back(v.id());
  std::vector<AD> s(n);
  for (size_t i = 0; i < n; ++i) s[i] = x[i] * x[(i + 1) % n] + exp(x[i] * 0.25) - log(x[(i + 2) % n]);
  const auto m = t.mark();
  uint64_t h = 0xcbf29ce484222325ull;
  for (int path = 0; path < 40; ++path) {
    AD acc = s[size_t(path) % n], prod = x[0];
    for (size_t i = 0; i < n; ++i) {
      const double z = rng.u01() - 0.5;
      acc = acc + s[i] * z + sin(acc * 0.01) * x[i];
      prod = prod * (1.0 + 0.01 * s[i] * z) - acc / (3.0 + x[i] * x[i]);
      if (i % 5 == 0) acc = sqrt(acc * acc + 1.0) + cos(prod * 0.001);
    }
    AD pay = max(acc + prod * 0.01, 0.25) * exp(-(s[1] * 0.01));
    if (ids_out && path == 0) ids_out->push_back(pay.id());
    h = mix(h, bits(pay.value()));
    pay.adjoint() = 1.0;
    t.propagate_to(m);
    t.rewind(m);
  }
  t.propagate(aad::Tape::Node(m.nodes()) - 1, 0);
  for (auto& v : x) h = mix(h, bits(v.adjoint()));
  return h;
}

// Tapes on different threads are independent: concurrent recording, sweeping and rewinding
// gives bit-identical results to a single thread, and identities never collide across threads.
static void test_concurrent_tapes() {
  const unsigned kThreads = 8;
  std::vector<uint64_t> want(kThreads), got(kThreads, 0);
  for (unsigned i = 0; i < kThreads; ++i) want[i] = mixed_workload_digest(1000 + i, nullptr);
  std::vector<std::vector<uint64_t>> ids(kThreads);
  {
    std::vector<std::thread> th;
    for (unsigned i = 0; i < kThreads; ++i)
      th.emplace_back([&, i] {
        uint64_t last = 0;
        for (int rep = 0; rep < 20; ++rep) last = mixed_workload_digest(1000 + i, rep == 0 ? &ids[i] : nullptr);
        got[i] = last;
      });
    for (auto& x : th) x.join();
  }
  std::set<uint64_t> all;
  size_t total = 0;
  for (unsigned i = 0; i < kThreads; ++i) {
    CHECK(got[i] == want[i], "thread %u digest %016llx vs single-thread %016llx", i, (unsigned long long)got[i], (unsigned long long)want[i]);
    for (uint64_t id : ids[i]) { all.insert(id); ++total; }
  }
  CHECK(all.size() == total && !all.count(0), "node identities collided across threads (%zu unique of %zu)", all.size(), total);
}

// Layout revision 3: packed node/entry counter, single-range identity test while the tape has one
// identity run, make_input() fast path, cached-run node_id(), sin/cos from one sincos call.
static void test_revision3_hot_path() {
  {  // sin / cos: value within 2 ulp of the C library, derivative = the other function
    const double xs[] = {0.0, -0.0, 1e-300, 0.25, -0.7, 1.0, 1.5707963267948966, 3.141592653589793, -2.5, 10.0, 123.456, -1e4, 1e6};
    for (const double x0 : xs) {
      aad::Tape t;
      aad::UseTape u(t);
      AD x = x0;
      x.make_input();
      AD s = sin(x), c = cos(x);
      const double es = std::fabs(s.value() - std::sin(x0)), ec = std::fabs(c.value() - std::cos(x0));
      CHECK(es <= 2.0 * std::numeric_limits<double>::epsilon() * std::max(1.0, std::fabs(std::sin(x0))) &&
                ec <= 2.0 * std::numeric_limits<double>::epsilon() * std::max(1.0, std::fabs(std::cos(x0))),
            "sin/cos(%g) value error %.3g / %.3g", x0, es, ec);
      CHECK(std::signbit(s.value()) == std::signbit(std::sin(x0)) || s.value() != 0.0, "sin(%g) sign of zero", x0);
      t.adjoint(s.node()) = 1.0;
      t.propagate_all();
      const double ds = x.adjoint();
      t.zero_adjoints();
      t.adjoint(c.node()) = 1.0;
      t.propagate_all();
      const double dc = x.adjoint();
      CHECK(ds == c.value() && dc == -s.value(), "sin/cos(%g) derivatives %.17g %.17g vs %.17g %.17g", x0, ds, dc, c.value(), -s.value());
    }
    aad::Tape t;
    aad::UseTape u(t);
    AD n = std::numeric_limits<double>::quiet_NaN(), i = std::numeric_limits<double>::infinity();
    n.make_input();
    i.make_input();
    CHECK(std::isnan(sin(n).value()) && std::isnan(cos(n).value()) && std::isnan(sin(i).value()) && std::isnan(cos(i).value()),
          "sin/cos of NaN / Inf must be NaN");
  }
  {  // packed counter + make_input fast path across an identity block boundary (one run, consecutive ids)
    aad::Tape t;
    aad::UseTape u(t);
    std::vector<AD> v(70000);
    for (auto& x : v) { x = 1.0; x.make_input(); }
    bool consecutive = true;
    for (size_t k = 1; k < v.size() && consecutive; ++k) consecutive = v[k].id() == v[k - 1].id() + 1 && v[k].node() == aad::Tape::Node(k);
    CHECK(consecutive && t.nodes() == v.size() && t.entries() == 0, "inputs across an identity block are not one consecutive run");
    AD y = v[0] * v[69999] + v[35000];  // leaves from both ends of the run: single-range fast path
    CHECK(t.nodes() == v.size() + 1 && t.entries() == 3 && y.id() == v.back().id() + 1, "statement on a single run");
    t.adjoint(y.node()) = 1.0;
    t.propagate_all();
    CHECK(v[0].adjoint() == 1.0 && v[69999].adjoint() == 1.0 && v[35000].adjoint() == 1.0, "single-run gradient");
  }
  {  // cached older run: node_id() and statements on pre-mark handles after rewinds
    aad::Tape t;
    aad::UseTape u(t);
    AD a = 2.0, b = 3.0;
    a.make_input();
    b.make_input();
    AD ab = a * b;
    const auto m = t.mark();
    AD stale;
    for (int rep = 0; rep < 3; ++rep) {
      AD z = ab * a + b;  // old-run leaves (a, b, ab) recorded after the mark
      CHECK(t.node_id(a.node()) == a.id() && t.node_id(ab.node()) == ab.id() && t.node_id(z.node()) == z.id(),
            "node_id of cached-run / newest-run nodes");
      t.adjoint(z.node()) = 1.0;
      t.propagate_to(m);
      if (rep == 1) stale = z;
      t.rewind(m);
      CHECK(t.nodes() == 3 && t.entries() == 2, "rewind restored the packed counter");
    }
    CHECK(throws_logic([&] { AD w = stale * a; (void)w; }), "stale post-mark handle accepted after rewind");
    const size_t e0 = t.entries();
    AD w = ab + a;  // the next statement after a rewind still records exactly two dependencies
    CHECK(t.entries() == e0 + 2 && w.id() > stale.id(), "statement after rewind");
  }
}

// Layout revision 4: expressions capture each AD operand as a Leaf and copy field by field.
static_assert(QC_AAD_LAYOUT_REVISION == 4 && QC_AAD_LAYOUT_PATCH == 4, "these tests describe layout revision 4, patch 4");
static void test_revision4_expression_capture() {
  {  // an expression object keeps the operands it was built from, also after they are reassigned
    aad::Tape t;
    aad::UseTape u(t);
    AD x = 3.0, y = 5.0;
    x.make_input();
    y.make_input();
    const auto nx = x.node(), ny = y.node();
    const auto e = x * y + exp(x / y);  // holds x, y as they are now
    const auto e2 = e;                  // copy of a nested expression
    x = 100.0;                          // passive now
    y = y * 2.0;                        // a different node now
    const AD z = e, w = e2;
    const double q = std::exp(3.0 / 5.0);
    CHECK(z.value() == 15.0 + q && w.value() == z.value(), "captured value %.17g", z.value());
    for (const AD* r : {&z, &w}) {
      t.zero_adjoints();
      t.adjoint(r->node()) = 1.0;
      t.propagate_all();
      CHECK(close(t.adjoint(nx), 5.0 + q / 5.0, 1e-14) && close(t.adjoint(ny), 3.0 - q * 3.0 / 25.0, 1e-14),
            "captured derivatives %.17g %.17g", t.adjoint(nx), t.adjoint(ny));
    }
  }
  {  // assigning one expression object to another replaces every operand
    aad::Tape t;
    aad::UseTape u(t);
    AD a = 2.0, b = 7.0;
    a.make_input();
    b.make_input();
    auto e = sin(a * 3.0) - a / b;
    e = sin(b * 0.5) - b / a;
    const AD z = e;
    CHECK(close(z.value(), std::sin(3.5) - 3.5, 1e-14), "assigned expression value %.17g", z.value());
    t.adjoint(z.node()) = 1.0;
    t.propagate_all();
    CHECK(close(a.adjoint(), 7.0 / 4.0, 1e-14) && close(b.adjoint(), 0.5 * std::cos(3.5) - 0.5, 1e-14),
          "assigned expression derivatives %.17g %.17g", a.adjoint(), b.adjoint());
  }
  {  // a captured operand is checked when the statement is recorded, not when it was captured
    aad::Tape t;
    aad::UseTape u(t);
    AD x = 1.5;
    x.make_input();
    const auto m = t.mark();
    AD y = x * 2.0;
    const auto stale = x * y;
    const auto live = x * 4.0;
    t.rewind(m);
    const size_t nodes = t.nodes(), entries = t.entries();
    CHECK(throws_logic([&] { AD z = stale; (void)z; }), "expression over a rewound node accepted");
    CHECK(t.nodes() == nodes && t.entries() == entries, "a rejected captured expression changed the tape");
    const AD ok = live;
    CHECK(ok.value() == 6.0 && t.nodes() == nodes + 1, "live captured expression refused");
    aad::Tape other;
    aad::UseTape uo(other);
    CHECK(throws_logic([&] { AD z = live; (void)z; }), "expression over another tape's node accepted");
    CHECK(other.nodes() == 0 && other.entries() == 0, "a foreign captured expression changed the tape");
  }
}

// Patch 1: the identity test of a leaf is a branch per identity run, and new adjoints are zeroed
// with memset. Every leaf position of a three-leaf statement sees a handle of the newest run, of
// the cached older run, of a run before that, and a handle that was rewound away.
static void test_patch1_identity_runs_and_zeroing() {
  aad::Tape t;
  aad::UseTape u(t);
  AD a = 2.0;
  a.make_input();  // oldest run
  (void)t.mark();
  AD b = 3.0;
  b.make_input();  // cached older run
  const auto m = t.mark();
  AD gone = 5.0;
  gone.make_input();  // newest run, rewound below
  const AD gone2 = gone * b;
  t.rewind(m);
  AD c = 7.0;
  c.make_input();  // newest run; its identity lies above those of `gone` and `gone2`
  CHECK(c.node() == gone.node() && c.id() > gone2.id(), "the rewound identities must lie between the runs");
  const AD* const h[5] = {&a, &b, &c, &gone, &gone2};
  size_t accepted = 0, rejected = 0;
  for (int i = 0; i < 5; ++i)
    for (int j = 0; j < 5; ++j)
      for (int k = 0; k < 5; ++k) {
        const size_t nodes = t.nodes(), entries = t.entries();
        const AD &x = *h[i], &y = *h[j], &z = *h[k];
        if (i > 2 || j > 2 || k > 2) {
          CHECK(throws_logic([&] { AD w = x * y + z; (void)w; }), "rewound handle accepted at (%d %d %d)", i, j, k);
          CHECK(t.nodes() == nodes && t.entries() == entries, "a rejected statement changed the tape");
          ++rejected;
          continue;
        }
        const AD w = x * y + z;
        CHECK(t.nodes() == nodes + 1 && t.entries() == entries + 3, "live statement (%d %d %d) recorded wrongly", i, j, k);
        t.zero_adjoints();
        t.adjoint(w.node()) = 1.0;
        t.propagate_all();
        double want[3] = {0.0, 0.0, 0.0};
        want[k] += 1.0;
        want[j] += x.value();
        want[i] += y.value();
        CHECK(a.adjoint() == want[0] && b.adjoint() == want[1] && c.adjoint() == want[2], "gradient of (%d %d %d)", i, j, k);
        ++accepted;
      }
  CHECK(accepted == 27 && rejected == 98, "covered %zu accepted and %zu rejected statements", accepted, rejected);
  for (int n : {1, 2, 7, 8, 9, 64, 201}) {  // reused slots start from +0.0, also after nonzero sweeps
    const auto base = t.mark();
    for (int pass = 0; pass < 2; ++pass) {
      AD s = c * 1.5;
      for (int i = 1; i < n; ++i) s = s * -1.25 + b;
      for (aad::Tape::Node k = c.node() + 1; k <= s.node(); ++k)
        if (size_t(k) >= t.nodes() - size_t(n)) {
          const double v = t.adjoint(k);
          CHECK(v == 0.0 && !std::signbit(v), "reused adjoint slot %d is %g", int(k), v);
        }
      s.adjoint() = 1.0;
      t.propagate_to(base);
      t.rewind(base);
    }
  }
}

// Patch 1: operands from several identity runs. Some runs continue the numbering of the run before
// them, others start after identities that were rewound away, and only one older run is cached.
static void test_patch1_operands_of_many_runs() {
  aad::Tape t;
  aad::UseTape u(t);
  std::vector<AD> h;
  const auto add = [&](int n) {
    for (int i = 0; i < n; ++i) {
      AD x = double(h.size()) + 2.0;
      x.make_input();
      h.push_back(x);
    }
  };
  const auto gap = [&](int n) {  // uses up n identities and gives the nodes back
    const auto m = t.mark();
    for (int i = 0; i < n; ++i) (void)AD(h[0] * 2.0);
    t.rewind(m);
  };
  add(2);
  (void)t.mark();
  add(3);  // continues the first run
  gap(5);
  add(2);
  (void)t.mark();
  add(1);  // continues the third run
  gap(1);
  add(2);
  gap(4);
  add(1);  // newest run
  const size_t n = h.size();
  for (size_t i = 0; i < n; ++i) CHECK(size_t(h[i].node()) == i, "input %zu is node %d", i, int(h[i].node()));
  size_t covered = 0;
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < n; ++j)
      for (size_t k = 0; k < n; ++k) {
        const AD w = h[i] * h[j] + h[k];
        t.zero_adjoints();
        t.adjoint(w.node()) = 1.0;
        t.propagate_all();
        for (size_t q = 0; q < n; ++q) {
          const double want = (q == k ? 1.0 : 0.0) + (q == j ? h[i].value() : 0.0) + (q == i ? h[j].value() : 0.0);
          CHECK(h[q].adjoint() == want, "statement (%zu %zu %zu): adjoint of input %zu is %g, not %g", i, j, k, q, h[q].adjoint(), want);
        }
        ++covered;
      }
  CHECK(n == 11 && covered == 1331, "covered %zu statements on %zu inputs", covered, n);
}

// Patch 2: a handle is its value, identity and node index, and a statement that mixes active and
// passive AD operands skips the storage and limit step when the recorder's room test already holds.
// The same program written with plain doubles in place of the passive handles takes the other path
// of the recorder, so both must record the same nodes, dependencies and bits and stop at the same
// statement when a per-instance limit is reached.
static_assert(sizeof(AD) == 24, "a handle is one value, one identity and one node index");
struct MixedRun {
  std::vector<uint64_t> bits_seen;
  size_t nodes = 0, entries = 0;
  int stopped_at = -1;
  bool operator==(const MixedRun&) const = default;
};
template <class P>
static MixedRun mixed_operands_run(uint64_t seed, int statements, int mark_at, size_t max_nodes, size_t max_entries) {
  aad::Tape t(max_nodes, max_entries); aad::UseTape u(t);
  Lcg rng{seed};
  MixedRun out;
  std::vector<AD> v(4);
  for (auto& x : v) { x = 0.5 + rng.u01(); x.make_input(); }
  aad::Tape::Mark m = t.mark();
  size_t want_nodes = t.nodes(), want_entries = t.entries();
  for (int i = 0; i < statements; ++i) {
    if (i == mark_at) m = t.mark();
    const uint64_t r = rng.next();
    const P p(0.25 + rng.u01()), q(0.25 + rng.u01());
    const AD& a = v[size_t(r % v.size())];
    const AD& b = v[v.size() - 1 - size_t((r >> 16) % 3)];
    size_t n_act = 0;
    const Snap before = snap(t);
    try {
      AD y;
      switch ((r >> 32) % 6) {
        case 0: n_act = 1; y = p * a; break;
        case 1: n_act = 1; y = a * p + q; break;
        case 2: n_act = 2; y = (p + a * b) * 0.5; break;
        case 3: n_act = 2; y = (a * p + q * b) * 0.5; break;
        case 4: n_act = 3; y = (a * p + b * q + exp(a * -0.1)) * 0.3; break;
        default: n_act = 1; y = p * q + a * 0.5; break;
      }
      ++want_nodes; want_entries += n_act;
      CHECK(want_nodes <= max_nodes && want_entries <= max_entries, "statement %d accepted beyond a limit", i);
      CHECK(t.nodes() == want_nodes && t.entries() == want_entries && y.active(), "statement %d recorded %zu nodes, %zu entries", i, t.nodes(), t.entries());
      CHECK(t.is_live(y.node(), y.id()) && y.node() == aad::Tape::Node(want_nodes - 1), "statement %d returned a wrong handle", i);
      v.push_back(y);
      out.bits_seen.push_back(bits(y.value()));
    } catch (const std::overflow_error&) {
      CHECK(want_nodes + 1 > max_nodes || want_entries + n_act > max_entries, "statement %d rejected below the limits", i);
      CHECK(snap(t) == before, "rejected statement %d changed the tape", i);
      out.stopped_at = i;
      break;
    }
  }
  out.nodes = t.nodes(); out.entries = t.entries();
  v.back().adjoint() = 1.0;
  t.propagate_to(m);
  for (size_t k = t.nodes(); k-- > 0;) out.bits_seen.push_back(bits(t.adjoint(aad::Tape::Node(k))));
  t.propagate(aad::Tape::Node(m.nodes()) - 1, 0);
  for (int i = 0; i < 4; ++i) out.bits_seen.push_back(bits(v[size_t(i)].adjoint()));
  return out;
}
static void test_patch2_passive_operands_and_handles() {
  Lcg rng{2026};
  int stopped = 0;
  for (int trial = 0; trial < 400 && g_fail == 0; ++trial) {
    const uint64_t seed = rng.next();
    const int n = 1 + int(rng.next() % 400), mark_at = int(rng.next() % 400);
    const bool limited = trial % 2 == 1;
    const size_t max_nodes = limited ? 5 + size_t(rng.next() % 300) : 100000, max_entries = limited ? 4 + size_t(rng.next() % 500) : 100000;
    const MixedRun handles = mixed_operands_run<AD>(seed, n, mark_at, max_nodes, max_entries);
    const MixedRun doubles = mixed_operands_run<double>(seed, n, mark_at, max_nodes, max_entries);
    CHECK(handles == doubles, "trial %d: passive handles and plain doubles recorded different tapes", trial);
    stopped += handles.stopped_at >= 0;
  }
  CHECK(stopped > 50, "limit fixture reached a limit only %d times", stopped);
  {  // one live operand never vouches for a stale or foreign one, and a passive one hides neither
    aad::Tape t, other;
    AD foreign; { aad::UseTape uo(other); foreign = 2.0; foreign.make_input(); }
    aad::UseTape u(t);
    AD x = 1.5, pass = 0.5; x.make_input();
    const auto m = t.mark();
    AD dead = x * 2.0;
    t.rewind(m);
    AD y = x * 3.0;
    CHECK(dead.node() == y.node() && dead.id() != y.id(), "reused node index fixture");
    const Snap before = snap(t);
    CHECK(throws_logic([&] { AD z = pass * dead; (void)z; }) && throws_logic([&] { AD z = pass * x + dead; (void)z; }) &&
              throws_logic([&] { AD z = dead * pass + y; (void)z; }) && throws_logic([&] { AD z = pass * foreign; (void)z; }) &&
              throws_logic([&] { AD z = foreign + y * pass; (void)z; }) && throws_logic([&] { (void)dead.adjoint(); }) &&
              throws_logic([&] { (void)foreign.adjoint(); }) && throws_logic([&] { (void)pass.adjoint(); }) && snap(t) == before,
          "stale or foreign operand next to a passive one accepted");
    AD c = y, d; d = c; d = *&d;  // copies carry the same three fields
    CHECK(d.id() == y.id() && d.node() == y.node() && bits(d.value()) == bits(y.value()) && d.active(), "copy of a live handle");
    d = pass;
    CHECK(!d.active() && d.id() == 0 && d.node() == aad::Tape::kPassive && d.value() == 0.5, "copy of a passive handle");
  }
}

// Patch 3: wide statements that call a math library function and mix active and passive operands
// are recorded in place. The reference is the same statement with every operand active.
[[gnu::noinline]] static AD wide_statement(int shape, const AD* x) {
  switch (shape) {
    case 0: return x[0] * exp(x[1] - 0.5 * x[2] * x[2] + x[2] * x[3]);                    // 6 operands
    case 1: return x[0] * log(x[1]) + x[2] * x[3];                                        // 4
    case 2: return sin(x[0] * x[1]) * cos(x[2]) - x[3] / (x[4] + 1.5);                    // 5
    case 3: return x[0] * x[1] * pow(x[2] + x[3], 1.5) + ncdf(x[4]) * x[5];               // 6
    default: return -(expm1(x[0] * 0.25) * x[1] - sqrt(abs(x[2])) * max(x[3], 0.75)) + x[4] * x[5] * 2.0;  // 6
  }
}
static void test_patch3_wide_mixed_statements() {
  static constexpr int kOperands[5] = {4, 4, 5, 6, 6};  // distinct operands of each shape
  static constexpr int kDeps[5][6] = {{1, 1, 3, 1, 0, 0}, {1, 1, 1, 1, 0, 0}, {1, 1, 1, 1, 1, 0}, {1, 1, 1, 1, 1, 1}, {1, 1, 1, 1, 1, 1}};
  constexpr double inf = std::numeric_limits<double>::infinity(), nan = std::numeric_limits<double>::quiet_NaN();
  static const double kSpecial[] = {0.0, -0.0, 1.0, -1.0, 5e-324, -5e-324, 1e-310, 1e308, -1e308, inf, -inf, nan, 800.0, -800.0};
  const auto same = [](double a, double b) { return (std::isnan(a) && std::isnan(b)) || bits(a) == bits(b); };
  Lcg rng{31};
  for (int i = 0; i < 200000 && g_fail == 0; ++i) {  // the zero-weight rule, on every kind of bit pattern
    const auto pick = [&] { const uint64_t r = rng.next(); return r % 3 == 0 ? kSpecial[(r >> 8) % std::size(kSpecial)] : std::bit_cast<double>(rng.next() ^ (rng.next() << 32)); };
    const double w = pick(), p = pick(), want = w == 0.0 ? 0.0 : w * p;
    CHECK(same(aad::chain_weight(w, p), want), "chain_weight(%a, %a)", w, p);
  }
  for (int shape = 0; shape < 5; ++shape)
    for (int trial = 0; trial < 60 && g_fail == 0; ++trial) {
      const int n = kOperands[shape];
      double val[6];
      for (double& a : val) a = trial < 20 ? 0.25 + rng.u01() : kSpecial[size_t(rng.next() % std::size(kSpecial))];
      double ref[6] = {}, ref_value = 0.0;
      for (int mask = (1 << n) - 1; mask >= 0; --mask) {  // all operands active first: the reference
        aad::Tape t; aad::UseTape u(t);
        AD x[6], spare = 1.0;
        if (trial % 4 != 0) t.reserve(64, 64);       // storage and an open identity run: the room test holds,
        spare.make_input();                          //   so the statement is recorded in place even when all operands are passive
        for (int i = 0; i < n; ++i) { x[i] = val[i]; if (i % 2 == 0 && (mask >> i & 1)) x[i].make_input(); }
        if (trial % 3 != 0) (void)t.mark();          // operands of two identity runs
        for (int i = 1; i < n; i += 2) if (mask >> i & 1) x[i].make_input();
        if (trial % 3 == 2) (void)t.mark();          // three runs: one operand run is not cached
        if (trial % 2 == 1) spare.make_input();
        const size_t nodes = t.nodes(), entries = t.entries();
        size_t live = 0;
        for (int i = 0; i < n; ++i) if (mask >> i & 1) live += size_t(kDeps[shape][i]);
        AD y = wide_statement(shape, x);
        CHECK(y.active() == (mask != 0) && t.nodes() == nodes + (mask != 0) && t.entries() == entries + live,
              "shape %d mask %d recorded %zu nodes, %zu dependencies", shape, mask, t.nodes() - nodes, t.entries() - entries);
        if (mask) { CHECK(t.is_live(y.node(), y.id()), "shape %d mask %d handle", shape, mask); y.adjoint() = 1.0; t.propagate(y.node()); }
        if (mask == (1 << n) - 1) { ref_value = y.value(); for (int i = 0; i < n; ++i) ref[i] = x[i].adjoint(); }
        CHECK(same(y.value(), ref_value), "shape %d mask %d value", shape, mask);
        for (int i = 0; i < n; ++i)
          if (mask >> i & 1) CHECK(same(x[i].adjoint(), ref[i]), "shape %d mask %d d/dx%d %a, expected %a", shape, mask, i, x[i].adjoint(), ref[i]);
      }
    }
  {  // exact limits: three live dependencies of six operands fit three free slots, not two
    for (size_t room = 0; room <= 6; ++room) {
      aad::Tape t(100, 1 + room); aad::UseTape u(t);
      AD x[4];
      for (int i = 0; i < 4; ++i) x[i] = 0.5 + 0.1 * i;
      x[0].make_input();
      AD a = x[0] * 2.0; x[2] = a;
      x[0] = 1.25;  // passive again: only x[2], used three times, is live
      const Snap before = snap(t);
      if (room >= 3) { AD y = wide_statement(0, x); CHECK(t.entries() == 4 && y.active(), "room %zu rejected", room); }
      else CHECK(throws_overflow([&] { AD y = wide_statement(0, x); (void)y; }) && snap(t) == before, "room %zu accepted", room);
    }
  }
  {  // stale and foreign operands and a missing tape are rejected before the tape is touched
    aad::Tape t, other;
    AD foreign; { aad::UseTape uo(other); foreign = 2.0; foreign.make_input(); }
    AD x[4] = {1.0, 0.5, 0.25, 0.75};
    CHECK(!wide_statement(0, x).active(), "passive statement without a tape");
    {
      aad::UseTape u(t);
      x[1].make_input();
      const auto m = t.mark();
      const AD dead = x[1] * 2.0;
      t.rewind(m);
      const AD y = x[1] * 3.0;
      const Snap before = snap(t);
      for (int i = 0; i < 4; ++i)
        for (const AD& bad : {dead, foreign}) {
          AD z[4] = {x[0], x[1], x[2], y};
          z[i] = bad;
          CHECK(throws_logic([&] { AD r = wide_statement(0, z); (void)r; }) && snap(t) == before, "operand %d: stale or foreign handle accepted", i);
        }
    }
    CHECK(throws_logic([&] { AD r = wide_statement(0, x); (void)r; }), "active operand without a tape");
  }
}

// Patch 4: the room test at the top of the entry range, pow with exponents beyond 2^53, and
// expressions whose captured operands cannot be edited.
template <class E> concept OpenOperands = requires(E e) { e.l; } || requires(E e) { e.a; } || requires(E e) { e.n; } || requires(E e) { e.id; };
static_assert(!OpenOperands<decltype(std::declval<AD&>() * 2.0)> && !OpenOperands<decltype(sin(std::declval<AD&>()))> && !OpenOperands<aad::Leaf>,
              "a captured operand must not be editable");

static void test_patch4_limits_and_large_exponents() {
  // The packed sum of the recorder must accept a statement only if its dependencies fit below 2^32.
  constexpr uint64_t kTop = aad::Tape::kMaxEntries;
  int accepted_beyond = 0, rejected_in_range = 0;
  std::vector<uint64_t> sizes = {0, 1, 4095, 4096, uint64_t(1) << 31, kTop - 8193, kTop - 8192, kTop - 8191};
  for (uint64_t e = kTop - 4100; e <= kTop; ++e) sizes.push_back(e);
  for (const uint64_t e : sizes) {
    const uint64_t key = aad::Tape::packed_room_key(e, kTop);
    for (uint64_t k = 1; k <= aad::Tape::kFastLeafCap; ++k) {
      for (const uint64_t nodes : {uint64_t(1), uint64_t(aad::Tape::kMaxNodes) - 1}) {
        const bool pass = ((e << 32) | nodes) + ((k << 32) | 1u) <= key;
        accepted_beyond += pass && e + k > kTop;
        rejected_in_range += !pass && e + k <= kTop - aad::Tape::kFastLeafCap;
      }
    }
  }
  CHECK(accepted_beyond == 0, "%d statements beyond the entry limit pass the room test", accepted_beyond);
  CHECK(rejected_in_range == 0, "%d statements in the fast range fail the room test", rejected_in_range);

  auto grad1 = [](auto f, double x0) {
    aad::Tape t; aad::UseTape u(t);
    AD x = x0; x.make_input();
    AD y = f(x);
    y.adjoint() = 1.0; t.propagate_all();
    return x.adjoint();
  };
  // x^k with even k: the derivative at x < 0 is negative for k > 0 and positive for k < 0.
  for (const double k : {4.0, 1e15, 0x1p53, 0x1p53 + 2, 0x1p54, 0x1p60, -4.0, -1e15, -0x1p53, -0x1p53 - 2, -0x1p54}) {
    const double d = grad1([k](const AD& x) { return pow(x, k); }, -1.0);
    CHECK(d == -k, "d/dx pow(x, %g) at -1 is %g", k, d);
    CHECK(grad1([k](const AD& x) { return pow(x, k); }, 1.0) == k, "d/dx pow(x, %g) at 1", k);
  }
  CHECK(grad1([](const AD& x) { return pow(x, 0x1p53 - 1); }, -1.0) == 0x1p53 - 1, "largest odd exponent");
  CHECK(grad1([](const AD& x) { return pow(x, 0x1p54); }, -0.5) == 0.0, "underflowed power");
  CHECK(grad1([](const AD& x) { return pow(x, 0x1p54); }, -2.0) == -std::numeric_limits<double>::infinity(), "overflowed power");
  CHECK(grad1([](const AD& x) { return pow(x, 0x1p54); }, 0.0) == 0.0, "power at zero");
  // The ends of the range: k * a^(k-1) with odd k - 1.
  constexpr double kInf = std::numeric_limits<double>::infinity();
  for (const double k : {0x1p53, 0x1p53 + 2, 0x1p54, 0x1p60}) {
    CHECK(grad1([k](const AD& x) { return pow(x, k); }, -kInf) == -kInf, "d/dx pow(x, %g) at -infinity", k);
    CHECK(grad1([k](const AD& x) { return pow(x, k); }, kInf) == kInf, "d/dx pow(x, %g) at infinity", k);
    CHECK(grad1([k](const AD& x) { return pow(x, k); }, -0.0) == 0.0, "d/dx pow(x, %g) at -0", k);
    CHECK(grad1([k](const AD& x) { return pow(x, -k); }, -kInf) == 0.0, "d/dx pow(x, %g) at -infinity", -k);
    CHECK(grad1([k](const AD& x) { return pow(x, -k); }, -0.0) == kInf, "d/dx pow(x, %g) at -0", -k);
    CHECK(grad1([k](const AD& x) { return pow(x, -k); }, 0.0) == -kInf, "d/dx pow(x, %g) at 0", -k);
  }
}

int main(int argc, char** argv) {
  if (argc == 2 && std::strcmp(argv[1], "--digest") == 0) {
    std::printf("core22 aad digest %016llx %016llx %016llx\n", (unsigned long long)mixed_workload_digest(1, nullptr),
                (unsigned long long)mixed_workload_digest(2, nullptr), (unsigned long long)mixed_workload_digest(3, nullptr));
    return 0;
  }
  if (argc != 1) {
    std::fprintf(stderr, "usage: test_aad [--digest]\n");
    return 2;
  }
  test_close_comparator();
  test_scalar_rules();
  test_compound_and_passive();
  test_bs_formula_aad();
  test_mc_vs_fd();
  test_mc_european_vs_bs();
  test_mc_large_rate_zero_strike();
  test_identity_segments_vs_shadow_model();
  test_stale_foreign_and_no_tape();
  test_index_limits_on_recorder_paths();
  test_extreme_values_and_nonfinite();
  test_sweep_carry_against_operation_tape();
  test_complex_step_fd_and_analytic();
  test_concurrent_tapes();
  test_revision3_hot_path();
  test_revision4_expression_capture();
  test_patch1_identity_runs_and_zeroing();
  test_patch1_operands_of_many_runs();
  test_patch2_passive_operands_and_handles();
  test_patch3_wide_mixed_statements();
  test_patch4_limits_and_large_exponents();
  if (g_fail) { std::printf("%d failures\n", g_fail); return 1; }
  std::printf("core22 aad: all tests passed\n");
  return 0;
}
