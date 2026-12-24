// core24_finish.cpp: exact-residual finishing of an FP64 primal-dual point (v6.15).
//
// Problem form (qpsolvers):  min 0.5 x'Px + q'x   s.t.  Gx <= h,  Ax = b,  lb <= x <= ub.
//
// With absolute tolerances such as 1e-9 and an objective of 1e7 or more, one unit in the last
// place of the objective is already larger than the tolerance. A point whose residuals are at the
// rounding floor then still fails the duality-gap test, although FP64 points that pass it exist
// next to it. This stage looks for such a point. It keeps every residual and the gap in
// double-double arithmetic, so a move of a single coordinate by a few ulps is evaluated without
// rounding noise, and it moves one coordinate at a time:
//
//   repair  coordinate moves that bring rows of the primal and dual residual under the tolerance;
//   trim    one or a few moves that cancel the remaining gap, chosen so that every residual they
//           touch keeps its tolerance and the rounding step of the move is finer than the gap
//           tolerance.
//
// Nothing is accepted on trust: the metrics are recomputed from the problem data at the end and
// the caller's vectors are overwritten only when the exact score improves.
#include "core24_finish.h"

#include "qc/ldl.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

namespace {
using qc::sp::DoubleDouble;
using qc::sp::dd_add;
using qc::sp::dd_add_d;
using qc::sp::dd_two_prod;

using Clock = std::chrono::steady_clock;
constexpr double kInf = std::numeric_limits<double>::infinity();

inline double val(DoubleDouble a) { return a.hi + a.lo; }
inline void acc(DoubleDouble& s, double a, double b) { s = dd_add(s, dd_two_prod(a, b)); }
inline void acc_dd(DoubleDouble& s, DoubleDouble a, double b) {
  s = dd_add(s, dd_two_prod(a.hi, b));
  s = dd_add(s, dd_two_prod(a.lo, b));
}
inline double ulp(double v) {
  v = std::fabs(v);
  return std::nextafter(v, kInf) - v;
}

// Double-double products are exact only for moderate magnitudes, so larger data is refused.
constexpr double kMaxMagnitude = 1e60;
inline bool usable(double v) { return std::fabs(v) <= kMaxMagnitude; }  // false for NaN
bool usable(const double* v, int32_t n) { return std::all_of(v, v + n, [](double a) { return usable(a); }); }

bool usable_csc(int32_t cols, int32_t rows, const int32_t* p, const int32_t* i, const double* x) {
  if (!p || p[0] != 0) return false;
  for (int32_t j = 0; j < cols; ++j) if (p[j + 1] < p[j]) return false;
  if (p[cols] == 0) return true;
  if (!i || !x) return false;
  for (int32_t k = 0; k < p[cols]; ++k) if (i[k] < 0 || i[k] >= rows) return false;
  return usable(x, p[cols]);
}

Clock::time_point deadline_after(double seconds) {
  const double s = seconds > 0 ? std::min(seconds, 1e6) : 1e6;  // 0, negative and NaN mean no limit
  return Clock::now() + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(s));
}

struct Mat {  // compressed columns (or rows, for the transpose)
  std::vector<int32_t> p, i;
  std::vector<double> x;
};

Mat transpose(const Mat& M, int32_t cols, int32_t rows) {
  Mat T;
  T.p.assign(size_t(rows) + 1, 0);
  for (int32_t r : M.i) ++T.p[size_t(r) + 1];
  for (int32_t r = 0; r < rows; ++r) T.p[size_t(r) + 1] += T.p[size_t(r)];
  T.i.resize(M.i.size());
  T.x.resize(M.x.size());
  std::vector<int32_t> w(T.p.begin(), T.p.end() - 1);
  for (int32_t j = 0; j < cols; ++j)
    for (int32_t k = M.p[size_t(j)]; k < M.p[size_t(j) + 1]; ++k) {
      const int32_t d = w[size_t(M.i[size_t(k)])]++;
      T.i[size_t(d)] = j;
      T.x[size_t(d)] = M.x[size_t(k)];
    }
  return T;
}

struct Finisher {
  int32_t n = 0, mg = 0, m = 0;
  Mat P, M, R;                // P full symmetric (columns); M = [G; A] by columns; R = M by rows
  std::vector<double> q, rhs, lb, ub;
  std::vector<double> x, w, zb;  // w = [z; y]
  std::vector<DoubleDouble> px, rd, rr;
  DoubleDouble gap{0.0, 0.0};
  double tp = 0, td = 0, tg = 0;
  uint64_t rng = 0x9e3779b97f4a7c15ULL;

  uint64_t next() {
    rng ^= rng << 13;
    rng ^= rng >> 7;
    rng ^= rng << 17;
    return rng;
  }

  double box_bound(int32_t j) const {
    const double z = zb[size_t(j)];
    return z > 0.0 ? ub[size_t(j)] : (z < 0.0 ? lb[size_t(j)] : 0.0);
  }

  void recompute() {
    px.assign(size_t(n), {0.0, 0.0});
    rd.assign(size_t(n), {0.0, 0.0});
    rr.assign(size_t(m), {0.0, 0.0});
    gap = {0.0, 0.0};
    for (int32_t i = 0; i < m; ++i) rr[size_t(i)] = {-rhs[size_t(i)], 0.0};
    for (int32_t j = 0; j < n; ++j) {
      const double xj = x[size_t(j)];
      DoubleDouble s{0.0, 0.0};
      for (int32_t k = P.p[size_t(j)]; k < P.p[size_t(j) + 1]; ++k) acc(s, P.x[size_t(k)], x[size_t(P.i[size_t(k)])]);
      px[size_t(j)] = s;
      acc_dd(gap, s, xj);
      acc(gap, q[size_t(j)], xj);
      s = dd_add_d(s, q[size_t(j)]);
      for (int32_t k = M.p[size_t(j)]; k < M.p[size_t(j) + 1]; ++k) {
        const size_t r = size_t(M.i[size_t(k)]);
        acc(s, M.x[size_t(k)], w[r]);
        acc(rr[r], M.x[size_t(k)], xj);
      }
      s = dd_add_d(s, zb[size_t(j)]);
      rd[size_t(j)] = s;
      if (zb[size_t(j)] != 0.0) acc(gap, box_bound(j), zb[size_t(j)]);
    }
    for (int32_t i = 0; i < m; ++i)
      if (w[size_t(i)] != 0.0) acc(gap, rhs[size_t(i)], w[size_t(i)]);
  }

  double row_viol(int32_t i, double r) const { return i < mg ? std::max(0.0, r) : std::fabs(r); }
  double box_viol(int32_t j, double xj) const {
    return std::max(0.0, std::max(lb[size_t(j)] - xj, xj - ub[size_t(j)]));
  }

  void metrics(double out[4]) const {
    double pr = 0, dr = 0;
    // std::max would drop a NaN, and the products behind the residuals are exact only for moderate values.
    bool finite = std::isfinite(val(gap)) && usable(x.data(), n) && usable(w.data(), m) && usable(zb.data(), n);
    for (int32_t i = 0; i < m; ++i) {
      const double v = val(rr[size_t(i)]);
      finite = finite && std::isfinite(v);
      pr = std::max(pr, row_viol(i, v));
    }
    for (int32_t j = 0; j < n; ++j) {
      const double v = val(rd[size_t(j)]);
      finite = finite && std::isfinite(v) && std::isfinite(x[size_t(j)]);
      pr = std::max(pr, box_viol(j, x[size_t(j)]));
      dr = std::max(dr, std::fabs(v));
    }
    out[0] = pr;
    out[1] = dr;
    out[2] = std::fabs(val(gap));
    out[3] = finite ? std::max(pr / tp, std::max(dr / td, out[2] / tg)) : kInf;
  }

  // ---- moves: v_new is an FP64 value, the step d = v_new - v_old is exact for the small steps used
  void move_x(int32_t j, double xn) {
    const double xo = x[size_t(j)];
    const DoubleDouble d = dd_add({xn, 0.0}, {-xo, 0.0});
    if (val(d) == 0.0) return;
    // gap: 2 d (Px)_j + P_jj d^2 + q_j d
    const DoubleDouble pj = px[size_t(j)];
    acc_dd(gap, pj, 2.0 * d.hi);
    acc_dd(gap, pj, 2.0 * d.lo);
    acc(gap, q[size_t(j)], d.hi);
    acc(gap, q[size_t(j)], d.lo);
    for (int32_t k = P.p[size_t(j)]; k < P.p[size_t(j) + 1]; ++k) {
      const size_t r = size_t(P.i[size_t(k)]);
      const double v = P.x[size_t(k)];
      if (int32_t(r) == j) acc(gap, v * d.hi, d.hi);
      DoubleDouble e = dd_two_prod(v, d.hi);
      e = dd_add(e, dd_two_prod(v, d.lo));
      px[r] = dd_add(px[r], e);
      rd[r] = dd_add(rd[r], e);
    }
    for (int32_t k = M.p[size_t(j)]; k < M.p[size_t(j) + 1]; ++k) {
      const size_t r = size_t(M.i[size_t(k)]);
      acc(rr[r], M.x[size_t(k)], d.hi);
      acc(rr[r], M.x[size_t(k)], d.lo);
    }
    x[size_t(j)] = xn;
  }
  void move_zb(int32_t j, double zn) {
    const double bd = box_bound(j);
    const DoubleDouble d = dd_add({zn, 0.0}, {-zb[size_t(j)], 0.0});
    rd[size_t(j)] = dd_add(rd[size_t(j)], d);
    acc(gap, bd, d.hi);
    acc(gap, bd, d.lo);
    zb[size_t(j)] = zn;
  }
  bool absorbs(int32_t j) const { return zb[size_t(j)] != 0.0; }
  void absorb(int32_t j) {  // put the dual residual of a bound-active column into its multiplier
    const double zo = zb[size_t(j)];
    if (zo == 0.0) return;
    const double zn = zo - val(rd[size_t(j)]);
    if (zn != zo && (zn > 0.0) == (zo > 0.0) && zn != 0.0) move_zb(j, zn);
  }
  void move_w(int32_t i, double wn) {
    const DoubleDouble d = dd_add({wn, 0.0}, {-w[size_t(i)], 0.0});
    if (val(d) == 0.0) return;
    acc(gap, rhs[size_t(i)], d.hi);
    acc(gap, rhs[size_t(i)], d.lo);
    w[size_t(i)] = wn;
    for (int32_t k = R.p[size_t(i)]; k < R.p[size_t(i) + 1]; ++k) {
      const int32_t j = R.i[size_t(k)];
      acc(rd[size_t(j)], R.x[size_t(k)], d.hi);
      acc(rd[size_t(j)], R.x[size_t(k)], d.lo);
      absorb(j);
    }
  }

  // Largest step of sign sg that keeps every touched residual inside theta * tolerance.
  double room_x(int32_t j, double sg, double theta) const {
    double t = kInf;
    const double xj = x[size_t(j)];
    if (sg > 0 && std::isfinite(ub[size_t(j)])) t = std::min(t, ub[size_t(j)] + theta * tp - xj);
    if (sg < 0 && std::isfinite(lb[size_t(j)])) t = std::min(t, xj - lb[size_t(j)] + theta * tp);
    for (int32_t k = P.p[size_t(j)]; k < P.p[size_t(j) + 1] && t > 0; ++k) {
      const double c = P.x[size_t(k)] * sg, r = val(rd[size_t(P.i[size_t(k)])]);
      if (c == 0.0 || absorbs(P.i[size_t(k)])) continue;
      t = std::min(t, (c > 0 ? theta * td - r : theta * td + r) / std::fabs(c));
    }
    for (int32_t k = M.p[size_t(j)]; k < M.p[size_t(j) + 1] && t > 0; ++k) {
      const double c = M.x[size_t(k)] * sg, r = val(rr[size_t(M.i[size_t(k)])]);
      if (c == 0.0) continue;
      if (c > 0) t = std::min(t, (theta * tp - r) / c);
      else if (M.i[size_t(k)] >= mg) t = std::min(t, (theta * tp + r) / -c);
    }
    return t;
  }
  double room_w(int32_t i, double sg, double theta) const {
    double t = kInf;
    const double wi = w[size_t(i)];
    if (i < mg) {
      if (wi <= 0.0) return 0.0;
      if (sg < 0) t = 0.5 * wi;
    }
    for (int32_t k = R.p[size_t(i)]; k < R.p[size_t(i) + 1] && t > 0; ++k) {
      const int32_t j = R.i[size_t(k)];
      const double c = R.x[size_t(k)] * sg, r = val(rd[size_t(j)]);
      if (c == 0.0) continue;
      if (absorbs(j)) t = std::min(t, 0.5 * std::fabs(zb[size_t(j)]) / std::fabs(c));
      else t = std::min(t, (c > 0 ? theta * td - r : theta * td + r) / std::fabs(c));
    }
    return t;
  }
  double sens_x(int32_t j) const {
    DoubleDouble s = dd_add_d({2.0 * px[size_t(j)].hi, 2.0 * px[size_t(j)].lo}, q[size_t(j)]);
    for (int32_t k = P.p[size_t(j)]; k < P.p[size_t(j) + 1]; ++k) {
      const int32_t r = P.i[size_t(k)];
      if (absorbs(r)) acc(s, -box_bound(r), P.x[size_t(k)]);
    }
    return val(s);
  }
  double sens_w(int32_t i) const {
    DoubleDouble s{rhs[size_t(i)], 0.0};
    for (int32_t k = R.p[size_t(i)]; k < R.p[size_t(i) + 1]; ++k) {
      const int32_t j = R.i[size_t(k)];
      if (absorbs(j)) acc(s, -box_bound(j), R.x[size_t(k)]);
    }
    return val(s);
  }

  struct Cand {
    int32_t id;     // x_j: j; w_i: n + i
    double s;       // d gap / d v
    double reach;   // largest gap change inside the residual budget
    double grain;   // gap change of one ulp
  };

  void apply(int32_t id, double step) {
    if (id < n) move_x(id, x[size_t(id)] + step);
    else move_w(id - n, w[size_t(id - n)] + step);
    if (id < n) {
      for (int32_t k = P.p[size_t(id)]; k < P.p[size_t(id) + 1]; ++k) absorb(P.i[size_t(k)]);
    }
  }

  // Move a few random coordinates by a few ulps inside the residual budget. The exact gap this
  // creates is cancelled by the trim that follows; the point is a different FP64 representative.
  void jiggle(double theta, uint32_t pick) {
    const int32_t want = std::min(n + m, int32_t(4) << (pick % 12));  // from a few coordinates to all
    const int32_t tries = 4 * want + 64;
    int32_t done = 0;
    for (int32_t t = 0; t < tries && done < want; ++t) {
      const int32_t id = int32_t(next() % uint64_t(n + m));
      const bool isx = id < n;
      const double v = isx ? x[size_t(id)] : w[size_t(id - n)];
      if (v == 0.0 || (isx && lb[size_t(id)] == ub[size_t(id)])) continue;
      if (isx && (v == lb[size_t(id)] || v == ub[size_t(id)])) continue;
      const double sg = (next() & 1) ? 1.0 : -1.0;
      const double room = 0.25 * (isx ? room_x(id, sg, theta) : room_w(id - n, sg, theta));
      const double step = std::min(room, std::ldexp(double(1 + next() % 64), int((pick / 12) % 4) * 4) * ulp(v));
      if (!(step >= ulp(v))) continue;
      apply(id, sg * step);
      ++done;
    }
  }

  // Cancel the gap. `pick` selects among equally valid moves, so different values give different
  // points, all inside the tolerances.
  bool trim(double theta, double target, uint32_t pick, Clock::time_point deadline) {
    std::vector<Cand> c;
    if (pick > 0) jiggle(theta, pick);
    for (int round = 0; round < 40; ++round) {
      const double g = val(gap);
      if (std::fabs(g) <= target && (round > 0 || pick == 0)) return true;
      if (Clock::now() > deadline) return false;
      const double need = std::fabs(g) <= target ? 0.0 : std::fabs(g);
      c.clear();
      double best_reach = 0.0;
      int32_t best_id = -1;
      double best_s = 0.0;
      for (int32_t id = 0; id < n + m; ++id) {
        if (id % 64 == 63 && Clock::now() > deadline) return false;
        const bool isx = id < n;
        const double v = isx ? x[size_t(id)] : w[size_t(id - n)];
        if (isx && lb[size_t(id)] == ub[size_t(id)]) continue;
        const double s = isx ? sens_x(id) : sens_w(id - n);
        if (s == 0.0 || !std::isfinite(s)) continue;
        const double sg = (g > 0) == (s > 0) ? -1.0 : 1.0;
        const double room = isx ? room_x(id, sg, theta) : room_w(id - n, sg, theta);
        if (!(room > 0.0)) continue;
        const double cap = std::min(room, 1e-3 * std::max(1.0, std::fabs(v)));
        const double reach = cap * std::fabs(s), grain = ulp(v) * std::fabs(s);
        if (cap < ulp(v)) continue;
        if (reach > best_reach) { best_reach = reach; best_id = id; best_s = s; }
        if (reach >= need && 0.5 * grain <= target) c.push_back({id, s, reach, grain});
      }
      if (!c.empty()) {
        // Prefer moves that use little of the residual budget.
        const size_t keep = std::min<size_t>(c.size(), 256);
        std::partial_sort(c.begin(), c.begin() + long(keep), c.end(), [](const Cand& a, const Cand& b) {
          return a.reach != b.reach ? a.reach > b.reach : a.id < b.id;
        });
        const Cand& k = c[pick % keep];
        double step = -g / k.s;
        if (pick > 0) {  // offset inside the target: another representative of the same solution
          const double u = double(next() % 2001) / 1000.0 - 1.0;
          step += 0.5 * u * std::min(target, 0.5 * k.reach) / std::fabs(k.s);
        }
        apply(k.id, step);
        if (std::fabs(val(gap)) <= target) return true;
        pick = pick / uint32_t(keep);
        continue;
      }
      if (best_id < 0 || !(best_reach > 0.05 * target)) return false;
      apply(best_id, -(g > 0 ? 1.0 : -1.0) * std::min(std::fabs(g), 0.9 * best_reach) / best_s);
    }
    return std::fabs(val(gap)) <= target;
  }

  // ---- repair: bring residual entries under theta * tol by coordinate moves of a few ulps
  static double pen(double r, double lim) {
    const double t = std::fabs(r) / lim;
    return t <= 1.0 ? 0.0 : (t - 1.0) * (t - 1.0) + (t - 1.0);
  }
  double delta_x(int32_t j, double d, double theta) const {
    double s = pen(box_viol(j, x[size_t(j)] + d), theta * tp) - pen(box_viol(j, x[size_t(j)]), theta * tp);
    for (int32_t k = P.p[size_t(j)]; k < P.p[size_t(j) + 1]; ++k) {
      const int32_t r = P.i[size_t(k)];
      if (absorbs(r)) continue;
      const double o = val(rd[size_t(r)]);
      s += pen(o + P.x[size_t(k)] * d, theta * td) - pen(o, theta * td);
    }
    for (int32_t k = M.p[size_t(j)]; k < M.p[size_t(j) + 1]; ++k) {
      const int32_t r = M.i[size_t(k)];
      const double o = val(rr[size_t(r)]);
      s += pen(row_viol(r, o + M.x[size_t(k)] * d), theta * tp) - pen(row_viol(r, o), theta * tp);
    }
    return s;
  }
  double delta_w(int32_t i, double d, double theta) const {
    if (i < mg && w[size_t(i)] + d <= 0.0) return kInf;
    double s = 0.0;
    for (int32_t k = R.p[size_t(i)]; k < R.p[size_t(i) + 1]; ++k) {
      const int32_t j = R.i[size_t(k)];
      if (absorbs(j) && std::fabs(zb[size_t(j)]) > 2.0 * std::fabs(R.x[size_t(k)] * d)) continue;
      const double o = val(rd[size_t(j)]);
      s += pen(o + R.x[size_t(k)] * d, theta * td) - pen(o, theta * td);
    }
    return s;
  }
  // One pass over the violated entries. Returns true when none is left.
  bool repair(double theta, int max_pass, Clock::time_point deadline) {
    std::vector<int32_t> bad;
    for (int pass = 0; pass < max_pass; ++pass) {
      bad.clear();
      for (int32_t j = 0; j < n; ++j) absorb(j);
      for (int32_t j = 0; j < n; ++j)
        if (std::fabs(val(rd[size_t(j)])) > theta * td) bad.push_back(j);
      for (int32_t i = 0; i < m; ++i)
        if (row_viol(i, val(rr[size_t(i)])) > theta * tp) bad.push_back(n + i);
      if (bad.empty()) return true;
      if (Clock::now() > deadline) return false;
      bool moved = false, late = false;
      uint32_t tried = 0;
      for (int32_t id : bad) {
        double best = -1e-9, bd = 0.0;
        int32_t bid = -1;
        const auto consider = [&](int32_t cid, double coef, double r) {
          if (++tried % 16 == 0 && Clock::now() > deadline) late = true;
          if (late || coef == 0.0) return;
          const bool isx = cid < n;
          if (isx && lb[size_t(cid)] == ub[size_t(cid)]) return;
          if (!isx && cid - n < mg && w[size_t(cid - n)] <= 0.0) return;
          const double v = isx ? x[size_t(cid)] : w[size_t(cid - n)];
          const double full = -r / coef, u = ulp(v);
          for (double f : {full, 0.5 * full, full > 0 ? u : -u, full > 0 ? 2 * u : -2 * u}) {
            const double d = (v + f) - v;
            if (d == 0.0) continue;
            const double e = isx ? delta_x(cid, d, theta) : delta_w(cid - n, d, theta);
            if (e < best) { best = e; bd = d; bid = cid; }
          }
        };
        if (id < n) {
          const double r = val(rd[size_t(id)]);
          if (std::fabs(r) <= theta * td) continue;
          for (int32_t k = M.p[size_t(id)]; k < M.p[size_t(id) + 1]; ++k) consider(n + M.i[size_t(k)], M.x[size_t(k)], r);
          for (int32_t k = P.p[size_t(id)]; k < P.p[size_t(id) + 1]; ++k) consider(P.i[size_t(k)], P.x[size_t(k)], r);
        } else {
          const double r = val(rr[size_t(id - n)]);
          if (row_viol(id - n, r) <= theta * tp) continue;
          for (int32_t k = R.p[size_t(id - n)]; k < R.p[size_t(id - n) + 1]; ++k) consider(R.i[size_t(k)], R.x[size_t(k)], r);
        }
        if (late) return false;
        if (bid >= 0) {
          apply(bid, bd);
          moved = true;
        }
      }
      if (!moved) return false;
    }
    return false;
  }
};

void append_block(Mat& M, int32_t n, int32_t mg, const int32_t* Gp, const int32_t* Gi, const double* Gx,
                  int32_t ma, const int32_t* Ap, const int32_t* Ai, const double* Ax) {
  M.p.assign(size_t(n) + 1, 0);
  for (int32_t j = 0; j < n; ++j) {
    if (mg > 0)
      for (int32_t k = Gp[j]; k < Gp[j + 1]; ++k)
        if (Gx[k] != 0.0) { M.i.push_back(Gi[k]); M.x.push_back(Gx[k]); }
    if (ma > 0)
      for (int32_t k = Ap[j]; k < Ap[j + 1]; ++k)
        if (Ax[k] != 0.0) { M.i.push_back(mg + Ai[k]); M.x.push_back(Ax[k]); }
    M.p[size_t(j) + 1] = int32_t(M.i.size());
  }
}

// The solver reads the upper triangle of P; so does this stage.
void symmetric_from_upper(Mat& S, int32_t n, const int32_t* Pp, const int32_t* Pi, const double* Px) {
  Mat U;
  U.p.assign(size_t(n) + 1, 0);
  for (int32_t j = 0; j < n; ++j) {
    if (Pp)
      for (int32_t k = Pp[j]; k < Pp[j + 1]; ++k)
        if (Pi[k] <= j && Px[k] != 0.0) { U.i.push_back(Pi[k]); U.x.push_back(Px[k]); }
    U.p[size_t(j) + 1] = int32_t(U.i.size());
  }
  const Mat L = transpose(U, n, n);
  S.p.assign(size_t(n) + 1, 0);
  for (int32_t j = 0; j < n; ++j) {
    for (int32_t k = U.p[size_t(j)]; k < U.p[size_t(j) + 1]; ++k) { S.i.push_back(U.i[size_t(k)]); S.x.push_back(U.x[size_t(k)]); }
    for (int32_t k = L.p[size_t(j)]; k < L.p[size_t(j) + 1]; ++k)
      if (L.i[size_t(k)] != j) { S.i.push_back(L.i[size_t(k)]); S.x.push_back(L.x[size_t(k)]); }
    S.p[size_t(j) + 1] = int32_t(S.i.size());
  }
}

}  // namespace

struct Core24Finisher {
  Finisher f;
  std::vector<double> x0, w0, zb0;  // repaired base point; every variant starts from it
  double base[4] = {0, 0, 0, 0};
  bool repaired = false;
};

extern "C" {

Core24Finisher* core24_finish_open(
    int32_t n, const int32_t* Pp, const int32_t* Pi, const double* Px, const double* q,
    int32_t m_g, const int32_t* Gp, const int32_t* Gi, const double* Gx, const double* h,
    int32_t m_a, const int32_t* Ap, const int32_t* Ai, const double* Ax, const double* b,
    const double* lb, const double* ub, double tol_primal, double tol_dual, double tol_gap,
    double time_limit_s, const double* x, const double* z, const double* y, const double* z_box) {
  if (n <= 0 || m_g < 0 || m_a < 0 || !q || !x || !(tol_primal > 0) || !(tol_dual > 0) || !(tol_gap > 0)) return nullptr;
  if (!usable(q, n) || !usable(x, n) || (z_box && !usable(z_box, n))) return nullptr;
  if (Pp && !usable_csc(n, n, Pp, Pi, Px)) return nullptr;
  if (m_g > 0) {
    if (!h || !usable_csc(n, m_g, Gp, Gi, Gx) || (z && !usable(z, m_g))) return nullptr;
    for (int32_t i = 0; i < m_g; ++i) if (!usable(h[i]) && !(h[i] >= 1e20)) return nullptr;
  }
  if (m_a > 0 && (!b || !usable_csc(n, m_a, Ap, Ai, Ax) || !usable(b, m_a) || (y && !usable(y, m_a)))) return nullptr;
  for (int32_t j = 0; j < n; ++j) {
    if (lb && !usable(lb[j]) && !(lb[j] <= -1e20)) return nullptr;  // a huge bound means no bound
    if (ub && !usable(ub[j]) && !(ub[j] >= 1e20)) return nullptr;
  }
  try {
    auto owner = std::make_unique<Core24Finisher>();
    Core24Finisher* c = owner.get();
    Finisher& f = c->f;
    f.n = n; f.mg = m_g; f.m = m_g + m_a;
    f.tp = tol_primal; f.td = tol_dual; f.tg = tol_gap;
    symmetric_from_upper(f.P, n, Pp, Pi, Px);
    append_block(f.M, n, m_g, Gp, Gi, Gx, m_a, Ap, Ai, Ax);
    f.R = transpose(f.M, n, f.m);
    f.q.assign(q, q + n);
    f.rhs.resize(size_t(f.m));
    f.w.assign(size_t(f.m), 0.0);
    for (int32_t i = 0; i < m_g; ++i) { f.rhs[size_t(i)] = h[i]; if (z) f.w[size_t(i)] = std::max(0.0, z[i]); }
    for (int32_t i = 0; i < m_a; ++i) { f.rhs[size_t(m_g + i)] = b[i]; if (y) f.w[size_t(m_g + i)] = y[i]; }
    for (int32_t i = 0; i < m_g; ++i)  // a disabled row carries no multiplier and no residual
      if (!(f.rhs[size_t(i)] < 1e20)) { f.w[size_t(i)] = 0.0; f.rhs[size_t(i)] = 1e300; }
    f.lb.assign(size_t(n), -kInf);
    f.ub.assign(size_t(n), kInf);
    f.zb.assign(size_t(n), 0.0);
    f.x.assign(x, x + n);
    for (int32_t j = 0; j < n; ++j) {
      if (lb && lb[j] > -1e20) f.lb[size_t(j)] = lb[j];
      if (ub && ub[j] < 1e20) f.ub[size_t(j)] = ub[j];
      if (z_box) {
        const double v = z_box[j];
        if ((v > 0 && std::isfinite(f.ub[size_t(j)])) || (v < 0 && std::isfinite(f.lb[size_t(j)]))) f.zb[size_t(j)] = v;
      }
    }
    f.recompute();
    f.metrics(c->base);
    c->x0 = f.x; c->w0 = f.w; c->zb0 = f.zb;
    const auto dl = deadline_after(time_limit_s);
    if (std::max(c->base[0] / f.tp, c->base[1] / f.td) >= 0.9) {
      f.repair(0.8, 400, dl);
      f.recompute();
      double mt[4];
      f.metrics(mt);
      if (std::max(mt[0] / f.tp, mt[1] / f.td) < std::max(c->base[0] / f.tp, c->base[1] / f.td)) {
        c->x0 = f.x; c->w0 = f.w; c->zb0 = f.zb;
        std::memcpy(c->base, mt, sizeof(mt));
      }
    }
    return owner.release();
  } catch (...) {
    return nullptr;
  }
}

int32_t core24_finish_variant(Core24Finisher* c, int32_t variant, double time_limit_s,
                              double* x, double* z, double* y, double* z_box, double* out_metrics) {
  if (!c || !x) return 0;
  try {
    Finisher& f = c->f;
    f.x = c->x0; f.w = c->w0; f.zb = c->zb0;
    f.rng = 0x9e3779b97f4a7c15ULL ^ (uint64_t(uint32_t(variant)) * 0xbf58476d1ce4e5b9ULL);
    f.recompute();
    const auto dl = deadline_after(time_limit_s);
    f.trim(0.9, 0.4 * f.tg, uint32_t(variant), dl);
    f.recompute();
    double mt[4];
    f.metrics(mt);
    if (out_metrics) std::memcpy(out_metrics, mt, sizeof(mt));
    std::memcpy(x, f.x.data(), size_t(f.n) * sizeof(double));
    if (z && f.mg > 0) std::memcpy(z, f.w.data(), size_t(f.mg) * sizeof(double));
    if (y && f.m > f.mg) std::memcpy(y, f.w.data() + f.mg, size_t(f.m - f.mg) * sizeof(double));
    if (z_box) std::memcpy(z_box, f.zb.data(), size_t(f.n) * sizeof(double));
    return mt[3] < 1.0 ? 1 : 0;
  } catch (...) {
    return 0;
  }
}

void core24_finish_close(Core24Finisher* c) { delete c; }

}  // extern "C"
