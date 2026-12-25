// SPDX-License-Identifier: MIT OR Apache-2.0
// wstiger-cpp-kernels bench_sota: library-free reference executable.
//   primal    plain-double evaluation of F (timed; the "price only" cost of the workload)
//   cs        full complex-step gradient: dF/dx_k = Im F(x + i h e_k) / h, h = 1e-30
//   csdir     complex-step directional derivatives along `dirs` deterministic random directions
//             (one complex evaluation each): writes the directions and the derivatives so a
//             verifier can test g . d for any gradient g of a large instance
//   analytic  hand-written adjoint in plain doubles (W1 all kinds, W4 all kinds)
// No AD library is included here; the workloads are the same templates every adapter uses.
#include <complex>

#include "ws/common.hpp"
#include "ws/workloads.hpp"

namespace {

using ws::Problem;
using C = std::complex<double>;

// ---- W1: hand-written pathwise adjoint -----------------------------------------------------------
bool analytic_w1(const Problem& P, std::vector<double>& g, double& value) {
  const size_t m = P.steps;
  const double dt = P.h, sdt = std::sqrt(dt), inv_m = 1.0 / double(m);
  const double* x = P.x.data();
  const double spot = x[0];
  const double* vol = x + 1;
  const double* rate = x + 1 + m;
  std::vector<double> drift(m), diff(m), S(m), e(m);
  double rsum = rate[0];
  for (size_t i = 1; i < m; ++i) rsum = rsum + rate[i];
  for (size_t i = 0; i < m; ++i) {
    drift[i] = (rate[i] - 0.5 * vol[i] * vol[i]) * dt;
    diff[i] = vol[i] * sdt;
  }
  const double disc = std::exp(-(rsum * dt));
  std::vector<double> drift_b(m, 0.0), diff_b(m, 0.0);
  double spot_b = 0.0, disc_b = 0.0, acc = 0.0;
  for (size_t j = 0; j < P.B; ++j) {
    const double* z = P.sample_data(j);
    if (P.kind == 2) {
      double lx = std::log(spot), lsum = 0.0;
      for (size_t i = 0; i < m; ++i) {
        lx = lx + drift[i] + diff[i] * z[i];
        lsum = lsum + lx;
      }
      const double gm = std::exp(lsum * inv_m);
      const double pay = gm - P.strike;
      if (!(pay > 0.0)) continue;
      acc += disc * pay;
      disc_b += pay;
      const double lsum_b = disc * gm * inv_m;  // d payoff / d lsum
      spot_b += lsum_b * double(m) / spot;
      for (size_t i = 0; i < m; ++i) {
        const double w = lsum_b * double(m - i);  // step i enters lx_i .. lx_{m-1}
        drift_b[i] += w;
        diff_b[i] += w * z[i];
      }
      continue;
    }
    double s = spot, sum = 0.0;
    for (size_t i = 0; i < m; ++i) {
      e[i] = std::exp(drift[i] + diff[i] * z[i]);
      s = s * e[i];
      S[i] = s;
      sum = sum + s;
    }
    const double avg = sum * inv_m;
    double pay, sum_b, last_b = 0.0;
    if (P.kind == 1) {
      pay = P.strike - avg;
      sum_b = -disc * inv_m;
    } else if (P.kind == 3) {
      pay = s - avg;
      sum_b = -disc * inv_m;
      last_b = disc;
    } else {
      pay = avg - P.strike;
      sum_b = disc * inv_m;
    }
    if (!(pay > 0.0)) continue;
    acc += disc * pay;
    disc_b += pay;
    double s_b = last_b;  // adjoint of S[i], walking backwards
    for (size_t i = m; i-- > 0;) {
      s_b += sum_b;
      const double prev = i ? S[i - 1] : spot;
      const double arg_b = s_b * prev * e[i];
      drift_b[i] += arg_b;
      diff_b[i] += arg_b * z[i];
      s_b = s_b * e[i];
    }
    spot_b += s_b;
  }
  const double inv_b = 1.0 / double(P.B);
  g.assign(P.n, 0.0);
  g[0] = spot_b * inv_b;
  for (size_t i = 0; i < m; ++i) {
    g[1 + i] = (drift_b[i] * (-vol[i] * dt) + diff_b[i] * sdt) * inv_b;
    g[1 + m + i] = (drift_b[i] * dt + disc_b * disc * (-dt)) * inv_b;
  }
  value = acc * inv_b;
  return true;
}

// ---- W4: hand-written backpropagation ------------------------------------------------------------
void rosenbrock_grad(const double* x, size_t d, double scale, double* g) {
  for (size_t i = 0; i + 1 < d; ++i) {
    const double t1 = x[i + 1] - x[i] * x[i];
    const double t2 = 1.0 - x[i];
    g[i] += scale * (-400.0 * x[i] * t1 - 2.0 * t2);
    g[i + 1] += scale * (200.0 * t1);
  }
}

bool analytic_w4(const Problem& P, std::vector<double>& g, double& value) {
  const size_t d = ws::w4_weights(P);
  const double* x = P.x.data();
  g.assign(P.n, 0.0);
  double acc = 0.0;
  if (P.kind == 2) {
    for (size_t j = 0; j < P.B; ++j) {
      const double* xi = P.sample_data(j);
      double f = 0.0;
      for (size_t i = 0; i + 1 < d; ++i) {
        const double t1 = x[i + 1] - x[i] * x[i];
        const double t2 = 1.0 - x[i];
        const double c = 1.0 + 0.1 * xi[i];
        const double sn = std::sin(x[i] + xi[i]), cs = std::cos(x[i] + xi[i]);
        f += (100.0 * t1 * t1 + t2 * t2) * c + sn * std::cos(x[i + 1]);
        g[i] += (c * (-400.0 * x[i] * t1 - 2.0 * t2) + cs * std::cos(x[i + 1])) / double(d);
        g[i + 1] += (c * (200.0 * t1) - sn * std::sin(x[i + 1])) / double(d);
      }
      acc += f / double(d);
    }
    for (double& v : g) v /= double(P.B);
    value = acc / double(P.B);
    return true;
  }
  const size_t I = P.dim, Cn = P.classes, H = P.hidden;
  std::vector<double> logit(Cn), dlogit(Cn), a(H), da(H);
  for (size_t j = 0; j < P.B; ++j) {
    const double* xi = P.sample_data(j);
    const double* target = xi + I;
    if (P.kind == 0) {
      const double* W1 = x;
      const double* b1 = x + H * I;
      const double* W2 = b1 + H;
      const double* b2 = W2 + Cn * H;
      for (size_t h = 0; h < H; ++h) {
        double z = b1[h];
        for (size_t i = 0; i < I; ++i) z += W1[h * I + i] * xi[i];
        a[h] = 1.0 / (1.0 + std::exp(-z));
      }
      for (size_t c = 0; c < Cn; ++c) {
        double z = b2[c];
        for (size_t h = 0; h < H; ++h) z += W2[c * H + h] * a[h];
        logit[c] = z;
      }
    } else {
      const double* W = x;
      const double* b = x + Cn * I;
      for (size_t c = 0; c < Cn; ++c) {
        double z = b[c];
        for (size_t i = 0; i < I; ++i) z += W[c * I + i] * xi[i];
        logit[c] = z;
      }
    }
    double se = 0.0, tz = 0.0;
    for (size_t c = 0; c < Cn; ++c) {
      se += std::exp(logit[c]);
      tz += logit[c] * target[c];
    }
    acc += std::log(se) - tz;
    for (size_t c = 0; c < Cn; ++c) dlogit[c] = std::exp(logit[c]) / se - target[c];
    if (P.kind == 0) {
      double* gW1 = g.data();
      double* gb1 = gW1 + H * I;
      double* gW2 = gb1 + H;
      double* gb2 = gW2 + Cn * H;
      const double* W2 = x + H * I + H;
      for (size_t h = 0; h < H; ++h) da[h] = 0.0;
      for (size_t c = 0; c < Cn; ++c) {
        gb2[c] += dlogit[c];
        for (size_t h = 0; h < H; ++h) {
          gW2[c * H + h] += dlogit[c] * a[h];
          da[h] += dlogit[c] * W2[c * H + h];
        }
      }
      for (size_t h = 0; h < H; ++h) {
        const double dz = da[h] * a[h] * (1.0 - a[h]);
        gb1[h] += dz;
        for (size_t i = 0; i < I; ++i) gW1[h * I + i] += dz * xi[i];
      }
    } else {
      double* gW = g.data();
      double* gb = gW + Cn * I;
      for (size_t c = 0; c < Cn; ++c) {
        gb[c] += dlogit[c];
        for (size_t i = 0; i < I; ++i) gW[c * I + i] += dlogit[c] * xi[i];
      }
    }
  }
  for (double& v : g) v /= double(P.B);
  const double scale = P.lambda / double(d);
  rosenbrock_grad(x, d, scale, g.data());
  value = acc / double(P.B) + ws::rosenbrock(x, d) * scale;
  return true;
}

void emit(const Problem& P, const std::string& mode, double value, const std::vector<double>& g,
          const std::vector<ws::uint64_t>& t, const std::string& file, const std::string& extra) {
  std::printf("{\"lib\":\"ref\",\"lib_version\":\"-\",\"mode\":\"%s\",\"workload\":%d,\"kind\":%d,\"n\":%zu,\"q\":%zu,"
              "\"r\":%zu,\"samples\":%zu,\"problem_digest\":\"%s\",\"value\":%s,\"grad_fnv\":\"%s\",\"grad_file\":\"%s\"%s,"
              "\"compiler\":\"%s\",\"flags\":\"%s\",\"times_ns\":[",
              mode.c_str(), P.workload, P.kind, P.n, P.q, P.r, P.B, ws::hex_u64(ws::problem_digest(P)).c_str(),
              ws::json_num(value).c_str(), ws::hex_u64(ws::fnv1a_doubles(g)).c_str(), file.c_str(), extra.c_str(),
              __VERSION__,
#ifdef WS_BUILD_FLAGS
              WS_BUILD_FLAGS
#else
              "unknown"
#endif
  );
  for (size_t i = 0; i < t.size(); ++i) std::printf("%s%llu", i ? "," : "", static_cast<unsigned long long>(t[i]));
  std::printf("]}\n");
  std::fflush(stdout);
}

}  // namespace

int main(int argc, char** argv) {
  try {
    ws::Args a(argc, argv);
    const ws::uint64_t reps = a.u64("reps", 5, 1, 10000);
    const ws::uint64_t warmup = a.u64("warmup", 1, 0, 1000);
    const std::string out = a.str("out", "");
    const std::string only = a.str("modes", "primal");
    const ws::uint64_t dirs = a.u64("dirs", 8, 1, 4096);
    const Problem P = ws::make_problem(a);
    a.require_all_used();
    const auto want = [&](const char* m) { return ("," + only + ",").find(std::string(",") + m + ",") != std::string::npos; };
    const double h = 1e-30;
    bool any = false;
    if (want("primal")) {
      any = true;
      double v = 0.0;
      for (ws::uint64_t w = 0; w < warmup; ++w) v = ws::evaluate<double>(P, P.x.data());
      std::vector<ws::uint64_t> t(reps);
      for (ws::uint64_t r = 0; r < reps; ++r) {
        const ws::uint64_t t0 = ws::now_ns();
        v = ws::evaluate<double>(P, P.x.data());
        t[r] = ws::now_ns() - t0;
        ws::sink(v);
      }
      emit(P, "primal", v, {}, t, "", "");
    }
    if (want("cs")) {
      any = true;
      std::vector<C> xc(P.x.begin(), P.x.end());
      std::vector<double> g(P.n);
      double v = 0.0;
      for (size_t k = 0; k < P.n; ++k) {
        xc[k] = C(P.x[k], h);
        const C f = ws::evaluate<C>(P, xc.data());
        g[k] = f.imag() / h;
        v = f.real();
        xc[k] = C(P.x[k], 0.0);
      }
      std::string file;
      if (!out.empty()) {
        file = out + ".ref.cs.grad";
        ws::write_doubles(file, g);
      }
      emit(P, "cs", v, g, {}, file, "");
    }
    if (want("csdir")) {
      any = true;
      std::vector<double> dmat(dirs * P.n), dval(dirs);
      std::vector<C> xc(P.n);
      double v = 0.0;
      for (ws::uint64_t d = 0; d < dirs; ++d) {
        for (size_t k = 0; k < P.n; ++k) {
          const double u = ws::normal(P.seed ^ 0x5EEDD1Bull, 100 + d, k);
          dmat[d * P.n + k] = u;
          xc[k] = C(P.x[k], h * u);
        }
        const C f = ws::evaluate<C>(P, xc.data());
        dval[d] = f.imag() / h;
        v = f.real();
      }
      std::string file;
      if (!out.empty()) {
        file = out + ".ref.csdir.vals";
        ws::write_doubles(file, dval);
        ws::write_doubles(out + ".ref.csdir.dirs", dmat);
      }
      emit(P, "csdir", v, dval, {}, file, ",\"dirs\":" + std::to_string(dirs));
    }
    if (want("analytic")) {
      any = true;
      std::vector<double> g;
      double v = 0.0;
      bool ok = false;
      if (P.workload == 1) ok = analytic_w1(P, g, v);
      if (P.workload == 4) ok = analytic_w4(P, g, v);
      std::string file;
      if (ok && !out.empty()) {
        file = out + ".ref.analytic.grad";
        ws::write_doubles(file, g);
      }
      emit(P, "analytic", v, g, {}, file, ok ? ",\"available\":true" : ",\"available\":false");
    }
    if (!any) throw ws::ArgError("no mode selected by modes='" + only + "' (primal, cs, csdir, analytic)");
    return 0;
  } catch (const ws::ArgError& e) {
    std::fprintf(stderr, "usage error: %s\n", e.what());
    return 2;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "ERROR: %s\n", e.what());
    return 1;
  }
}
