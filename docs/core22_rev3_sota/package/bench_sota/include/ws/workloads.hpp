// SPDX-License-Identifier: MIT OR Apache-2.0
// wstiger-cpp-kernels bench_sota: four reverse-mode AD workloads written ONCE as templates over
// the number type T (and the passive data type D). Every library is benchmarked on exactly this
// source; no workload is specialized for any library.
//
// Common shape:   F(x) = (1/B) * sum_{j<B} sample(setup(x), xi_j)
//   x      n active inputs
//   setup  q values computed once from x (recorded once)
//   xi_j   r passive data values of sample j (normals, perturbations, features, targets)
//   sample one scalar per sample (a path payoff, a trajectory loss, a minibatch item loss)
//
// Operation set: + - * / unary-minus exp log sqrt sin cos and ws::Ops<T>::pos_part.
// There is no value-dependent control flow other than pos_part, so the sample function is a
// fixed computational graph for a given Problem.
//
//   W1  path-dependent Asian options, Monte Carlo pathwise Greeks      n = 2*steps + 1
//   W2  correlated multi-asset basket with local vol and smoothed barrier/digital payoffs
//                                                                       n = 2K + 1 + K(K-1)/2
//   W3  coupled nonlinear ODE systems integrated by explicit RK4 (trajectory sensitivities)
//   W4  high-dimensional expression-rich objectives (MLP + softmax cross-entropy +
//       extended Rosenbrock regularizer, softmax regression, Rosenbrock/trigonometric chain)
#pragma once
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "ws/common.hpp"

namespace ws {

struct Problem {
  int workload = 1;
  int kind = 0;
  size_t n = 0;  // active inputs
  size_t q = 0;  // setup outputs
  size_t r = 0;  // passive data values per sample
  size_t B = 0;  // samples
  size_t steps = 0;
  size_t dim = 0;
  size_t hidden = 0;
  size_t classes = 0;
  size_t obs_every = 1;
  uint64_t seed = 1;
  double maturity = 1.0;
  double strike = 100.0;
  double barrier = 130.0;
  double eps = 2.0;
  double lambda = 1e-3;
  double h = 0.0;                // time step (W1/W2: maturity/steps, W3: horizon/steps)
  std::vector<double> x;         // n
  std::vector<double> data;      // B * r
  std::vector<double> aux;       // passive constants (reference spots, basket weights)
  const double* sample_data(size_t j) const { return data.data() + j * r; }
};

// ================================================================================================
// W1: path-dependent Asian options.
//   inputs  x = [spot, vol_0..vol_{m-1}, rate_0..rate_{m-1}]
//   setup   s = [spot, drift_i = (rate_i - vol_i^2/2) dt, diff_i = vol_i sqrt(dt), disc]
//   kinds   0 arithmetic call, 1 arithmetic put, 2 geometric call, 3 floating-strike call
// ================================================================================================
template <class T>
void w1_setup(const Problem& P, const T* x, T* s) {
  using std::exp;
  const size_t m = P.steps;
  const double dt = P.h;
  const double sdt = std::sqrt(dt);
  const T* vol = x + 1;
  const T* rate = x + 1 + m;
  s[0] = x[0];
  T rsum = rate[0];
  for (size_t i = 1; i < m; ++i) rsum = rsum + rate[i];
  for (size_t i = 0; i < m; ++i) {
    s[1 + i] = (rate[i] - 0.5 * vol[i] * vol[i]) * dt;
    s[1 + m + i] = vol[i] * sdt;
  }
  s[2 * m + 1] = exp(-(rsum * dt));
}

template <class T, class D>
T w1_sample(const Problem& P, const T* s, const D* xi) {
  using std::exp;
  using std::log;
  const size_t m = P.steps;
  const T* drift = s + 1;
  const T* diff = s + 1 + m;
  const T& disc = s[2 * m + 1];
  const double inv_m = 1.0 / double(m);
  if (P.kind == 2) {
    T lx = log(s[0]);
    T lsum = 0.0;
    for (size_t i = 0; i < m; ++i) {
      lx = lx + drift[i] + diff[i] * xi[i];
      lsum = lsum + lx;
    }
    const T g = exp(lsum * inv_m);
    const T pay = g - P.strike;
    return disc * Ops<T>::pos_part(pay);
  }
  T S = s[0];
  T sum = 0.0;
  for (size_t i = 0; i < m; ++i) {
    S = S * exp(drift[i] + diff[i] * xi[i]);
    sum = sum + S;
  }
  const T avg = sum * inv_m;
  if (P.kind == 1) {
    const T pay = P.strike - avg;
    return disc * Ops<T>::pos_part(pay);
  }
  if (P.kind == 3) {
    const T pay = S - avg;
    return disc * Ops<T>::pos_part(pay);
  }
  const T pay = avg - P.strike;
  return disc * Ops<T>::pos_part(pay);
}

// ================================================================================================
// W2: correlated multi-asset basket, CEV(beta = 1/2) local volatility, smoothed payoffs.
//   inputs  x = [spot_0..K-1, vol_0..K-1, rate, rho_ij (i<j, row-major)]
//   setup   s = [spot_i, volsq_i = vol_i sqrt(dt), rdt, L (Cholesky of the correlation matrix,
//                lower triangle row-major), disc]
//   kinds   0 up-and-out basket call (smoothed barrier), 1 worst-of put (smooth minimum),
//           2 smoothed digital on the basket, 3 down-and-in basket put (smoothed barrier)
// ================================================================================================
inline size_t tri(size_t i, size_t j) { return i * (i + 1) / 2 + j; }  // j <= i

template <class T>
T sigmoid(const T& z) {
  using std::exp;
  return 1.0 / (1.0 + exp(-z));
}

template <class T>
void w2_setup(const Problem& P, const T* x, T* s) {
  using std::exp;
  using std::sqrt;
  const size_t K = P.dim;
  const double dt = P.h;
  const double sdt = std::sqrt(dt);
  const T* spot = x;
  const T* vol = x + K;
  const T& rate = x[2 * K];
  const T* rho = x + 2 * K + 1;  // strictly-upper entries, row-major: (0,1),(0,2),...,(1,2),...
  for (size_t i = 0; i < K; ++i) {
    s[i] = spot[i];
    s[K + i] = vol[i] * sdt;
  }
  s[2 * K] = rate * dt;
  T* L = s + 2 * K + 1;
  auto rho_at = [&](size_t i, size_t j) -> const T& {  // i > j
    return rho[j * K - j * (j + 1) / 2 + (i - j - 1)];
  };
  for (size_t i = 0; i < K; ++i) {
    for (size_t j = 0; j <= i; ++j) {
      T acc = (i == j) ? T(1.0) : T(rho_at(i, j));
      for (size_t k = 0; k < j; ++k) acc = acc - L[ws::tri(i, k)] * L[ws::tri(j, k)];
      if (i == j) {
        L[ws::tri(i, j)] = sqrt(acc);
      } else {
        L[ws::tri(i, j)] = acc / L[ws::tri(j, j)];
      }
    }
  }
  s[2 * K + 1 + K * (K + 1) / 2] = exp(-(rate * P.maturity));
}

template <class T, class D>
T w2_sample(const Problem& P, const T* s, const D* xi) {
  using std::exp;
  using std::log;
  using std::sqrt;
  const size_t K = P.dim;
  const size_t m = P.steps;
  const T* volsq = s + K;
  const T& rdt = s[2 * K];
  const T* L = s + 2 * K + 1;
  const T& disc = s[2 * K + 1 + K * (K + 1) / 2];
  const double* ref = P.aux.data();      // reference spots (passive)
  const double* wgt = P.aux.data() + K;  // basket weights (passive)
  const double inv_eps = 1.0 / P.eps;
  std::vector<T> S(K), w(K);
  for (size_t i = 0; i < K; ++i) S[i] = s[i];
  T gate = 1.0;  // kind 0: survival probability; kind 3: no-hit probability
  for (size_t t = 0; t < m; ++t) {
    const D* z = xi + t * K;
    for (size_t i = 0; i < K; ++i) {
      T acc = L[ws::tri(i, 0)] * z[0];
      for (size_t j = 1; j <= i; ++j) acc = acc + L[ws::tri(i, j)] * z[j];
      w[i] = acc;
    }
    for (size_t i = 0; i < K; ++i) {
      const T lv = volsq[i] * sqrt(ref[i] / S[i]);
      S[i] = S[i] * exp(rdt - 0.5 * lv * lv + lv * w[i]);
    }
    if (P.kind == 0 || P.kind == 3) {
      T bsk = wgt[0] * S[0];
      for (size_t i = 1; i < K; ++i) bsk = bsk + wgt[i] * S[i];
      if (P.kind == 0) {
        const T zb = (P.barrier - bsk) * inv_eps;
        gate = gate * ws::sigmoid(zb);
      } else {
        const T zb = (bsk - P.barrier) * inv_eps;
        gate = gate * ws::sigmoid(zb);
      }
    }
  }
  if (P.kind == 1) {
    // worst-of put on relative performance, smooth minimum by log-sum-exp
    const double kappa = 20.0;
    T se = exp((S[0] / ref[0]) * (-kappa));
    for (size_t i = 1; i < K; ++i) se = se + exp((S[i] / ref[i]) * (-kappa));
    const T worst = log(se) * (-1.0 / kappa);
    const T pay = P.strike / 100.0 - worst;
    return disc * Ops<T>::pos_part(pay) * 100.0;
  }
  T bsk = wgt[0] * S[0];
  for (size_t i = 1; i < K; ++i) bsk = bsk + wgt[i] * S[i];
  if (P.kind == 2) {
    const T zd = (bsk - P.strike) * inv_eps;
    return disc * ws::sigmoid(zd) * 100.0;
  }
  if (P.kind == 3) {
    const T pay = P.strike - bsk;
    return disc * (1.0 - gate) * Ops<T>::pos_part(pay);
  }
  const T pay = bsk - P.strike;
  return disc * gate * Ops<T>::pos_part(pay);
}

// ================================================================================================
// W3: coupled nonlinear ODE systems, explicit RK4, loss = mean squared deviation from passive
// targets at every obs_every-th step.
//   kind 0  generalized Lotka-Volterra, K species:  y_i' = y_i (r_i + sum_j A_ij y_j)
//           x = [y0 (K), r (K), A (K*K)]                 s = [y0, h r, h A]
//   kind 1  chain of K coupled Van der Pol oscillators (state 2K):
//           u_i' = v_i,  v_i' = mu_i (1 - u_i^2) v_i - u_i + c (u_{i+1} - 2 u_i + u_{i-1})
//           x = [u0 (K), v0 (K), mu (K), c]               s = [u0, v0, h mu, h c]
//   kind 2  Lorenz-96, K >= 4:  y_i' = (y_{i+1} - y_{i-2}) y_{i-1} - y_i + F_i
//           x = [y0 (K), F (K)]                           s = [y0, h F]
// ================================================================================================
inline size_t w3_state_dim(const Problem& P) { return P.kind == 1 ? 2 * P.dim : P.dim; }

template <class T>
void w3_setup(const Problem& P, const T* x, T* s) {
  const size_t K = P.dim;
  const double h = P.h;
  if (P.kind == 0) {
    for (size_t i = 0; i < K; ++i) s[i] = x[i];
    for (size_t i = 0; i < K + K * K; ++i) s[K + i] = x[K + i] * h;
  } else if (P.kind == 1) {
    for (size_t i = 0; i < 2 * K; ++i) s[i] = x[i];
    for (size_t i = 0; i < K + 1; ++i) s[2 * K + i] = x[2 * K + i] * h;
  } else {
    for (size_t i = 0; i < K; ++i) s[i] = x[i];
    for (size_t i = 0; i < K; ++i) s[K + i] = x[K + i] * h;
  }
}

// k = h * f(y) for the three systems (the step size is folded into the setup outputs).
template <class T>
void w3_rhs(const Problem& P, const T* s, const std::vector<T>& y, std::vector<T>& k) {
  const size_t K = P.dim;
  const double h = P.h;
  if (P.kind == 0) {
    const T* hr = s + K;
    const T* hA = s + 2 * K;
    for (size_t i = 0; i < K; ++i) {
      T acc = hr[i];
      for (size_t j = 0; j < K; ++j) acc = acc + hA[i * K + j] * y[j];
      k[i] = y[i] * acc;
    }
  } else if (P.kind == 1) {
    const T* hmu = s + 2 * K;
    const T& hc = s[3 * K];
    for (size_t i = 0; i < K; ++i) {
      const size_t ip = (i + 1) % K, im = (i + K - 1) % K;
      k[i] = y[K + i] * h;
      k[K + i] = hmu[i] * (1.0 - y[i] * y[i]) * y[K + i] - y[i] * h + hc * (y[ip] - 2.0 * y[i] + y[im]);
    }
  } else {
    const T* hF = s + K;
    for (size_t i = 0; i < K; ++i) {
      const size_t ip = (i + 1) % K, im1 = (i + K - 1) % K, im2 = (i + K - 2) % K;
      k[i] = ((y[ip] - y[im2]) * y[im1] - y[i]) * h + hF[i];
    }
  }
}

template <class T, class D>
T w3_sample(const Problem& P, const T* s, const D* xi) {
  const size_t M = w3_state_dim(P);
  std::vector<T> y(M), yt(M), k1(M), k2(M), k3(M), k4(M);
  for (size_t i = 0; i < M; ++i) y[i] = s[i] * (1.0 + 0.1 * xi[i]);
  const D* target = xi + M;
  T loss = 0.0;
  size_t nobs = 0;
  for (size_t step = 0; step < P.steps; ++step) {
    w3_rhs(P, s, y, k1);
    for (size_t i = 0; i < M; ++i) yt[i] = y[i] + 0.5 * k1[i];
    w3_rhs(P, s, yt, k2);
    for (size_t i = 0; i < M; ++i) yt[i] = y[i] + 0.5 * k2[i];
    w3_rhs(P, s, yt, k3);
    for (size_t i = 0; i < M; ++i) yt[i] = y[i] + k3[i];
    w3_rhs(P, s, yt, k4);
    for (size_t i = 0; i < M; ++i) y[i] = y[i] + (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]) * (1.0 / 6.0);
    if ((step + 1) % P.obs_every == 0) {
      for (size_t i = 0; i < M; ++i) {
        const T d = y[i] - target[i];
        loss = loss + d * d;
      }
      ++nobs;
    }
  }
  return loss * (1.0 / double(nobs * M));
}

// ================================================================================================
// W4: high-dimensional expression-rich objectives.
//   kind 0  one-hidden-layer MLP (I features, H sigmoid units, C classes), cross-entropy against
//           a passive target distribution, plus lambda/D * extended Rosenbrock over all D weights
//           x = [W1 (H*I), b1 (H), W2 (C*H), b2 (C)]      s = [x, reg]
//   kind 1  softmax regression (C x I) with the same regularizer
//           x = [W (C*I), b (C)]                          s = [x, reg]
//   kind 2  data-weighted extended Rosenbrock + trigonometric chain over D = dim inputs
//           s = x
// ================================================================================================
inline size_t w4_weights(const Problem& P) {
  if (P.kind == 0) return P.hidden * P.dim + P.hidden + P.classes * P.hidden + P.classes;
  if (P.kind == 1) return P.classes * P.dim + P.classes;
  return P.dim;
}

template <class T>
T rosenbrock(const T* x, size_t d) {
  T acc = 0.0;
  for (size_t i = 0; i + 1 < d; ++i) {
    const T t1 = x[i + 1] - x[i] * x[i];
    const T t2 = 1.0 - x[i];
    acc = acc + 100.0 * t1 * t1 + t2 * t2;
  }
  return acc;
}

template <class T>
void w4_setup(const Problem& P, const T* x, T* s) {
  const size_t d = w4_weights(P);
  for (size_t i = 0; i < d; ++i) s[i] = x[i];
  if (P.kind != 2) s[d] = ws::rosenbrock(x, d) * (P.lambda / double(d));
}

// bias + sum_i w_i * x_i, four terms per statement (active weights, passive data).
template <class T, class D>
T dot_wd(const T* w, const D* x, size_t n, const T& bias) {
  T acc = bias;
  size_t i = 0;
  for (; i + 4 <= n; i += 4)
    acc = acc + w[i] * x[i] + w[i + 1] * x[i + 1] + w[i + 2] * x[i + 2] + w[i + 3] * x[i + 3];
  for (; i < n; ++i) acc = acc + w[i] * x[i];
  return acc;
}
// bias + sum_i w_i * a_i, four terms per statement (active weights, active activations).
template <class T>
T dot_ww(const T* w, const T* a, size_t n, const T& bias) {
  T acc = bias;
  size_t i = 0;
  for (; i + 4 <= n; i += 4)
    acc = acc + w[i] * a[i] + w[i + 1] * a[i + 1] + w[i + 2] * a[i + 2] + w[i + 3] * a[i + 3];
  for (; i < n; ++i) acc = acc + w[i] * a[i];
  return acc;
}

template <class T, class D>
T w4_sample(const Problem& P, const T* s, const D* xi) {
  using std::cos;
  using std::exp;
  using std::log;
  using std::sin;
  if (P.kind == 2) {
    const size_t d = P.dim;
    T acc = 0.0;
    for (size_t i = 0; i + 1 < d; ++i) {
      const T t1 = s[i + 1] - s[i] * s[i];
      const T t2 = 1.0 - s[i];
      acc = acc + (100.0 * t1 * t1 + t2 * t2) * (1.0 + 0.1 * xi[i]) + sin(s[i] + xi[i]) * cos(s[i + 1]);
    }
    return acc * (1.0 / double(d));
  }
  const size_t I = P.dim, C = P.classes;
  const D* target = xi + I;
  std::vector<T> logit(C);
  if (P.kind == 0) {
    const size_t H = P.hidden;
    const T* W1 = s;
    const T* b1 = s + H * I;
    const T* W2 = b1 + H;
    const T* b2 = W2 + C * H;
    std::vector<T> a(H);
    for (size_t hh = 0; hh < H; ++hh) {
      const T z = ws::dot_wd(W1 + hh * I, xi, I, b1[hh]);
      a[hh] = ws::sigmoid(z);
    }
    for (size_t c = 0; c < C; ++c) logit[c] = ws::dot_ww(W2 + c * H, a.data(), H, b2[c]);
  } else {
    const T* W = s;
    const T* b = s + C * I;
    for (size_t c = 0; c < C; ++c) logit[c] = ws::dot_wd(W + c * I, xi, I, b[c]);
  }
  T se = exp(logit[0]);
  T tz = logit[0] * target[0];
  for (size_t c = 1; c < C; ++c) {
    se = se + exp(logit[c]);
    tz = tz + logit[c] * target[c];
  }
  return log(se) - tz + s[w4_weights(P)];
}

// ================================================================================================
// Dispatch
// ================================================================================================
template <class T>
void setup(const Problem& P, const T* x, T* s) {
  switch (P.workload) {
    case 1: w1_setup(P, x, s); break;
    case 2: w2_setup(P, x, s); break;
    case 3: w3_setup(P, x, s); break;
    default: w4_setup(P, x, s); break;
  }
}
template <class T, class D>
T sample(const Problem& P, const T* s, const D* xi) {
  switch (P.workload) {
    case 1: return w1_sample<T, D>(P, s, xi);
    case 2: return w2_sample<T, D>(P, s, xi);
    case 3: return w3_sample<T, D>(P, s, xi);
    default: return w4_sample<T, D>(P, s, xi);
  }
}

// Plain evaluation of F for any passive-capable number type (double, std::complex<double>).
template <class T>
T evaluate(const Problem& P, const T* x) {
  std::vector<T> s(P.q);
  setup(P, x, s.data());
  T acc = 0.0;
  for (size_t j = 0; j < P.B; ++j) acc = acc + sample<T, double>(P, s.data(), P.sample_data(j));
  return acc * (1.0 / double(P.B));
}

// ================================================================================================
// Problem construction (deterministic in the arguments; identical in every executable)
// ================================================================================================
inline Problem make_problem(Args& a) {
  Problem P;
  P.workload = int(a.u64("workload", 1, 1, 4));
  P.kind = int(a.u64("kind", 0, 0, 3));
  P.seed = a.u64("seed", 20261206, 0, std::numeric_limits<uint64_t>::max() / 4);
  P.B = size_t(a.u64("samples", 64, 1, 100000000));
  const uint64_t sd = P.seed;
  auto U = [&](uint64_t stream, uint64_t i) { return u01(sd, stream, i); };
  auto N = [&](uint64_t stream, uint64_t i) { return normal(sd, stream, i); };
  if (P.workload == 1) {
    P.steps = size_t(a.u64("steps", 64, 1, 1000000));
    P.maturity = a.f64("maturity", 1.0, 1e-3, 100.0);
    P.strike = a.f64("strike", 100.0, 1e-6, 1e9);
    const double spot = a.f64("spot", 100.0, 1e-6, 1e9);
    const double vol0 = a.f64("vol", 0.2, 1e-3, 3.0);
    const double rate0 = a.f64("rate", 0.03, -0.5, 0.5);
    const size_t m = P.steps;
    P.h = P.maturity / double(m);
    P.n = 2 * m + 1;
    P.q = 2 * m + 2;
    P.r = m;
    P.x.resize(P.n);
    P.x[0] = spot;
    for (size_t i = 0; i < m; ++i) {
      P.x[1 + i] = vol0 * (1.0 + 0.25 * double(i) / double(m) + 0.1 * (U(1, i) - 0.5));
      P.x[1 + m + i] = rate0 + 0.004 * (U(2, i) - 0.5);
    }
    P.data.resize(P.B * P.r);
    for (size_t k = 0; k < P.data.size(); ++k) P.data[k] = N(3, k);
  } else if (P.workload == 2) {
    P.steps = size_t(a.u64("steps", 16, 1, 100000));
    P.dim = size_t(a.u64("dim", 8, 2, 512));
    P.maturity = a.f64("maturity", 1.0, 1e-3, 100.0);
    P.strike = a.f64("strike", 100.0, 1e-6, 1e9);
    P.barrier = a.f64("barrier", P.kind == 3 ? 85.0 : 125.0, 1e-6, 1e9);
    P.eps = a.f64("eps", 2.0, 1e-3, 1e3);
    const double rho0 = a.f64("rho", 0.5, 0.0, 0.9);
    const size_t K = P.dim;
    P.h = P.maturity / double(P.steps);
    P.n = 2 * K + 1 + K * (K - 1) / 2;
    P.q = 2 * K + 2 + K * (K + 1) / 2;
    P.r = P.steps * K;
    P.x.resize(P.n);
    P.aux.resize(2 * K);
    for (size_t i = 0; i < K; ++i) {
      P.x[i] = 100.0 * (1.0 + 0.1 * (U(1, i) - 0.5));
      P.x[K + i] = 0.15 + 0.2 * U(2, i);
      P.aux[i] = P.x[i];
      P.aux[K + i] = 1.0 / double(K);
    }
    P.x[2 * K] = 0.02 + 0.03 * U(3, 0);
    size_t idx = 2 * K + 1;
    for (size_t j = 0; j < K; ++j)
      for (size_t i = j + 1; i < K; ++i, ++idx)
        P.x[idx] = std::pow(rho0, double(i - j)) * (1.0 + 0.05 * (U(4, idx) - 0.5));
    {
      // the correlation matrix must be positive definite at the input point (plain-double check)
      std::vector<double> sv(P.q);
      P.h = P.maturity / double(P.steps);
      w2_setup<double>(P, P.x.data(), sv.data());
      for (double v : sv)
        if (!std::isfinite(v)) throw ArgError("W2 correlation matrix is not positive definite for these arguments");
    }
    P.data.resize(P.B * P.r);
    for (size_t k = 0; k < P.data.size(); ++k) P.data[k] = N(5, k);
  } else if (P.workload == 3) {
    P.steps = size_t(a.u64("steps", 100, 1, 10000000));
    P.dim = size_t(a.u64("dim", 6, P.kind == 2 ? 4 : 2, 4096));
    P.obs_every = size_t(a.u64("obs_every", 10, 1, 10000000));
    if (P.obs_every > P.steps) throw ArgError("obs_every must not exceed steps");
    P.maturity = a.f64("horizon", P.kind == 0 ? 4.0 : (P.kind == 1 ? 6.0 : 2.0), 1e-6, 1e6);
    P.h = P.maturity / double(P.steps);
    const size_t K = P.dim;
    const size_t M = w3_state_dim(P);
    if (P.kind == 0) {
      P.n = 2 * K + K * K;
      P.x.resize(P.n);
      for (size_t i = 0; i < K; ++i) {
        P.x[i] = 1.0 + 0.5 * U(1, i);
        P.x[K + i] = 0.5 + 0.5 * U(2, i);
      }
      for (size_t i = 0; i < K; ++i)
        for (size_t j = 0; j < K; ++j)
          P.x[2 * K + i * K + j] = (i == j) ? -(1.0 + 0.2 * U(3, i)) : 0.6 * (U(4, i * K + j) - 0.5) / std::sqrt(double(K));
    } else if (P.kind == 1) {
      P.n = 3 * K + 1;
      P.x.resize(P.n);
      for (size_t i = 0; i < K; ++i) {
        P.x[i] = 1.0 + 0.5 * (U(1, i) - 0.5);
        P.x[K + i] = 0.5 * (U(2, i) - 0.5);
        P.x[2 * K + i] = 1.0 + 2.0 * U(3, i);
      }
      P.x[3 * K] = 0.2 + 0.2 * U(4, 0);
    } else {
      P.n = 2 * K;
      P.x.resize(P.n);
      for (size_t i = 0; i < K; ++i) {
        P.x[i] = 2.0 + 1.5 * (U(1, i) - 0.5);
        P.x[K + i] = 4.0 + 1.0 * (U(2, i) - 0.5);
      }
    }
    P.q = P.n;
    P.r = 2 * M;
    P.data.resize(P.B * P.r);
    for (size_t j = 0; j < P.B; ++j)
      for (size_t i = 0; i < M; ++i) {
        P.data[j * P.r + i] = N(5, j * M + i);
        P.data[j * P.r + M + i] = 1.0 + 0.3 * N(6, j * M + i);
      }
  } else {
    P.dim = size_t(a.u64("dim", 32, 2, 1000000));
    P.lambda = a.f64("lambda", 1e-3, 0.0, 1e3);
    if (P.kind == 0) {
      P.hidden = size_t(a.u64("hidden", 24, 1, 100000));
      P.classes = size_t(a.u64("classes", 8, 2, 100000));
    } else if (P.kind == 1) {
      P.classes = size_t(a.u64("classes", 8, 2, 100000));
    }
    const size_t d = w4_weights(P);
    P.n = d;
    P.x.resize(d);
    if (P.kind == 2) {
      P.q = d;
      P.r = d;
      for (size_t i = 0; i < d; ++i) P.x[i] = 1.0 + 0.4 * (U(1, i) - 0.5);
      P.data.resize(P.B * P.r);
      for (size_t k = 0; k < P.data.size(); ++k) P.data[k] = N(5, k);
    } else {
      P.q = d + 1;
      P.r = P.dim + P.classes;
      for (size_t i = 0; i < d; ++i) P.x[i] = 0.6 * (U(1, i) - 0.5);
      P.data.resize(P.B * P.r);
      for (size_t j = 0; j < P.B; ++j) {
        double* row = P.data.data() + j * P.r;
        for (size_t i = 0; i < P.dim; ++i) row[i] = N(5, j * P.dim + i);
        // passive target distribution: 0.9 on a pseudo-random class, the rest spread evenly
        const size_t lab = size_t(splitmix64(sd ^ (0xABCDull + j)) % P.classes);
        for (size_t c = 0; c < P.classes; ++c)
          row[P.dim + c] = (c == lab) ? 0.9 : 0.1 / double(P.classes - 1);
      }
    }
  }
  if (P.n == 0 || P.q == 0 || P.r == 0) throw ArgError("degenerate problem dimensions");
  if (P.n > 50000000 || P.q > 50000000 || P.B * P.r > 2000000000ull) throw ArgError("problem too large");
  return P;
}

inline uint64_t problem_digest(const Problem& P) {
  uint64_t h = fnv1a_doubles(P.x);
  h = fnv1a_doubles(P.data, h);
  h = fnv1a_doubles(P.aux, h);
  const uint64_t meta[] = {uint64_t(P.workload), uint64_t(P.kind), P.n, P.q, P.r, P.B, P.steps, P.dim,
                           P.hidden, P.classes, P.obs_every, P.seed};
  h = fnv1a(meta, sizeof meta, h);
  const double real[] = {P.maturity, P.strike, P.barrier, P.eps, P.lambda, P.h};
  return fnv1a(real, sizeof real, h);
}

}  // namespace ws
