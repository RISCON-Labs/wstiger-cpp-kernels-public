// SPDX-License-Identifier: MIT OR Apache-2.0
// qc/ordering.hpp - fill-reducing orderings for sparse symmetric factorization.
//
// All functions return perm with perm[new] = old.
//  - natural: identity.
//  - rcm: reverse Cuthill-McKee (bandwidth reduction), George & Liu 1981.
//  - min_degree: minimum degree on the explicit elimination graph
//    (Tinney & Walker 1967; Rose 1972). Simple and exact, but each elimination
//    rebuilds neighbour sets, so it is slower than quotient-graph AMD
//    (Amestoy, Davis, Duff 1996) on very large problems.
//  - amd: approximate minimum degree on a quotient graph: elements stand for
//    eliminated cliques, degrees use the AMD upper bound, indistinguishable
//    variables merge into supervariables, and elements contained in the new
//    pivot element are absorbed. Written from the 1996 paper's description.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iterator>
#include <numeric>
#include <queue>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

#include "qc/sparse.hpp"

namespace qc::sp {

inline std::vector<idx> natural_order(idx n) {
  std::vector<idx> p(n);
  std::iota(p.begin(), p.end(), 0);
  return p;
}

inline std::vector<idx> rcm_order(const Csc& U) {
  const auto g = adjacency(U);
  const idx n = U.n;
  std::vector<idx> order;
  order.reserve(n);
  std::vector<char> seen(n, 0);
  std::vector<idx> lvl(size_t(n), -1);
  std::vector<idx> q;
  // BFS helper returning the last level's lowest-degree node (pseudo-peripheral search);
  // resets only visited vertices so each BFS sweep and visited-state reset stay O(n + nnz)
  // even on disconnected graphs (neighbor sorting and adjacency construction sort separately).
  auto bfs_far = [&](idx s) {
    q.clear();
    q.push_back(s);
    lvl[size_t(s)] = 0;
    for (size_t h = 0; h < q.size(); ++h)
      for (idx w : g[size_t(q[h])])
        if (lvl[size_t(w)] < 0) { lvl[size_t(w)] = lvl[size_t(q[h])] + 1; q.push_back(w); }
    idx best = q.back();
    const idx ecc = lvl[size_t(q.back())];
    for (idx v : q)
      if (lvl[size_t(v)] == ecc && g[size_t(v)].size() < g[size_t(best)].size()) best = v;
    for (idx v : q) lvl[size_t(v)] = -1;
    return std::pair{best, ecc};
  };
  for (idx s0 = 0; s0 < n; ++s0) {
    if (seen[s0]) continue;
    idx s = s0;
    for (int it = 0, ecc = -1; it < 5; ++it) {  // a few sweeps to find a far node
      auto [far, e] = bfs_far(s);
      if (e <= ecc) break;
      ecc = e; s = far;
    }
    const size_t start = order.size();
    order.push_back(s);
    seen[s] = 1;
    for (size_t h = start; h < order.size(); ++h) {
      std::vector<idx> nb;
      for (idx w : g[order[h]]) if (!seen[w]) { seen[w] = 1; nb.push_back(w); }
      std::sort(nb.begin(), nb.end(), [&](idx a, idx b) { return g[a].size() < g[b].size(); });
      order.insert(order.end(), nb.begin(), nb.end());
    }
  }
  std::reverse(order.begin(), order.end());
  return order;
}

inline std::vector<idx> min_degree_order(const Csc& U) {
  auto g = adjacency(U);
  const idx n = U.n;
  std::vector<char> gone(n, 0);
  using Item = std::pair<idx, idx>;  // (degree, node)
  std::priority_queue<Item, std::vector<Item>, std::greater<Item>> heap;
  for (idx v = 0; v < n; ++v) heap.push({idx(g[v].size()), v});
  std::vector<idx> order;
  order.reserve(n);
  std::vector<idx> merged;
  while (!heap.empty()) {
    const Item top = heap.top();
    const idx d = top.first, v = top.second;
    heap.pop();
    if (gone[v] || d != idx(g[v].size())) continue;  // stale entry
    gone[v] = 1;
    order.push_back(v);
    const std::vector<idx> nb = std::move(g[v]);
    g[v].clear();
    // Eliminating v makes its neighbours a clique.
    for (idx u : nb) {
      auto& a = g[u];
      merged.clear();
      std::set_union(a.begin(), a.end(), nb.begin(), nb.end(), std::back_inserter(merged));
      merged.erase(std::remove_if(merged.begin(), merged.end(), [&](idx w) { return w == u || w == v; }),
                   merged.end());
      a.swap(merged);
      heap.push({idx(a.size()), u});
    }
  }
  return order;
}

// Flat-workspace quotient-graph approximate minimum degree (Amestoy, Davis, Duff 1996):
//  - Single contiguous integer arena `iw` with O(1) in-place variable list compaction
//    (zero per-node std::vector allocations and zero inner-loop std::sort).
//  - O(1) doubly-linked degree buckets tracking mindeg (zero priority_queue churn).
//  - O(1) |L_e \ L_p| via exact element weights `ew[e]` (never scans Le[e] during w[e] updates).
//  - Order-independent additive hash + mark[] exact verification for supervariable merging.
inline std::vector<idx> amd_order(const Csc& U) {
  validate_csc(U, true);
  const idx n = U.n;
  std::vector<idx> order;
  order.reserve(size_t(n));
  if (n == 0) return order;
  if (n == 1) { order.push_back(0); return order; }

  // Pass 1: count off-diagonal undirected degrees directly from upper-triangle CSC U.
  std::vector<idx> deg0(size_t(n), 0);
  size_t total_off_edges = 0;
  for (idx j = 0; j < n; ++j) {
    for (idx k = U.p[size_t(j)]; k < U.p[size_t(j) + 1]; ++k) {
      const idx r = U.i[size_t(k)];
      if (r == j) continue;
      ++deg0[size_t(r)];
      ++deg0[size_t(j)];
      total_off_edges += 2;
    }
  }

  // Scale-invariant dense-hub threshold (generalizes Amestoy-Davis-Duff 1996/2004):
  // Standard dense = max(16, 10*sqrt(n)), plus sparse-with-hubs detection:
  // a vertex whose degree exceeds both 4*sqrt(n) (>= 64) and 16x average degree
  // is a global coupling hub that AMD would eliminate last anyway; hiding it
  // prevents O(n * d_hub^2) quotient-graph scanning with zero fill penalty.
  const idx dense_std = std::max<idx>(16, idx(10.0 * std::sqrt(double(n))));
  const double avg_deg = double(total_off_edges) / double(n);
  const idx dense_hub = std::max<idx>({idx(64), idx(4.0 * std::sqrt(double(n))), idx(6.0 * avg_deg)});
  const idx dense = std::min(dense_std, dense_hub);
  std::vector<char> is_dense(size_t(n), 0);
  std::vector<idx> dense_vars;
  for (idx i = 0; i < n; ++i) {
    if (deg0[size_t(i)] > dense) {
      is_dense[size_t(i)] = 1;
      dense_vars.push_back(i);
    }
  }
  // Safety guard: never hide more than half the graph via the hub heuristic
  if (dense < dense_std && dense_vars.size() > size_t(n) / 4) {
    std::fill(is_dense.begin(), is_dense.end(), 0);
    dense_vars.clear();
    for (idx i = 0; i < n; ++i) {
      if (deg0[size_t(i)] > dense_std) {
        is_dense[size_t(i)] = 1;
        dense_vars.push_back(i);
      }
    }
  }

  // Count non-dense adjacency degrees so each variable gets exact flat slice in `iw`.
  std::vector<idx> alen(size_t(n), 0);
  size_t init_iw = 0;
  if (dense_vars.empty()) {
    alen = deg0;
    init_iw = total_off_edges;
  } else {
    for (idx j = 0; j < n; ++j) {
      if (is_dense[size_t(j)]) continue;
      for (idx k = U.p[size_t(j)]; k < U.p[size_t(j) + 1]; ++k) {
        const idx r = U.i[size_t(k)];
        if (r == j || is_dense[size_t(r)]) continue;
        ++alen[size_t(r)];
        ++alen[size_t(j)];
        init_iw += 2;
      }
    }
  }

  // Flat workspace `iw`: for variable i, iw[pe[i] .. pe[i]+alen[i]-1] stores A[i]
  // and iw[pe[i]+alen[i] .. pe[i]+len[i]-1] stores E[i].
  // For live element e (state[e] == 1), iw[pe[e] .. pe[e]+len[e]-1] stores Le[e].
  std::vector<idx> pe(size_t(n), -1), len(size_t(n), 0);
  std::vector<idx> iw(init_iw + std::max<size_t>(size_t(n) * 2, init_iw / 2) + 1024, 0);
  size_t pfree = 0;
  for (idx i = 0; i < n; ++i) {
    if (is_dense[size_t(i)]) continue;
    pe[size_t(i)] = idx(pfree);
    len[size_t(i)] = alen[size_t(i)];
    pfree += size_t(alen[size_t(i)]);
  }
  {
    std::vector<idx> wp = pe;
    for (idx j = 0; j < n; ++j) {
      if (is_dense[size_t(j)]) continue;
      for (idx k = U.p[size_t(j)]; k < U.p[size_t(j) + 1]; ++k) {
        const idx r = U.i[size_t(k)];
        if (r == j || is_dense[size_t(r)]) continue;
        iw[size_t(wp[size_t(r)]++)] = j;
        iw[size_t(wp[size_t(j)]++)] = r;
      }
    }
  }

  // state[i]: 0 = alive principal variable, 1 = live element, 2 = dead/absorbed/dense/non-principal
  std::vector<int8_t> state(size_t(n), 0);
  std::vector<idx> nv(size_t(n), 1);
  std::vector<idx> deg(size_t(n), 0);
  std::vector<idx> bdeg(size_t(n), 0);  // bucket key = clamp(deg[i] + hidden[i], 0, n-1)
  std::vector<idx> hidden(size_t(n), 0);
  if (!dense_vars.empty()) {
    for (idx i = 0; i < n; ++i) {
      if (!is_dense[size_t(i)]) hidden[size_t(i)] = deg0[size_t(i)] - alen[size_t(i)];
    }
  }
  std::vector<idx> ew(size_t(n), 0), w(size_t(n), 0), wmark(size_t(n), 0), vmark(size_t(n), 0);
  // Intrusive supervariable chain: sv_head[i] -> sv_next -> ... -> sv_tail[i]
  std::vector<idx> sv_head(size_t(n), -1), sv_tail(size_t(n), -1), sv_next(size_t(n), -1);

  // Doubly-linked O(1) degree buckets [0 .. n-1]
  std::vector<idx> dhead(size_t(n), -1), dnext(size_t(n), -1), dprev(size_t(n), -1);
  std::vector<char> in_deg(size_t(n), 0);
  idx mindeg = n;

  auto deg_insert = [&](idx i, idx d) {
    if (d < 0) d = 0;
    if (d >= n) d = n - 1;
    deg[size_t(i)] = d;
    idx bk = d + hidden[size_t(i)];
    if (bk >= n) bk = n - 1;
    bdeg[size_t(i)] = bk;
    const idx h = dhead[size_t(bk)];
    dprev[size_t(i)] = -1;
    dnext[size_t(i)] = h;
    if (h != -1) dprev[size_t(h)] = i;
    dhead[size_t(bk)] = i;
    in_deg[size_t(i)] = 1;
    if (bk < mindeg) mindeg = bk;
  };
  auto deg_remove = [&](idx i) {
    if (!in_deg[size_t(i)]) return;
    const idx bk = bdeg[size_t(i)];
    const idx pr = dprev[size_t(i)];
    const idx nx = dnext[size_t(i)];
    if (pr != -1) dnext[size_t(pr)] = nx;
    else dhead[size_t(bk)] = nx;
    if (nx != -1) dprev[size_t(nx)] = pr;
    dprev[size_t(i)] = dnext[size_t(i)] = -1;
    in_deg[size_t(i)] = 0;
  };

  // O(n) counting sort by (deg0[i], i) so ties after hiding dense hubs ALWAYS
  // eliminate lower-original-degree variables first (prevents fill blowup on hub-stripped pairs).
  idx remaining = 0;
  std::vector<idx> init_nodes;
  init_nodes.reserve(size_t(n));
  if (dense_vars.empty()) {
    for (idx i = n - 1; i >= 0; --i) {
      if (alen[size_t(i)] == 0) {
        state[size_t(i)] = 2;
        nv[size_t(i)] = 0;
        order.push_back(i);
      } else {
        deg_insert(i, alen[size_t(i)]);
        ++remaining;
      }
    }
  } else {
    idx max_d0 = 0;
    for (idx i = 0; i < n; ++i) {
      if (!is_dense[size_t(i)] && deg0[size_t(i)] > max_d0) max_d0 = deg0[size_t(i)];
    }
    std::vector<idx> cnt(size_t(max_d0) + 2, 0);
    for (idx i = 0; i < n; ++i) {
      if (!is_dense[size_t(i)]) ++cnt[size_t(deg0[size_t(i)]) + 1];
    }
    for (idx d = 0; d <= max_d0; ++d) cnt[size_t(d) + 1] += cnt[size_t(d)];
    init_nodes.resize(size_t(cnt[size_t(max_d0) + 1]));
    for (idx i = 0; i < n; ++i) {
      if (is_dense[size_t(i)]) {
        state[size_t(i)] = 2;
        nv[size_t(i)] = 0;
      } else {
        init_nodes[size_t(cnt[size_t(deg0[size_t(i)])]++)] = i;
      }
    }
    for (size_t k = 0; k < init_nodes.size(); ++k) {
      const idx i = init_nodes[k];
      if (alen[size_t(i)] == 0) {
        state[size_t(i)] = 2;
        nv[size_t(i)] = 0;
        order.push_back(i);
      }
    }
    for (size_t k = init_nodes.size(); k > 0; --k) {
      const idx i = init_nodes[k - 1];
      if (alen[size_t(i)] > 0) {
        deg_insert(i, alen[size_t(i)]);
        ++remaining;
      }
    }
  }

  // Supervariable hash table (reset only touched buckets per step)
  std::vector<idx> hhead(size_t(n), -1), hnext(size_t(n), -1);
  std::vector<idx> touched_buckets;
  touched_buckets.reserve(256);
  std::vector<idx> hmark(size_t(n), 0);
  idx hstamp = 0;

  std::vector<idx> Lp;
  Lp.reserve(256);
  idx stamp = 0;

  // Compact live entries in `iw` when approaching capacity (amortized O(nnz))
  auto compact_iw = [&](size_t need) {
    // Collect active (pe[i], i) pairs in increasing pe order so compaction is in-place!
    std::vector<std::pair<idx, idx>> live;
    live.reserve(size_t(n));
    for (idx i = 0; i < n; ++i) {
      if ((state[size_t(i)] == 0 || state[size_t(i)] == 1) && pe[size_t(i)] >= 0 && len[size_t(i)] > 0) {
        live.push_back({pe[size_t(i)], i});
      }
    }
    std::sort(live.begin(), live.end());
    size_t dst = 0;
    for (const auto& kv : live) {
      const idx old_p = kv.first;
      const idx id = kv.second;
      const idx l = len[size_t(id)];
      if (size_t(old_p) != dst) {
        std::memmove(iw.data() + dst, iw.data() + size_t(old_p), size_t(l) * sizeof(idx));
      }
      pe[size_t(id)] = idx(dst);
      dst += size_t(l);
    }
    pfree = dst;
    if ((pfree + need) * 4 > iw.size() * 3) {
      const size_t new_sz = std::max(iw.size() * 2, (pfree + need) * 2 + size_t(n));
      iw.resize(new_sz, 0);
    }
  };

  while (remaining > 0) {
    while (mindeg < n && dhead[size_t(mindeg)] == -1) ++mindeg;
    if (mindeg >= n) throw std::runtime_error("amd: internal degree bucket exhausted");
    const idx p = dhead[size_t(mindeg)];
    deg_remove(p);

    ++stamp;
    Lp.clear();
    vmark[size_t(p)] = stamp;

    // Build Lp = (A[p] U union_{e in E[p]} Le[e]) \ {p}
    const idx p_base = pe[size_t(p)];
    const idx p_alen = alen[size_t(p)];
    const idx p_len = len[size_t(p)];
    for (idx k = 0; k < p_alen; ++k) {
      const idx v = iw[size_t(p_base + k)];
      if (state[size_t(v)] == 0 && vmark[size_t(v)] != stamp) {
        vmark[size_t(v)] = stamp;
        Lp.push_back(v);
      }
    }
    for (idx k = p_alen; k < p_len; ++k) {
      const idx e = iw[size_t(p_base + k)];
      if (state[size_t(e)] != 1) continue;
      const idx eb = pe[size_t(e)];
      const idx el = len[size_t(e)];
      for (idx t = 0; t < el; ++t) {
        const idx v = iw[size_t(eb + t)];
        if (state[size_t(v)] == 0 && vmark[size_t(v)] != stamp) {
          vmark[size_t(v)] = stamp;
          Lp.push_back(v);
        }
      }
      state[size_t(e)] = 2;  // element absorbed into p
      pe[size_t(e)] = -1;
      len[size_t(e)] = 0;
    }

    // Emit p and all variables absorbed into supervariable p
    remaining -= nv[size_t(p)];
    order.push_back(p);
    for (idx m = sv_head[size_t(p)]; m != -1; m = sv_next[size_t(m)]) order.push_back(m);
    sv_head[size_t(p)] = sv_tail[size_t(p)] = -1;

    if (Lp.empty()) {
      state[size_t(p)] = 2;
      pe[size_t(p)] = -1;
      len[size_t(p)] = 0;
      continue;
    }

    // Store Le[p] = Lp into flat workspace `iw`
    const size_t lpsz = Lp.size();
    if (pfree + lpsz > iw.size()) compact_iw(lpsz);
    state[size_t(p)] = 1;
    pe[size_t(p)] = idx(pfree);
    len[size_t(p)] = idx(lpsz);
    idx nvp = 0;
    for (size_t t = 0; t < lpsz; ++t) {
      const idx v = Lp[t];
      iw[pfree + t] = v;
      nvp += nv[size_t(v)];
    }
    pfree += lpsz;
    ew[size_t(p)] = nvp;

    // O(1) per (i, e): compute w[e] = |Le[e] \ Lp| without ever scanning Le[e]!
    for (idx i : Lp) {
      const idx ib = pe[size_t(i)];
      const idx ia = alen[size_t(i)];
      const idx il = len[size_t(i)];
      const idx nvi = nv[size_t(i)];
      for (idx k = ia; k < il; ++k) {
        const idx e = iw[size_t(ib + k)];
        if (state[size_t(e)] != 1) continue;
        if (wmark[size_t(e)] != stamp) {
          wmark[size_t(e)] = stamp;
          w[size_t(e)] = ew[size_t(e)];
        }
        w[size_t(e)] -= nvi;
      }
    }

    // Single in-place sequential pass per i in Lp: compact A[i] and E[i], append p, compute degree & hash.
    touched_buckets.clear();
    for (idx i : Lp) {
      deg_remove(i);
      const idx ib = pe[size_t(i)];
      const idx ia = alen[size_t(i)];
      const idx il = len[size_t(i)];
      idx wp = ib;
      int64_t adeg = 0;
      uint32_t hval = 0;
      for (idx k = 0; k < ia; ++k) {
        const idx v = iw[size_t(ib + k)];
        if (state[size_t(v)] == 0 && vmark[size_t(v)] != stamp) {
          iw[size_t(wp++)] = v;
          adeg += int64_t(nv[size_t(v)]);
          hval += uint32_t(v);
        }
      }
      const idx new_alen = wp - ib;
      int64_t ext = 0;
      for (idx k = ia; k < il; ++k) {
        const idx e = iw[size_t(ib + k)];
        if (state[size_t(e)] != 1) continue;
        if (w[size_t(e)] <= 0) {
          state[size_t(e)] = 2;  // aggressive absorption
          pe[size_t(e)] = -1;
          len[size_t(e)] = 0;
          continue;
        }
        iw[size_t(wp++)] = e;
        ext += int64_t(w[size_t(e)]);
        hval += uint32_t(e);
      }
      // Append new pivot element p (guaranteed wp < ib + il because at least p or an absorbed e was dropped)
      if (wp < ib + il) {
        iw[size_t(wp++)] = p;
        hval += uint32_t(p);
        alen[size_t(i)] = new_alen;
        len[size_t(i)] = wp - ib;
      } else {
        // Defensive fallback (should never execute for simple symmetric graphs)
        const idx new_len = (wp - ib) + 1;
        if (pfree + size_t(new_len) > iw.size()) compact_iw(size_t(new_len));
        const idx nb = idx(pfree);
        for (idx t = 0; t < wp - ib; ++t) iw[size_t(nb + t)] = iw[size_t(pe[size_t(i)] + t)];
        iw[size_t(nb + wp - ib)] = p;
        hval += uint32_t(p);
        pe[size_t(i)] = nb;
        alen[size_t(i)] = new_alen;
        len[size_t(i)] = new_len;
        pfree += size_t(new_len);
      }

      int64_t di = adeg + int64_t(nvp - nv[size_t(i)]) + ext;
      di = std::min<int64_t>({di, int64_t(deg[size_t(i)]) + int64_t(nvp), int64_t(remaining - nv[size_t(i)])});
      deg[size_t(i)] = idx(std::max<int64_t>(di, 0));

      const idx bk = idx(hval % uint32_t(n));
      if (hhead[size_t(bk)] == -1) touched_buckets.push_back(bk);
      hnext[size_t(i)] = hhead[size_t(bk)];
      hhead[size_t(bk)] = i;
    }

    // Supervariable detection in O(|E[i]| + |A[i]|) per collision (zero sorting!)
    for (idx bk : touched_buckets) {
      for (idx i = hhead[size_t(bk)]; i != -1; i = hnext[size_t(i)]) {
        if (state[size_t(i)] != 0) continue;
        if (hnext[size_t(i)] == -1) continue;  // single element left in bucket
        const idx ib = pe[size_t(i)];
        const idx ia = alen[size_t(i)];
        const idx il = len[size_t(i)];
        const idx ie = il - ia;
        // Mark A[i] with hstamp+1 and E[i] with hstamp+2 to keep A and E namespaces strictly disjoint!
        if (hstamp > std::numeric_limits<idx>::max() - 4) {
          std::fill(hmark.begin(), hmark.end(), 0);
          hstamp = 0;
        }
        const idx ma = ++hstamp;
        const idx me = ++hstamp;
        for (idx k = 0; k < ia; ++k) hmark[size_t(iw[size_t(ib + k)])] = ma;
        for (idx k = ia; k < il; ++k) hmark[size_t(iw[size_t(ib + k)])] = me;

        for (idx j = hnext[size_t(i)]; j != -1; j = hnext[size_t(j)]) {
          if (state[size_t(j)] != 0) continue;
          const idx ja = alen[size_t(j)];
          const idx jl = len[size_t(j)];
          if (ja != ia || (jl - ja) != ie || hidden[size_t(j)] != hidden[size_t(i)]) continue;
          const idx jb = pe[size_t(j)];
          bool same = true;
          for (idx k = 0; k < ja; ++k) {
            if (hmark[size_t(iw[size_t(jb + k)])] != ma) { same = false; break; }
          }
          if (!same) continue;
          for (idx k = ja; k < jl; ++k) {
            if (hmark[size_t(iw[size_t(jb + k)])] != me) { same = false; break; }
          }
          if (!same) continue;

          // Merge j into supervariable i
          nv[size_t(i)] += nv[size_t(j)];
          deg[size_t(i)] = std::max<idx>(0, deg[size_t(i)] - nv[size_t(j)]);
          nv[size_t(j)] = 0;
          state[size_t(j)] = 2;
          pe[size_t(j)] = -1;
          len[size_t(j)] = 0;
          // Append j (and j's own absorbed members) to i's intrusive list
          if (sv_head[size_t(i)] == -1) sv_head[size_t(i)] = j;
          else sv_next[size_t(sv_tail[size_t(i)])] = j;
          if (sv_head[size_t(j)] != -1) {
            sv_next[size_t(j)] = sv_head[size_t(j)];
            sv_tail[size_t(i)] = sv_tail[size_t(j)];
            sv_head[size_t(j)] = sv_tail[size_t(j)] = -1;
          } else {
            sv_next[size_t(j)] = -1;
            sv_tail[size_t(i)] = j;
          }
        }
      }
      hhead[size_t(bk)] = -1;
    }

    // Re-insert surviving principal variables of Lp into degree buckets
    for (idx i : Lp) {
      if (state[size_t(i)] == 0) deg_insert(i, deg[size_t(i)]);
    }
  }

  order.insert(order.end(), dense_vars.begin(), dense_vars.end());
  return order;
}

}  // namespace qc::sp
