// SPDX-License-Identifier: MIT OR Apache-2.0
// qc/aad.hpp - adjoint algorithmic differentiation (reverse mode) with a
// flat memory tape, process-wide tape/node identities, opaque marks, and
// expression templates.
//
// References: Griewank & Walther (2008); Giles & Glasserman (2006);
// Hogan (ACM TOMS 2014); Savine (2018). Independent implementation.
//
// wstiger-cpp-kernels Core 22 AAD, layout revision 4 (QC_AAD_LAYOUT_REVISION == 4); revisions 3 and
// 4 are described after the revision 2 notes below.
// Revision 2 changes HOW a statement is recorded and swept. What is accepted, what is rejected
// and what is recorded are unchanged: the same handles and marks are accepted, the same ones
// are rejected with the same exception types before the tape is touched, and a statement
// records the same node with the same dependencies and the same chain-rule partials.
//   * Recording is forced inline. A statement whose leaves are all live on the active tape is
//     appended through raw cursors after ONE combined test (leaf identities, staging capacity,
//     index limits, an available node identity). Everything else - no active tape, a passive
//     leaf, a stale handle, growth, limits - goes to one out-of-line slow recorder.
//   * Node identities are still process-wide unique 64-bit values drawn from the
//     exhaustion-checked counter in blocks of 65,536 and never reissued, but they are stored
//     run-length encoded (one segment per run of consecutively issued identities) instead of
//     one 64-bit value per node. A leaf is identity-checked by two unsigned range tests on its
//     64-bit id; an id that is live on the active tape proves owner, clear epoch and liveness.
//   * Backing vectors are kept at their usable length and the live prefix is tracked by
//     counters; rewind()/clear() move counters and pop identity segments only. Dependencies are
//     staged above the committed prefix and become visible only when the node is committed,
//     so an "uncommitted dependency" state is unrepresentable.
//   * The reverse sweep visits the dependencies of a node in reverse recording order and
//     carries the adjoint of the immediately preceding node in a register. Each update is
//     still `adj[arg] += partial * adj[node]`, one multiply then one add, never fused. Compared
//     with revision 1 the only numerical difference is the order in which the contributions of
//     ONE statement are added, which matters (by rounding) only when that statement lists the
//     same operand more than once.
//
// Layout revision 3 keeps every guarantee of revision 2 - the same
// handles and marks are accepted, the same ones are rejected with the same exception types before
// the tape is touched, a statement records the same node with the same dependencies, and the
// reverse sweep applies the same updates in the same order - and changes how the hot path touches
// memory (measured on Apple M2: a load that needs bytes from a store still in flight, but cannot be
// served by exactly one such store, waits for that store to drain):
//   * Node count and dependency count live in ONE 64-bit word (nodes in the low half, entries in
//     the high half). A statement reads it with one 8-byte load and writes it with one 8-byte store,
//     so the next statement's load is always forwarded from exactly one store of the same width.
//     Its neighbour (the materialized-adjoint count) is never read by the recorder fast path.
//   * The fast-path room test compares the advanced counter word with one precomputed key
//     (entry room in the high half, all ones in the low half): the sum the statement stores is
//     the value it tests (see sync_rooms()).
//   * The read-only recorder state (identity windows, entry limit, tape uid, buffer pointers) sits
//     next to it in pairs, so it is fetched with paired loads.
//   * AD stores its node index as a 64-bit field next to its 64-bit identity, so a leaf's identity
//     and node index are read with one paired load and a result writes them with one paired store.
//   * A statement stages its dependencies in registers and stores them contiguously (paired stores).
//   * The identity test of a leaf is ONE unsigned range test while the tape has a single identity
//     run (no cached older run: every recording without marks), and the revision-2 two-range test
//     otherwise. Both accept exactly the identities that are live on the active tape.
//   * The zero-weight rule (an exact 0.0 child weight behind a zero incoming weight) is evaluated
//     with a select instead of a branch; the recorded values are unchanged.
//   * sin and cos obtain value and derivative from one sincos call (the same library entry point at
//     every optimization level), instead of a sin call and a cos call.
//   * The reverse sweep keeps revision 2's order and carried adjoint; it walks 64-bit entry indices
//     and reuses each node's dependency start as the next node's dependency end.
//   * Tape::new_input() (make_input) skips the out-of-line room/identity step when a node slot, the
//     index limit and a reserved identity are already secured (exactly the case in which that step
//     neither throws nor changes anything), and node_id() resolves the cached older identity run
//     before searching the segment table.
//
// Layout revision 4 (QC_AAD_LAYOUT_REVISION == 4) changes only what an expression object holds and
// how it is copied. The tape, the recorder, the identity test, the rejection paths and the reverse
// sweep are those of revision 3, so the recorded nodes, dependencies and partials are the same bits.
//   * An expression captures an AD operand as a Leaf (value, identity, node index: 24 bytes) instead
//     of the whole 40-byte handle. The owner address and the tape uid are not read by the recorder:
//     a live identity already proves owner, clear epoch and liveness (see revision 2).
//   * A node keeps its own value once and reads its operands' values from the operands.
//   * Leaf, Bin and Un copy field by field. With defaulted copies GCC 13 on x86-64 keeps the nested
//     block copies: `rep movs` for deep expressions, and 16-byte loads that straddle the 8-byte
//     stores that built the node and therefore wait for them. Field-by-field copies are optimized
//     away. Clang already removed the block copies.
//
// Patch 1 of revision 4 (QC_AAD_LAYOUT_PATCH == 1) executes fewer instructions per statement. The
// layout, the accepted and rejected handles, and every recorded and propagated bit are unchanged.
//   * While the tape has two identity runs (after mark()), the two range tests of a leaf are taken
//     as branches, and a leaf of the newest run skips the second one. An operand of a given
//     statement usually stays in the same run, so the branches predict. With one run the test is
//     unchanged.
//   * The out-of-line steps that run once per path (record_slow, make_room, materialize_adj) are no
//     longer marked cold, because GCC optimizes cold functions for size.
//   * New adjoints are zeroed with memset, and the reverse sweep uses zero-extended node indices.
//
// Patch 2 of revision 4 (QC_AAD_LAYOUT_PATCH == 2) shrinks the handle and shortens the statement
// that mixes active and passive operands. The accepted and rejected handles and every recorded and
// propagated bit are unchanged.
//   * AD holds the value, the identity and the node index: 24 bytes instead of 40. The owner address
//     and the tape uid are gone, and with them owner_addr() and tape_uid(). They were redundant: an
//     identity is unique in the process and never reissued, so "this identity is live on the active
//     tape" already proves owner, tape instance, clear epoch and liveness (see revision 2).
//     naive::Var, whose fields are public, still stores and checks all of them.
//   * AD is copied field by field, for the reason given above for Leaf, Bin and Un. An AD is
//     therefore no longer trivially copyable.
//   * record_slow() skips the storage and index-limit step when the recorder's room test already
//     holds for the statement (that step would change nothing), and tests the two cached identity
//     runs in place. A statement with a passive operand takes this path every time.
//
// Patch 3 of revision 4 (QC_AAD_LAYOUT_PATCH == 3) shortens two steps. The accepted and rejected
// handles and every recorded and propagated bit are unchanged.
//   * A statement of four or more operands that calls a math library function and mixes active and
//     passive operands is recorded in place, not in record_slow(). Its operands must be passive or
//     live in one of the two cached identity runs, and the room test must hold; record_slow() still
//     handles everything else. Narrower statements and statements without a call keep the patch 2
//     code: there the extra path in the instruction stream cost more than it saved.
//   * With GCC, the zero-weight rule tests the bits of the incoming weight as an integer. GCC 13 on
//     x86-64 compiles the floating-point comparison to a branch for NaN plus a conditional move.
//
// Patch 4 of revision 4 (QC_AAD_LAYOUT_PATCH == 4) corrects three points found by a static audit. For
// tapes below 4,294,963,199 dependencies and exponents below 2^53 every bit is unchanged.
//   * The packed counter could wrap in the recorder's room test once a tape held more than
//     4,294,963,199 dependencies (about 52 GB), so a statement that does not fit was accepted. The
//     fast path is now off in that range and the exact check of the slow path decides.
//   * d/dx pow(x, k) had the wrong sign for x < 0 when |k| > 2^53 or k = -2^53, where k - 1 is not a
//     double and may round to an even number.
//   * The captured operands of an expression (Leaf, Bin, Un) are private. With public fields a program
//     could change the node index of a captured operand but not its identity.
// Not changed, and shared by every reverse mode in double precision: a chain-rule product is formed
// from the output towards the input, so it can underflow or overflow although the derivative itself
// is representable, e.g. (((x * 2^600) * 2^600) * 2^-600) * 2^-600.
#pragma once
#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <utility>
#include <vector>

#define QC_AAD_LAYOUT_REVISION 4
#define QC_AAD_LAYOUT_PATCH 4

// The statement recorder is forced inline so that the expression object never leaves registers
// and the thread-local active-tape lookup is hoisted out of user loops; every rejection, growth
// and bookkeeping path is kept out of line.
#if defined(__GNUC__) || defined(__clang__)
#define QC_AAD_INLINE [[gnu::always_inline]] inline
#define QC_AAD_COLD [[gnu::noinline, gnu::cold]]
#define QC_AAD_OUTLINE [[gnu::noinline]]
#else
#define QC_AAD_INLINE inline
#define QC_AAD_COLD
#define QC_AAD_OUTLINE
#endif

namespace qc::aad {

using std::int32_t;
using std::size_t;
using std::uint32_t;
using std::uint64_t;

class AD;
struct UseTape;
namespace naive { struct Var; }

class Tape {
 public:
  using Node = int32_t;
  static constexpr Node kPassive = -1;
  static constexpr size_t kMaxNodes = size_t(std::numeric_limits<Node>::max());
  static constexpr size_t kMaxEntries = size_t(std::numeric_limits<uint32_t>::max());

  // Optional per-instance index and clear-epoch limits (clamped to the representable kMaxNodes /
  // kMaxEntries / UINT64_MAX limits, which are the defaults). Smaller limits bound tape growth
  // and let tests prove that new_input(), the AD::assign / naive::Var recorder preflight, and
  // clear() enforce their guards before mutating state without huge allocations or 2^64 loops.
  // Largest statement of the recorder fast path, and the limit its room test compares with for a tape
  // of `entries` dependencies and `room` usable entry slots (see sync_rooms()). Exposed for tests.
  static constexpr size_t kFastLeafCap = 4096;
  static constexpr uint64_t packed_room_key(size_t entries, size_t room) {
    constexpr size_t cap = kMaxEntries - kFastLeafCap;
    return entries > cap ? 0 : (uint64_t(std::min(room, cap)) << 32) | uint64_t(0xffffffffu);
  }

  explicit Tape(size_t max_nodes = kMaxNodes, size_t max_entries = kMaxEntries,
                uint64_t max_clear_epoch = std::numeric_limits<uint64_t>::max())
      : uid_(next_global_uid()),
        max_nodes_(std::min(max_nodes, kMaxNodes)),
        max_entries_(std::min(max_entries, kMaxEntries)),
        max_clear_epoch_(max_clear_epoch) {}
  // Destroying a tape clears every reference this thread's activation state holds to it:
  // the thread-local active pointer (if this tape is active) AND the saved `prev` pointer of
  // every live UseTape guard on this thread that shadows it, so a nested guard can never
  // restore a dangling pointer on scope exit. Covers the destroying thread only. Defined
  // after UseTape below; never dereferences any other tape.
  ~Tape();
  Tape(const Tape&) = delete;
  Tape& operator=(const Tape&) = delete;
  Tape(Tape&&) = delete;
  Tape& operator=(Tape&&) = delete;

  // Opaque rewind/propagation checkpoint bound to a specific Tape instance and surviving prefix.
  class Mark {
   public:
    Mark() = default;
    size_t nodes() const { return nodes_; }
    size_t entries() const { return entries_; }

   private:
    friend class Tape;
    Mark(const Tape* owner, uint64_t tape_uid, uint64_t epoch, size_t n, size_t e, uint64_t tip_id)
        : owner_(owner), tape_uid_(tape_uid), epoch_(epoch), nodes_(n), entries_(e), tip_id_(tip_id) {}
    const Tape* owner_ = nullptr;
    uint64_t tape_uid_ = 0;
    uint64_t epoch_ = 0;
    size_t nodes_ = 0;
    size_t entries_ = 0;
    uint64_t tip_id_ = 0;  // id of node (nodes_ - 1), or 0 when nodes_ == 0
  };

  // Checked index-capacity guard (testable directly without huge allocations).
  static void check_representable_append(size_t cur_nodes, size_t add_nodes,
                                         size_t cur_entries, size_t add_entries,
                                         size_t max_nodes = kMaxNodes, size_t max_entries = kMaxEntries) {
    if (add_nodes > max_nodes || cur_nodes > max_nodes - add_nodes)
      throw std::overflow_error("aad: tape node count exceeds node index limit");
    if (add_entries > max_entries || cur_entries > max_entries - add_entries)
      throw std::overflow_error("aad: tape entry count exceeds entry offset limit");
  }

  // Internal value type handed to expression nodes by the statement recorder: the live identity
  // range of the newest identity segment and of one cached older segment (see "node identities"
  // below). Only the recorder builds one (from the tape's hot block).
  struct Probe {
    uint64_t top_base, top_len, old_base, old_len;
  };
  // Internal value type: one leaf of a statement as handed to the out-of-line slow recorder
  // (node index, node identity, chain-rule weight). kPassive marks a passive leaf.
  struct LeafRec {
    uint64_t id;
    double w;
    Node n;
  };

  uint64_t uid() const { return uid_; }
  size_t max_nodes() const { return max_nodes_; }
  size_t max_entries() const { return max_entries_; }

  // Process-wide 64-bit identity of live node k (0 for an index that is not live).
  uint64_t node_id(Node k) const {
    if (k < 0 || size_t(k) >= nn()) return 0;
    if (size_t(k) >= top_start_) return top_base_ + uint64_t(size_t(k) - top_start_);
    if (size_t(k) - old_start_ < old_len_) return old_base_ + uint64_t(size_t(k) - old_start_);  // cached run
    const Seg& s = segs_[seg_of_node(size_t(k))];
    return s.base + uint64_t(size_t(k) - s.start);
  }
  bool is_live(Node k, uint64_t expected_id) const {
    return k >= 0 && expected_id != 0 && size_t(k) < nn() && node_id(k) == expected_id;
  }

  // A mark is also an identity-run boundary: nodes recorded after it start a new identity
  // segment, so rewind(mark) always removes whole segments and a rolled-back attempt followed
  // by an identical attempt needs exactly the same segment-table slots (no capacity change).
  Mark mark() const {
    seal_top();
    const uint64_t tip = nn() == 0 ? 0ull : top_base_ + uint64_t(nn() - 1 - top_start_);
    return Mark(this, uid_, clear_epoch_, nn(), ne(), tip);
  }
  void validate_mark(const Mark& m) const {
    if (m.owner_ != this || m.tape_uid_ != uid_)
      throw std::logic_error("aad: Mark belongs to a different, destroyed, or default-constructed Tape");
    if (m.epoch_ != clear_epoch_) throw std::logic_error("aad: Mark was invalidated by clear()");
    if (m.nodes_ > nn() || m.entries_ > ne())
      throw std::logic_error("aad: Mark refers beyond current tape length");
    if (m.nodes_ == 0) {
      if (m.entries_ != 0 || m.tip_id_ != 0) throw std::logic_error("aad: corrupted empty Mark");
      return;
    }
    if (node_id(Node(m.nodes_ - 1)) != m.tip_id_ || size_t(end_p_[m.nodes_ - 1]) != m.entries_)
      throw std::logic_error("aad: Mark refers to a discarded or overwritten tape history");
  }
  // Backing capacities and buffer addresses. `ids` / `ids_ptr` describe the identity segment
  // table (revision 2 stores one (first id, first node) pair per run of consecutively issued
  // identities instead of one 64-bit identity per node).
  struct Capacities {
    size_t end = 0, ids = 0, arg = 0, partial = 0, adj = 0;
    const void* end_ptr = nullptr;
    const void* ids_ptr = nullptr;
    const void* arg_ptr = nullptr;
    const void* partial_ptr = nullptr;
    const void* adj_ptr = nullptr;
    bool operator==(const Capacities&) const = default;
  };
  Capacities capacities() const {
    return {end_.capacity(), segs_.capacity(), arg_.capacity(), partial_.capacity(), adj_.capacity(),
            end_.data(), segs_.data(), arg_.data(), partial_.data(), adj_.data()};
  }
// Internal test-only hooks (ODR warning: QC_MC_INTERNAL_TEST_HOOKS alters inline Tape::rewind()
// and must be defined identically across all translation units linked into a binary; never define
// in consumer builds).
#ifdef QC_MC_INTERNAL_TEST_HOOKS
  struct RewindCapProbe {
    Capacities before{};
    Capacities after{};
    bool fired = false;
  };
  static RewindCapProbe*& rewind_cap_probe() {
    thread_local RewindCapProbe* p = nullptr;
    return p;
  }
#endif
  // Discards every node and dependency recorded after `m`. Only the live-prefix counters and
  // the identity segment table shrink: backing storage, its capacity and its addresses are
  // never touched, discarded identities are never reissued, and adjoints of discarded nodes
  // become absent (re-materialized as exact zeros by ensure_adj()).
  void rewind(const Mark& m) {
    validate_mark(m);
#ifdef QC_MC_INTERNAL_TEST_HOOKS
    RewindCapProbe* const rcp = rewind_cap_probe();
    if (rcp) rcp->before = capacities();
#endif
    // The entry count is restored BEFORE the node prefix is cut: discard_to() re-derives the
    // recorder's fast-path limit from the counters, and that limit must be relative to the
    // restored entry count (a sealed identity run leaves no fast-path budget at all).
    set_ne(m.entries_);
    if (n_adj_ > m.nodes_) n_adj_ = m.nodes_;
    if (m.nodes_ < nn()) discard_to(m.nodes_);
#ifdef QC_MC_INTERNAL_TEST_HOOKS
    if (rcp) {
      rcp->after = capacities();
      rcp->fired = true;
    }
#endif
  }
  static uint64_t next_epoch_checked(uint64_t& epoch,
                                     uint64_t max_epoch = std::numeric_limits<uint64_t>::max()) {
    if (epoch >= max_epoch)
      throw std::overflow_error("aad: clear() epoch space exhausted");
    return ++epoch;
  }
  void clear() {
    next_epoch_checked(clear_epoch_, max_clear_epoch_);
    set_ne(0);
    n_adj_ = 0;
    if (nn() != 0) discard_to(0);
    sync_rooms();
  }

  // Pre-size backing storage for at least `nodes` nodes and `entries` dependencies (never
  // shrinks, never changes logical state, never raises the per-instance index limits).
  void reserve(size_t nodes, size_t entries) {
    if (nodes > end_.size()) grow_nodes(nodes);
    if (entries > entry_slots()) grow_entries(entries);
  }

  // RAW index accessor: bounds-checked only (std::out_of_range). It does NOT verify handle
  // identity, so a stale index whose slot was reused after rewind()/clear() is accepted. Use
  // adjoint(Node, expected_id), AD::adjoint() or naive::Var::adjoint() for identity checks.
  double& adjoint(Node k) {
    if (k < 0 || size_t(k) >= nn()) throw std::out_of_range("aad: node index out of range");
    ensure_adj();
    return adj_p_[size_t(k)];
  }
  // Identity-checked accessors: the node at index k must still carry the process-wide id
  // the handle was issued with (std::logic_error for stale, rewound, cleared, reused-slot,
  // passive or out-of-range handles). The const overload never resizes adjoint storage.
  double& adjoint(Node k, uint64_t expected_id) {
    if (!is_live(k, expected_id))
      throw std::logic_error("aad: adjoint() node identity mismatch (stale, rewound, cleared, or foreign handle)");
    ensure_adj();
    return adj_p_[size_t(k)];
  }
  double adjoint(Node k, uint64_t expected_id) const {
    if (!is_live(k, expected_id))
      throw std::logic_error("aad: adjoint() node identity mismatch (stale, rewound, cleared, or foreign handle)");
    return adjoint_or_zero(k);
  }
  double adjoint_or_zero(Node k) const { return (k >= 0 && size_t(k) < n_adj_) ? adj_p_[size_t(k)] : 0.0; }
  // Materializes an exact-zero adjoint for every live node that does not have one yet.
  void ensure_adj() { if (n_adj_ < nn()) materialize_adj(); }
  void zero_adjoints() { std::fill(adj_p_, adj_p_ + n_adj_, 0.0); ensure_adj(); }

  // Reverse sweep over nodes from..stop (inclusive). For each node with a nonzero adjoint `a`
  // its dependencies are visited in REVERSE recording order and `adj[arg] += partial * a` is
  // applied one dependency at a time (multiply, then add; never fused, never regrouped), so
  // results do not depend on the optimization level under -ffp-contract=off. A node whose
  // adjoint is exactly zero is skipped, so an infinite or NaN partial behind a zero adjoint
  // contributes nothing instead of 0 * inf = NaN.
  //
  // Two properties of this loop matter for speed and neither changes a single bit:
  //   * reverse dependency order puts the leftmost operand of a statement last, so in the
  //     common `x = x op ...` chain the store to the previous node's adjoint is the most
  //     recent store when that adjoint is needed;
  //   * when a dependency IS the previous node (k - 1), the value just accumulated into its
  //     adjoint is also carried in a register and used as that node's adjoint. The carried
  //     value is the last one stored to adj[k - 1] while node k was applied, so node k - 1
  //     sees exactly what it would have loaded, without a store-to-load round trip on the
  //     chain's critical path. The test is a (predictable) branch, not a select, so a node
  //     that does not depend on its predecessor adds no dependency between the two.
  void propagate(Node from, Node stop = 0) {
    if (nn() == 0) return;
    if (from < 0 || stop < 0 || from < stop || size_t(from) >= nn())
      throw std::out_of_range("aad: invalid propagate node range");
    ensure_adj();
    double* const adj = adj_p_;
    const int32_t* const arg = arg_p_;
    const double* const par = par_p_;
    const uint32_t* const end = end_p_;
    size_t k = size_t(from);
    const size_t last = size_t(stop);
    double a = adj[k];
    size_t e = end[k];
    while (k > last) {
      const size_t prev = k - 1;
      const size_t b = end[prev];
      bool hit = false;
      double carry = 0.0;
      size_t p = e;
      if (a != 0.0) {
        while (p > b) {
          --p;
          const size_t i = uint32_t(arg[p]);
          const double t = adj[i] + par[p] * a;
          adj[i] = t;
          if (i == prev) {
            carry = t;
            hit = true;
            break;
          }
        }
      }
      if (hit) {
        // finish this node. A later duplicate of node k - 1 is updated from the carried value,
        // which is exactly the value last stored to adj[k - 1], so it is not read back.
        while (p > b) {
          --p;
          const size_t i = uint32_t(arg[p]);
          const double t = adj[i] + par[p] * a;
          adj[i] = t;
          if (i == prev) carry = t;
        }
        a = carry;
      } else {
        a = adj[prev];
      }
      e = b;
      k = prev;
    }
    // node `last`: nothing below it is read afterwards, so no carry is needed
    if (a != 0.0) {
      const size_t b = k ? end[k - 1] : 0u;
      size_t p = e;
      while (p > b) {
        --p;
        adj[uint32_t(arg[p])] += par[p] * a;
      }
    }
  }
  void propagate_all() { if (nn() != 0) propagate(Node(nn() - 1), 0); }
  void propagate_to(const Mark& m) {
    validate_mark(m);
    if (nn() > m.nodes_) propagate(Node(nn() - 1), Node(m.nodes_));
  }

  size_t nodes() const { return nn(); }
  size_t entries() const { return ne(); }
  // Live logical payload bytes currently occupied on the tape
  // (end offsets + identity segments + arg + partial + materialized adjoints).
  size_t bytes() const {
    return nn() * sizeof(uint32_t) + segs_.size() * sizeof(Seg) +
           ne() * (sizeof(int32_t) + sizeof(double)) + n_adj_ * sizeof(double);
  }
  // Backing vector allocated capacity in bytes (retained across rewinds).
  size_t allocated_bytes() const {
    return end_.capacity() * sizeof(uint32_t) + segs_.capacity() * sizeof(Seg) +
           arg_.capacity() * sizeof(int32_t) + partial_.capacity() * sizeof(double) +
           adj_.capacity() * sizeof(double);
  }

  QC_AAD_INLINE static Tape*& active() { thread_local Tape* t = nullptr; return t; }

  // Exhaustion-checked identity allocation on a caller-supplied counter: returns the next
  // value in 1..UINT64_MAX and never wraps, so it can never return 0 (the reserved "no
  // identity" value rejected by is_live) or reissue an earlier identity. Once the counter
  // reaches UINT64_MAX every further call throws std::overflow_error and leaves the counter
  // saturated. Exposed so the exhaustion boundary is testable on a bounded local counter.
  static uint64_t next_uid_checked(std::atomic<uint64_t>& counter) {
    uint64_t cur = counter.load(std::memory_order_relaxed);
    for (;;) {
      if (cur == std::numeric_limits<uint64_t>::max())
        throw std::overflow_error("aad: process-wide identity space exhausted");
      if (counter.compare_exchange_weak(cur, cur + 1, std::memory_order_relaxed)) return cur + 1;
    }
  }

  // Reserve a disjoint process-wide range [lo, hi] (1 <= lo <= hi <= UINT64_MAX) of up to
  // `block_size` unique identities in a single atomic operation so multi-threaded tape workers
  // never contend on a shared counter per node while keeping every node ID process-wide unique.
  static std::pair<uint64_t, uint64_t> next_uid_block_checked(std::atomic<uint64_t>& counter, uint64_t block_size) {
    const uint64_t want = block_size == 0 ? 1 : block_size;
    uint64_t cur = counter.load(std::memory_order_relaxed);
    for (;;) {
      if (cur == std::numeric_limits<uint64_t>::max())
        throw std::overflow_error("aad: process-wide identity space exhausted");
      const uint64_t avail = std::numeric_limits<uint64_t>::max() - cur;
      const uint64_t take = avail < want ? avail : want;
      if (counter.compare_exchange_weak(cur, cur + take, std::memory_order_relaxed))
        return {cur + 1, cur + take};
    }
  }

 private:
  friend class AD;
  friend struct UseTape;
  friend struct naive::Var;

  static constexpr uint64_t kNodeIdBlockSize = 65536;

  // Innermost live UseTape guard on this thread (head of the intrusive guard chain).
  static UseTape*& use_top() { thread_local UseTape* u = nullptr; return u; }

  static std::atomic<uint64_t>& global_uid_counter() {
    static std::atomic<uint64_t> counter{0};
    return counter;
  }

  static uint64_t next_global_uid() {
    return next_uid_checked(global_uid_counter());
  }

  // ---- revision-2 storage discipline ------------------------------------------------------
  // The backing vectors are kept at their usable length (size() == usable slots); the live
  // prefix is [0, nn()) for end_, [0, ne()) for arg_/partial_ and [0, n_adj_) for
  // adj_. Slots above the live prefix hold stale or staged data and are never read as tape
  // content. room_key_ caches how far the recorder may advance without leaving the fast path
  // (usable slots, per-instance index limits, and identities already reserved).
  static constexpr size_t kMinNodeSlots = 64;
  static constexpr size_t kMinEntrySlots = 128;

  // ---- node identities --------------------------------------------------------------------
  // Every node carries a process-wide unique 64-bit identity drawn from the exhaustion-checked
  // global counter in blocks of kNodeIdBlockSize, exactly as in revision 1. Because a tape
  // issues identities consecutively, they are stored run-length encoded: one segment
  // (first identity, first node index) per run. A new segment starts after mark() (a mark is a
  // run boundary), after rewind()/clear() discarded nodes (their identities are never reissued,
  // so the next node cannot continue the old numbering), and when the next reserved block is
  // not adjacent to the previous one (another tape reserved a block in between).
  //   identity of live node k = seg.base + (k - seg.start) for the segment containing k
  //   a 64-bit identity is live on this tape iff it falls in some segment's live range
  // Identities are unique process-wide and never reissued, so "id is in a live range of the
  // active tape" proves that the handle was issued by this tape object, in its current clear
  // epoch, for a node that has not been discarded - with no per-node storage and no load.
  struct Seg {
    uint64_t base;  // identity of node `start`
    size_t start;   // first node of the run
  };

  size_t seg_live(size_t i) const {
    return (i + 1 < segs_.size() ? segs_[i + 1].start : nn()) - segs_[i].start;
  }
  size_t seg_of_node(size_t k) const {  // requires k < nn()
    size_t lo = 0, hi = segs_.size();
    while (hi - lo > 1) {
      const size_t mid = lo + (hi - lo) / 2;
      if (segs_[mid].start <= k) lo = mid; else hi = mid;
    }
    return lo;
  }
  // Exact liveness of an identity (segment bases increase with segment index because a tape
  // draws its identities in increasing order). A hit on a segment below the newest one is
  // remembered so that the recorder's fast path resolves it next time.
  QC_AAD_COLD bool id_live_slow(uint64_t id) {
    if (id - top_base_ < uint64_t(nn() - top_start_)) return true;
    if (id - old_base_ < old_len_) return true;
    if (segs_.empty() || id < segs_.front().base) return false;
    size_t lo = 0, hi = segs_.size();
    while (hi - lo > 1) {
      const size_t mid = lo + (hi - lo) / 2;
      if (segs_[mid].base <= id) lo = mid; else hi = mid;
    }
    if (id - segs_[lo].base >= uint64_t(seg_live(lo))) return false;
    cache_run(lo);
    return true;
  }
  // Cache the maximal run of id-adjacent segments around segs_[i] that lies below the newest
  // segment: adjacent segments (a mark boundary without a rewind in between) continue the same
  // numbering, so their identities form one contiguous live range.
  void cache_run(size_t i) {
    const size_t top = segs_.size() - 1;
    if (i >= top) return;
    size_t a = i, b = i;
    while (a > 0 && segs_[a - 1].base + uint64_t(segs_[a].start - segs_[a - 1].start) == segs_[a].base) --a;
    while (b + 1 < top && segs_[b].base + uint64_t(segs_[b + 1].start - segs_[b].start) == segs_[b + 1].base) ++b;
    old_base_ = segs_[a].base;
    old_start_ = segs_[a].start;
    old_len_ = uint64_t(segs_[b + 1].start - segs_[a].start);
  }
  // True iff the handle (owner address, tape uid, node index, node id) was issued by THIS tape
  // object for a node that is still live. The unsigned index comparison also rejects kPassive.
  bool handle_ok(std::uintptr_t owner_addr, uint64_t tape_uid, Node n, uint64_t id) const {
    return owner_addr == reinterpret_cast<std::uintptr_t>(this) && tape_uid == uid_ &&
           size_t(uint32_t(n)) < nn() && id != 0 && node_id(n) == id;
  }

  // Seal the newest segment: nothing may be appended to it any more. Identities it had
  // reserved but not issued are kept as the spare run for the next segment.
  void seal_top() const {
    if (!top_open_) return;
    spare_cnt_ = id_room_ - nn();
    spare_lo_ = spare_cnt_ != 0 ? top_base_ + uint64_t(nn() - top_start_) : 0;
    top_open_ = false;
    sync_rooms();  // no node budget: the next append takes the slow path
  }
  // Drop every node with index >= new_nodes (requires new_nodes < nn()).
  void discard_to(size_t new_nodes) {
    seal_top();
    while (!segs_.empty() && segs_.back().start >= new_nodes) segs_.pop_back();
    set_nn(new_nodes);
    if (segs_.empty()) {
      top_base_ = 0;
      top_start_ = 0;
    } else {
      top_base_ = segs_.back().base;
      top_start_ = segs_.back().start;
    }
    if (old_len_ != 0) {
      if (old_start_ >= new_nodes) {
        old_len_ = 0;
      } else if (old_len_ > uint64_t(new_nodes - old_start_)) {
        old_len_ = uint64_t(new_nodes - old_start_);
      }
    }
    sync_rooms();
  }
  // Make sure the next node has an identity: continue the newest segment, extend it with an
  // adjacent block, or start a new segment from the spare run or a freshly reserved block.
  // Throws std::overflow_error when the process-wide identity space is exhausted and
  // std::bad_alloc if the segment table cannot grow; in both cases no node has been added.
  void acquire_ids() {
    if (top_open_ && nn() < id_room_) return;
    if (top_open_) {
      const auto [lo, hi] = next_uid_block_checked(global_uid_counter(), kNodeIdBlockSize);
      const size_t cnt = size_t(hi - lo) + 1;
      if (lo - top_base_ == uint64_t(id_room_ - top_start_)) {
        id_room_ += cnt;  // adjacent block: the run continues
        return;
      }
      top_open_ = false;
      spare_lo_ = lo;
      spare_cnt_ = cnt;
    } else if (spare_cnt_ == 0) {
      const auto [lo, hi] = next_uid_block_checked(global_uid_counter(), kNodeIdBlockSize);
      spare_lo_ = lo;
      spare_cnt_ = size_t(hi - lo) + 1;
    }
    segs_.push_back(Seg{spare_lo_, nn()});
    if (segs_.size() > 1) cache_run(segs_.size() - 2);  // the previous newest run becomes the cached one
    top_base_ = spare_lo_;
    top_start_ = nn();
    id_room_ = nn() + spare_cnt_;
    spare_lo_ = 0;
    spare_cnt_ = 0;
    top_open_ = true;
  }

  size_t entry_slots() const { return std::min(arg_.size(), partial_.size()); }
  static size_t grown_size(size_t cur, size_t need, size_t floor_slots) {
    size_t n = cur < floor_slots ? floor_slots : cur;
    while (n < need) {
      if (n > std::numeric_limits<size_t>::max() / 2) return need;
      n *= 2;
    }
    return n;
  }
  // room_key_ is the single limit tested by the recorder fast path. Its high half is the entry
  // room: besides usable entry slots and the per-instance entry limit it also encodes the node
  // budget (usable node slots, per-instance node limit, reserved identities): a fast statement
  // commits one node and at least one dependency, so "dependencies still fit below the entry
  // room" implies "one more node fits". Its low half is all ones, so for the packed counter
  // c = (entries << 32) | nodes and a statement of k dependencies,
  //   c + ((k << 32) | 1) <= room_key_   <=>   entries + k <= entry room
  // (nodes + 1 never carries into the high half). The fast-path entry room is capped
  // kFastLeafCap below 2^32 and statements with more than kFastLeafCap leaves never take the
  // fast path, so the sum cannot wrap while the tape holds at most `cap` entries. Above that the
  // key is 0, which no sum satisfies (its low half is at least 1), and the exact slow path decides.
  // Every operation that changes the node budget differently re-syncs.
  void sync_rooms() const {
    const size_t node_room = std::min(std::min(end_.size(), max_nodes_), top_open_ ? id_room_ : nn());
    const size_t node_budget = node_room > nn() ? node_room - nn() : 0;
    size_t room = std::min(entry_slots(), max_entries_);
    if (room > ne() && room - ne() > node_budget) room = ne() + node_budget;
    room_key_ = packed_room_key(ne(), room);
  }
  void sync_storage() {
    end_p_ = end_.data();
    arg_p_ = arg_.data();
    par_p_ = partial_.data();
    adj_p_ = adj_.data();
    sync_rooms();
  }
  // Growth never changes logical state. If an allocation throws, the vectors that already grew
  // keep their larger capacity (as in revision 1) and the cached pointers/rooms are re-synced.
  struct StorageSync {
    Tape& t;
    ~StorageSync() { t.sync_storage(); }
  };
  void grow_nodes(size_t need) {
    const size_t n = grown_size(end_.size(), need, kMinNodeSlots);
    StorageSync sync{*this};
    end_.resize(n);
  }
  void grow_entries(size_t need) {
    const size_t n = grown_size(entry_slots(), need, kMinEntrySlots);
    StorageSync sync{*this};
    if (arg_.size() < n) arg_.resize(n);
    if (partial_.size() < n) partial_.resize(n);
  }
  QC_AAD_OUTLINE void materialize_adj() {
    if (adj_.size() < nn()) {
      const size_t n = grown_size(adj_.size(), std::max(nn(), end_.size()), kMinNodeSlots);
      StorageSync sync{*this};
      adj_.resize(n);
    }
    static_assert(std::numeric_limits<double>::is_iec559, "all-zero bytes must be +0.0");
    std::memset(adj_p_ + n_adj_, 0, (nn() - n_adj_) * sizeof(double));
    n_adj_ = nn();
  }

  // Slow path of the recorders. Performs the EXACT index-limit check for one new node with
  // `n_act` dependencies (std::overflow_error before any mutation, as in revision 1), then makes
  // sure the backing store can stage `stage` dependency slots plus one node and that the node
  // has an identity. Nothing here changes the live prefix.
  QC_AAD_OUTLINE void make_room(size_t n_act, size_t stage) {
    check_representable_append(nn(), 1, ne(), n_act, max_nodes_, max_entries_);
    StorageSync sync{*this};
    if (nn() >= end_.size()) grow_nodes(nn() + 1);
    if (stage > entry_slots() - ne()) grow_entries(ne() + stage);
    acquire_ids();
  }

  // Commits one node whose dependencies were staged at [ne(), new_entries). The caller
  // has already secured storage, index limits and an identity, so this cannot fail.
  QC_AAD_INLINE Node commit_node(size_t new_entries) {
    const size_t k = nn();
    end_p_[k] = uint32_t(new_entries);
    cnt_ = (uint64_t(new_entries) << 32) | uint64_t(k + 1);
    return Node(k);
  }
  // Identity of a node of the newest segment (the node just committed).
  QC_AAD_INLINE uint64_t tip_id(Node k) const { return top_base_ + uint64_t(size_t(k) - top_start_); }

  Node new_input() {
    // Exactly the conditions under which make_room(0, 0) would neither throw nor change anything
    // (a node slot exists, the index limit admits one more node, an identity is reserved).
    const size_t k = nn();
    if (!(top_open_ && k < id_room_ && k < end_.size() && k < max_nodes_)) make_room(0, 0);
    const Node n = commit_node(ne());
    sync_rooms();  // a node without dependencies consumes node budget only
    return n;
  }

  // Operation-level recorder used by naive::Var: one node with `k` (1 or 2) dependencies whose
  // handles were already identity-checked by the caller. Bounds check, exact index-limit check,
  // staging and commit happen as one step.
  Node append_node(const Node* args, const double* partials, size_t k) {
    for (size_t i = 0; i < k; ++i)
      if (args[i] < 0 || size_t(args[i]) >= nn())
        throw std::out_of_range("aad: dependency node index out of range");
    make_room(k, k);
    for (size_t i = 0; i < k; ++i) {
      arg_p_[ne() + i] = args[i];
      par_p_[ne() + i] = partials[i];
    }
    const Node node = commit_node(ne() + k);
    sync_rooms();
    return node;
  }

  size_t nn() const { return size_t(uint32_t(cnt_)); }
  size_t ne() const { return size_t(cnt_ >> 32); }
  void set_nn(size_t n) { cnt_ = (cnt_ & ~uint64_t(0xffffffffu)) | uint64_t(n); }
  void set_ne(size_t e) { cnt_ = uint64_t(uint32_t(cnt_)) | (uint64_t(e) << 32); }

  // ---- recorder hot block (read by every statement) ----
  // cnt_ is the only field the fast path writes; it is loaded and stored alone (8 bytes), and
  // its neighbour n_adj_ is never read by the fast path, so no wider load ever overlaps a
  // pending store of it. The read-only fields are laid out in pairs for paired loads.
  uint64_t cnt_ = 0;       // live node count (low 32 bits) | live dependency count (high 32 bits)
  size_t n_adj_ = 0;       // materialized adjoints (<= live nodes)
  uint64_t top_base_ = 0;  // identity of node top_start_ (newest segment; 0 when the tape is empty)
  size_t top_start_ = 0;   // first node of the newest segment
  uint64_t old_base_ = 0;  // cached older segment: first identity,
  uint64_t old_len_ = 0;   //   number of live identities (0 = no cached segment)
  mutable uint64_t room_key_ = 0xffffffffu;  // recorder fast-path limit on the packed counter (see sync_rooms())
  const uint64_t uid_;
  int32_t* arg_p_ = nullptr;
  double* par_p_ = nullptr;
  uint32_t* end_p_ = nullptr;
  double* adj_p_ = nullptr;
  // ---- cold state ----
  const size_t max_nodes_;
  const size_t max_entries_;
  const uint64_t max_clear_epoch_;
  size_t old_start_ = 0;   // cached older segment: first node
  size_t id_room_ = 0;     // identities are reserved for nodes [top_start_, id_room_) while top_open_
  mutable uint64_t spare_lo_ = 0;  // reserved-but-unissued identity run kept for the next segment
  mutable size_t spare_cnt_ = 0;
  mutable bool top_open_ = false;  // the newest segment may still take nodes (sealed by mark())
  std::vector<uint32_t> end_;
  std::vector<Seg> segs_;
  std::vector<int32_t> arg_;
  std::vector<double> partial_;
  std::vector<double> adj_;
  uint64_t clear_epoch_ = 0;  // incremented on clear() to invalidate pre-clear marks
};

// RAII: make a tape the active one for this thread (non-copyable, non-movable). Guards are
// linked into a thread-local intrusive chain so that ~Tape() can null the saved `prev` of
// every guard shadowing the dying tape. A guard must be destroyed on the thread that
// created it; the destructor unlinks itself wherever it sits in the chain, so even a
// non-LIFO (heap-allocated) guard cannot leave a dangling chain link.
struct UseTape {
  Tape* prev;
  explicit UseTape(Tape& t) : prev(Tape::active()), up_(Tape::use_top()) {
    Tape::use_top() = this;
    Tape::active() = &t;
  }
  UseTape(const UseTape&) = delete;
  UseTape& operator=(const UseTape&) = delete;
  UseTape(UseTape&&) = delete;
  UseTape& operator=(UseTape&&) = delete;
  ~UseTape() {
    if (Tape::use_top() == this) {
      Tape::use_top() = up_;
      Tape::active() = prev;
      return;
    }
    for (UseTape* u = Tape::use_top(); u; u = u->up_) {
      if (u->up_ == this) {
        u->up_ = up_;
        u->prev = prev;
        break;
      }
    }
  }

 private:
  friend class Tape;
  UseTape* up_;  // next-outer live guard on this thread
};

inline Tape::~Tape() {
  if (active() == this) active() = nullptr;
  for (UseTape* u = use_top(); u; u = u->up_)
    if (u->prev == this) u->prev = nullptr;
}

// ---- expression templates --------------------------------------------------
// Chain-rule weight of a child: an exact 0.0 when the incoming weight is zero (so an infinite
// or NaN local partial behind a zero weight records 0.0, never 0 * inf = NaN), else w * p.
QC_AAD_INLINE double chain_weight(double w, double p) {
  const double m = w * p;
#if defined(__GNUC__) && !defined(__clang__)
  // Shifting out the sign bit leaves zero exactly for +0.0 and -0.0 (never for a NaN).
  const uint64_t b = std::bit_cast<uint64_t>(m);
  return std::bit_cast<double>((std::bit_cast<uint64_t>(w) << 1) == 0 ? uint64_t{0} : b);
#else
  return w == 0.0 ? 0.0 : m;
#endif
}

template <class E>
struct Expr {
  QC_AAD_INLINE const E& self() const { return static_cast<const E&>(*this); }
};

template <class L, class R, class Op> struct Bin;
template <class A, class Op> struct Un;
struct Leaf;

// What an expression node stores for an operand: a Leaf (value, identity, node index) for an AD
// handle, and the operand itself otherwise.
template <class E> struct Operand { using type = E; };
template <> struct Operand<AD> { using type = Leaf; };

struct Const : Expr<Const> {
  double v;
  static constexpr int kLeaves = 0;
  static constexpr bool kCalls = false;
  QC_AAD_INLINE explicit Const(double x) : v(x) {}
  QC_AAD_INLINE double value() const { return v; }
  bool active() const { return false; }

 private:
  friend class AD;
  template <class, class, class> friend struct Bin;
  template <class, class> friend struct Un;
  QC_AAD_INLINE bool live_fast(const Tape::Probe&) const { return true; }
  QC_AAD_INLINE bool live_top(uint64_t, uint64_t) const { return true; }
  QC_AAD_INLINE bool live_or_passive(const Tape::Probe&) const { return true; }
  QC_AAD_INLINE void push_at(double, int32_t*, double*, size_t) const {}
  QC_AAD_INLINE void collect(double, Tape::LeafRec*, size_t) const {}
};

class AD : public Expr<AD> {
 public:
  static constexpr int kLeaves = 1;
  static constexpr bool kCalls = false;
  QC_AAD_INLINE AD() : v_(0.0), id_(0), n_(int64_t(Tape::kPassive)) {}
  QC_AAD_INLINE AD(double x) : v_(x), id_(0), n_(int64_t(Tape::kPassive)) {}  // NOLINT: passive constant
  QC_AAD_INLINE AD(const AD& o) : v_(o.v_), id_(o.id_), n_(o.n_) {}
  QC_AAD_INLINE AD& operator=(const AD& o) {
    const double v = o.v_;
    const uint64_t id = o.id_;
    const int64_t n = o.n_;
    v_ = v;
    id_ = id;
    n_ = n;
    return *this;
  }

  template <class E>
  QC_AAD_INLINE AD(const Expr<E>& e) { assign(e.self()); }  // NOLINT
  template <class E>
  QC_AAD_INLINE AD& operator=(const Expr<E>& e) { assign(e.self()); return *this; }
  QC_AAD_INLINE AD& operator=(double x) { set_passive(x); return *this; }

  void make_input() {
    Tape* t = Tape::active();
    if (!t) throw std::logic_error("aad: make_input() requires an active Tape");
    const Tape::Node node = t->new_input();
    n_ = int64_t(node);
    id_ = t->tip_id(node);
  }

  QC_AAD_INLINE double value() const { return v_; }
  Tape::Node node() const { return Tape::Node(n_); }
  uint64_t id() const { return id_; }
  // True when this handle is attached to a tape node (regardless of whether that tape is still live).
  bool active() const { return id_ != 0; }
  void require_live_if_active() const {
    if (!active()) return;
    Tape* t = Tape::active();
    if (!t)
      throw std::logic_error("aad: active AD operand used with no active Tape (ended UseTape scope or destroyed Tape)");
    if (!t->is_live(Tape::Node(n_), id_))
      throw std::logic_error("aad: active AD variable used on a foreign, destroyed, rewound, or cleared Tape");
  }
  double& adjoint() const {
    Tape* t = Tape::active();
    if (n_ == int64_t(Tape::kPassive) || !t || !t->is_live(Tape::Node(n_), id_))
      throw std::logic_error("aad: adjoint() called on passive, foreign-tape, destroyed, or invalidated AD handle");
    t->ensure_adj();
    return t->adj_p_[size_t(n_)];
  }

  template <class E> AD& operator+=(const Expr<E>& e);
  template <class E> AD& operator-=(const Expr<E>& e);
  template <class E> AD& operator*=(const Expr<E>& e);
  template <class E> AD& operator/=(const Expr<E>& e);
  AD& operator+=(double x);
  AD& operator-=(double x);
  AD& operator*=(double x);
  AD& operator/=(double x);

 private:
  template <class, class, class> friend struct Bin;
  template <class, class> friend struct Un;
  friend struct Leaf;

  [[noreturn]] QC_AAD_COLD static void throw_stale() {
    throw std::logic_error("aad: active AD variable used on a foreign, destroyed, rewound, or cleared Tape");
  }
  [[noreturn]] QC_AAD_COLD static void throw_no_tape() {
    throw std::logic_error("aad: active AD operand used with no active Tape (ended UseTape scope or destroyed Tape)");
  }

  // ---- identity check of one leaf -------------------------------------------------------------
  // A handle's 64-bit id is process-wide unique and never reissued, and the id and node fields
  // of an AD are private and always set together, so "this id is currently live on the active
  // tape" is exactly "this handle was issued by the active tape object, in its current clear
  // epoch, for a node that has not been rewound away" - the same set of handles revision 1
  // accepted through its owner-address + tape-uid + per-node-id comparison. A passive handle
  // has id 0, which is never live.
  //
  // Fast form: an unsigned range test against the newest segment, then one against the cached
  // older segment; no load from the tape. A handle that fails both is not rejected: the
  // statement takes the slow path, which resolves the id exactly.
  QC_AAD_INLINE bool live_fast(const Tape::Probe& pr) const {
    return (id_ - pr.top_base) < pr.top_len || (id_ - pr.old_base) < pr.old_len;
  }
  QC_AAD_INLINE bool live_top(uint64_t tb, uint64_t tl) const { return (id_ - tb) < tl; }
  QC_AAD_INLINE bool live_or_passive(const Tape::Probe& pr) const { return id_ == 0 || live_fast(pr); }
  // Stage this leaf's dependency at a compile-time slot offset (every leaf of the statement is
  // live on the active tape).
  QC_AAD_INLINE void push_at(double w, int32_t* arg, double* par, size_t off) const {
    arg[off] = int32_t(n_);
    par[off] = w;
  }
  // Hand this leaf to the slow recorder (which resolves its identity exactly).
  QC_AAD_INLINE void collect(double w, Tape::LeafRec* buf, size_t off) const { buf[off] = Tape::LeafRec{id_, w, Tape::Node(n_)}; }

  QC_AAD_INLINE void set_passive(double v) { v_ = v; n_ = int64_t(Tape::kPassive); id_ = 0; }
  QC_AAD_INLINE void set_node(double v, Tape::Node node, uint64_t id) {
    v_ = v;
    n_ = int64_t(node);
    id_ = id;
  }

  // Statement recorder, fast path: a tape is active, every leaf is live on it (so every leaf is
  // active and the dependency count equals the compile-time leaf count), and storage, index
  // limits and an identity for the new node are already secured. One combined test selects it.
  // Anything else (but see patch 3) hands the leaves (index, identity, chain-rule weight) to
  // record_slow(); the expression object itself never escapes, so it stays in registers on the fast path.
  template <class E>
  QC_AAD_INLINE void assign(const E& e) {
    const double v = e.value();
    if constexpr (E::kLeaves == 0) {
      set_passive(v);
    } else {
      constexpr size_t kStage = size_t(E::kLeaves);
      Tape* const t = Tape::active();
      if (t != nullptr) [[likely]] {
        const uint64_t c = t->cnt_;
        const size_t k = size_t(uint32_t(c));
        const size_t open = size_t(c >> 32);
        const uint64_t tb = t->top_base_;
        const uint64_t tl = uint64_t(k - t->top_start_);
        const uint64_t ol = t->old_len_;
        constexpr uint64_t kInc = (uint64_t(kStage) << 32) | 1u;
        const uint64_t nc = c + kInc;
        if (kStage <= Tape::kFastLeafCap && nc <= t->room_key_ &&
            (ol == 0 ? e.live_top(tb, tl) : e.live_fast(Tape::Probe{tb, tl, t->old_base_, ol}))) [[likely]] {
          int32_t na[kStage];
          double pa[kStage];
          e.push_at(1.0, na, pa, 0);
          int32_t* const ap = t->arg_p_ + open;
          double* const pp = t->par_p_ + open;
          for (size_t j = 0; j < kStage; ++j) ap[j] = na[j];
          for (size_t j = 0; j < kStage; ++j) pp[j] = pa[j];
          t->end_p_[k] = uint32_t(open + kStage);
          t->cnt_ = nc;
          set_node(v, Tape::Node(k), tb + tl);
          return;
        }
        // Passive and live operands mixed: record the live ones, in operand order, exactly as
        // record_slow() does. This path is used only where it pays (see patch 3 in the header).
        if constexpr (kStage >= 4 && E::kCalls) {
          if (kStage <= Tape::kFastLeafCap && nc <= t->room_key_ && e.live_or_passive(Tape::Probe{tb, tl, t->old_base_, ol})) {
            int32_t na[kStage];
            double pa[kStage];
            e.push_at(1.0, na, pa, 0);
            size_t w = open;
            for (size_t j = 0; j < kStage; ++j) {
              if (na[j] < 0) continue;
              t->arg_p_[w] = na[j];
              t->par_p_[w] = pa[j];
              ++w;
            }
            if (w == open) {
              set_passive(v);
              return;
            }
            t->end_p_[k] = uint32_t(w);
            t->cnt_ = (uint64_t(w) << 32) | uint64_t(k + 1);
            set_node(v, Tape::Node(k), tb + tl);
            return;
          }
        }
      }
      Tape::LeafRec leaves[kStage];
      e.collect(1.0, leaves, 0);
      const SlowResult r = record_slow(t, leaves, kStage);
      if (r.n == Tape::kPassive) {
        set_passive(v);
      } else {
        set_node(v, r.n, r.id);
      }
    }
  }
  // Statement recorder, slow path (out of line, shared by every expression shape): no active
  // tape, a passive or older-segment leaf, a stale handle, an index limit, storage growth, or a
  // new identity run. It is a static function that returns the new node by value, so the
  // assigned variable's address never escapes and it can stay in registers on the fast path.
  // A returned node of kPassive means "the result is a passive value".
  struct SlowResult {
    uint64_t id;
    Tape::Node n;
  };
  QC_AAD_OUTLINE static SlowResult record_slow(Tape* const t, const Tape::LeafRec* const leaves, const size_t k) {
    if (!t) {
      // Fail closed: an expression with a tape-attached operand must never silently
      // degrade to a passive value (dropping its gradient) when no Tape is active.
      for (size_t i = 0; i < k; ++i)
        if (leaves[i].n != Tape::kPassive) throw_no_tape();
      return {0, Tape::kPassive};
    }
    // (1) Identity-check every active leaf exactly. Nothing has been written yet, so a rejected
    //     statement leaves logical tape state, backing capacity and buffer addresses unchanged.
    size_t n_act = 0;
    for (size_t i = 0; i < k; ++i) {
      if (leaves[i].n == Tape::kPassive) continue;
      const uint64_t id = leaves[i].id;
      if (id - t->old_base_ >= t->old_len_ && id - t->top_base_ >= uint64_t(t->nn() - t->top_start_) &&
          !t->id_live_slow(id))
        throw_stale();
      ++n_act;
    }
    if (n_act == 0) return {0, Tape::kPassive};
    // (2) Exact index-limit check for n_act dependencies (std::overflow_error before any
    //     mutation), storage for the leaf bound, and an identity for the node.
    //     The recorder's room test (see sync_rooms()) covers all of that when it holds for k
    //     dependencies, and then make_room() would change nothing. The room key stays valid: the
    //     node consumes one unit of node budget and at least one entry.
    const bool secured = k <= Tape::kFastLeafCap && t->cnt_ + ((uint64_t(k) << 32) | 1u) <= t->room_key_;
    if (!secured) t->make_room(n_act, k);
    // (3) Stage the chain-rule partials above the committed prefix, then commit the node.
    size_t w = t->ne();
    for (size_t i = 0; i < k; ++i) {
      if (leaves[i].n == Tape::kPassive) continue;
      t->arg_p_[w] = leaves[i].n;
      t->par_p_[w] = leaves[i].w;
      ++w;
    }
    const Tape::Node node = t->commit_node(w);
    if (!secured) t->sync_rooms();
    return {t->tip_id(node), node};
  }

  // The whole handle is what the recorder reads for a leaf and writes for a result.
  double v_;
  uint64_t id_;
  int64_t n_;  // node index (Tape::Node range); 64-bit so that id_ and n_ load and store as one pair
};

// A captured AD operand. An expression keeps its operands by value, so an expression object stays
// valid when a variable it was built from is reassigned. The copy constructors of Leaf, Bin and Un copy one scalar at a time: a defaulted
// copy is a block copy, which GCC on x86-64 leaves in the recorder (a string move per nested
// expression, and 16-byte loads that wait for the 8-byte stores before them).
struct Leaf {
  QC_AAD_INLINE Leaf(const AD& x) : v(x.v_), id(x.id_), n(x.n_) {}  // NOLINT: implicit capture
  QC_AAD_INLINE Leaf(const Leaf& o) : v(o.v), id(o.id), n(o.n) {}
  Leaf& operator=(const Leaf&) = default;
  QC_AAD_INLINE double value() const { return v; }
  bool active() const { return n != int64_t(Tape::kPassive); }
  QC_AAD_INLINE bool live_fast(const Tape::Probe& pr) const {
    if ((id - pr.top_base) < pr.top_len) return true;
    if ((id - pr.old_base) < pr.old_len) [[likely]] return true;
    return false;
  }
  QC_AAD_INLINE bool live_top(uint64_t tb, uint64_t tl) const { return (id - tb) < tl; }
  QC_AAD_INLINE bool live_or_passive(const Tape::Probe& pr) const { return id == 0 || live_fast(pr); }
  QC_AAD_INLINE void push_at(double w, int32_t* arg, double* par, size_t off) const {
    arg[off] = int32_t(n);
    par[off] = w;
  }
  QC_AAD_INLINE void collect(double w, Tape::LeafRec* buf, size_t off) const { buf[off] = Tape::LeafRec{id, w, Tape::Node(n)}; }

 private:
  double v;
  uint64_t id;
  int64_t n;
};

// Binary expression node: holds its operands by value and caches its own value.
template <class L, class R, class Op>
struct Bin : Expr<Bin<L, R, Op>> {
  static constexpr int kLeaves = L::kLeaves + R::kLeaves;
  static constexpr bool kCalls = L::kCalls || R::kCalls;
  QC_AAD_INLINE Bin(const L& a, const R& b) : l(a), r(b), v(Op::f(a.value(), b.value())) {}
  QC_AAD_INLINE Bin(const Bin& o) : l(o.l), r(o.r), v(o.v) {}
  Bin& operator=(const Bin&) = default;
  QC_AAD_INLINE double value() const { return v; }
  bool active() const { return l.active() || r.active(); }

 private:
  friend class AD;
  template <class, class, class> friend struct Bin;
  template <class, class> friend struct Un;
  QC_AAD_INLINE bool live_fast(const Tape::Probe& pr) const {
    if constexpr (L::kLeaves > 0) {
      if (!l.live_fast(pr)) [[unlikely]] return false;
    }
    if constexpr (R::kLeaves > 0) {
      if (!r.live_fast(pr)) [[unlikely]] return false;
    }
    return true;
  }
  QC_AAD_INLINE bool live_top(uint64_t tb, uint64_t tl) const {
    bool ok = true;
    if constexpr (L::kLeaves > 0) ok = ok & l.live_top(tb, tl);
    if constexpr (R::kLeaves > 0) ok = ok & r.live_top(tb, tl);
    return ok;
  }
  QC_AAD_INLINE bool live_or_passive(const Tape::Probe& pr) const { return l.live_or_passive(pr) && r.live_or_passive(pr); }
  // A zero incoming weight is forwarded as an exact 0.0 (never 0 * partial), so an infinite or
  // NaN local partial behind a zero weight records 0.0 instead of NaN.
  QC_AAD_INLINE void push_at(double w, int32_t* arg, double* par, size_t off) const {
    if constexpr (L::kLeaves > 0) l.push_at(chain_weight(w, Op::dl(l.value(), r.value(), v)), arg, par, off);
    if constexpr (R::kLeaves > 0) r.push_at(chain_weight(w, Op::dr(l.value(), r.value(), v)), arg, par, off + size_t(L::kLeaves));
  }
  QC_AAD_INLINE void collect(double w, Tape::LeafRec* buf, size_t off) const {
    const bool z = (w == 0.0);
    if constexpr (L::kLeaves > 0) l.collect(z ? 0.0 : w * Op::dl(l.value(), r.value(), v), buf, off);
    if constexpr (R::kLeaves > 0) r.collect(z ? 0.0 : w * Op::dr(l.value(), r.value(), v), buf, off + size_t(L::kLeaves));
  }

  typename Operand<L>::type l;
  typename Operand<R>::type r;
  double v;
};

template <class A, class Op>
struct Un : Expr<Un<A, Op>> {
  static constexpr int kLeaves = A::kLeaves;
  static constexpr bool kCalls = A::kCalls || Op::kCall;
  // An operation whose value and derivative come from one library call (sin/cos: one sincos
  // call instead of a sin call and a cos call) computes both here; every other operation
  // computes its derivative when the statement is recorded.
  QC_AAD_INLINE Un(const A& x, double kk = 0.0) : a(x), v(0.0), k(kk), dd(0.0) {
    if constexpr (Op::kJoint) Op::fd(x.value(), v, dd); else v = Op::f(x.value(), kk);
  }
  QC_AAD_INLINE Un(const Un& o) : a(o.a), v(o.v), k(o.k), dd(o.dd) {}
  Un& operator=(const Un&) = default;
  QC_AAD_INLINE double deriv() const {
    if constexpr (Op::kJoint) return dd; else return Op::d(a.value(), v, k);
  }
  QC_AAD_INLINE double value() const { return v; }
  bool active() const { return a.active(); }

 private:
  friend class AD;
  template <class, class, class> friend struct Bin;
  template <class, class> friend struct Un;
  QC_AAD_INLINE bool live_fast(const Tape::Probe& pr) const {
    if constexpr (A::kLeaves > 0) return a.live_fast(pr);
    return true;
  }
  QC_AAD_INLINE bool live_top(uint64_t tb, uint64_t tl) const {
    if constexpr (A::kLeaves > 0) return a.live_top(tb, tl);
    return true;
  }
  QC_AAD_INLINE bool live_or_passive(const Tape::Probe& pr) const { return a.live_or_passive(pr); }
  QC_AAD_INLINE void push_at(double w, int32_t* arg, double* par, size_t off) const {
    if constexpr (A::kLeaves > 0) a.push_at(chain_weight(w, deriv()), arg, par, off);
  }
  QC_AAD_INLINE void collect(double w, Tape::LeafRec* buf, size_t off) const {
    if constexpr (A::kLeaves > 0) a.collect(w == 0.0 ? 0.0 : w * deriv(), buf, off);
  }

  typename Operand<A>::type a;
  double v, k, dd;
};

struct OpAdd { static double f(double a, double b) { return a + b; } static double dl(double, double, double) { return 1; } static double dr(double, double, double) { return 1; } };
struct OpSub { static double f(double a, double b) { return a - b; } static double dl(double, double, double) { return 1; } static double dr(double, double, double) { return -1; } };
struct OpMul { static double f(double a, double b) { return a * b; } static double dl(double, double b, double) { return b; } static double dr(double a, double, double) { return a; } };
struct OpDiv { static double f(double a, double b) { return a / b; } static double dl(double, double b, double) { return 1 / b; } static double dr(double, double b, double v) { return -v / b; } };

// sin and cos of one argument from one call (bit-identical at every optimization level: the
// same library entry point is called at -O0 and at -O3).
QC_AAD_INLINE void sincos_of(double a, double& s, double& c) {
#if defined(__APPLE__)
  const struct __double2 r = __sincos_stret(a);
  s = r.__sinval;
  c = r.__cosval;
#elif defined(__GLIBC__) && defined(_GNU_SOURCE)
  ::sincos(a, &s, &c);
#else
  s = std::sin(a);
  c = std::cos(a);
#endif
}

struct OpNeg   { static constexpr bool kJoint = false, kCall = false; static double f(double a, double) { return -a; } static double d(double, double, double) { return -1; } };
struct OpExp   { static constexpr bool kJoint = false, kCall = true; static double f(double a, double) { return std::exp(a); } static double d(double, double v, double) { return v; } };
struct OpExpm1 { static constexpr bool kJoint = false, kCall = true; static double f(double a, double) { return std::expm1(a); } static double d(double a, double, double) { return std::exp(a); } };
struct OpLog   { static constexpr bool kJoint = false, kCall = true; static double f(double a, double) { return std::log(a); } static double d(double a, double, double) { return 1 / a; } };
struct OpSqrt { static constexpr bool kJoint = false, kCall = false; static double f(double a, double) { return std::sqrt(a); } static double d(double, double v, double) { return 0.5 / v; } };
// kJoint operations produce value and derivative together (Un's constructor calls fd()).
struct OpSin {
  static constexpr bool kJoint = true, kCall = true;
  QC_AAD_INLINE static void fd(double a, double& v, double& d) { sincos_of(a, v, d); }
};
struct OpCos {
  static constexpr bool kJoint = true, kCall = true;
  QC_AAD_INLINE static void fd(double a, double& v, double& d) {
    double s;
    sincos_of(a, s, v);
    d = -s;
  }
};
struct OpPowK {
  static constexpr bool kJoint = false, kCall = true;
  static double f(double a, double k) { return std::pow(a, k); }
  static double d(double a, double v, double k) {
    if (k == 0.0) return 0.0;
    // From 2^53 on, k is an even integer and k - 1 may round to an even number. Then the sign has to come
    // from elsewhere: a^(k-1) is v / a, and at -0 and -infinity it is -|a|^(k-1).
    if (std::signbit(a) && std::fabs(k) >= 0x1p53 && std::isfinite(k)) [[unlikely]]
      return a < 0.0 && std::isfinite(a) ? k * (v / a) : -k * std::pow(-a, k - 1.0);
    return k * std::pow(a, k - 1.0);
  }
};
struct OpMaxK { static constexpr bool kJoint = false, kCall = false; static double f(double a, double k) { return a > k ? a : k; } static double d(double a, double, double k) { return a > k ? 1.0 : 0.0; } };
struct OpAbs  { static constexpr bool kJoint = false, kCall = false; static double f(double a, double) { return std::fabs(a); } static double d(double a, double, double) { return a >= 0 ? 1.0 : -1.0; } };
struct OpNcdf {
  static constexpr bool kJoint = false, kCall = true;
  static constexpr double kInvSqrt2 = 1.0 / std::numbers::sqrt2;
  static constexpr double kInvSqrt2Pi = std::numbers::inv_sqrtpi * kInvSqrt2;
  static double f(double a, double) { return 0.5 * std::erfc(-a * kInvSqrt2); }
  static double d(double a, double, double) { return kInvSqrt2Pi * std::exp(-0.5 * a * a); }
};


#define QC_AAD_BINOP(OP, NAME)                                                                       \
  template <class A, class B>                                                                        \
  QC_AAD_INLINE Bin<A, B, NAME> operator OP(const Expr<A>& a, const Expr<B>& b) { return {a.self(), b.self()}; } \
  template <class A>                                                                                 \
  QC_AAD_INLINE Bin<A, Const, NAME> operator OP(const Expr<A>& a, double b) { return {a.self(), Const(b)}; }   \
  template <class B>                                                                                 \
  QC_AAD_INLINE Bin<Const, B, NAME> operator OP(double a, const Expr<B>& b) { return {Const(a), b.self()}; }
QC_AAD_BINOP(+, OpAdd)
QC_AAD_BINOP(-, OpSub)
QC_AAD_BINOP(*, OpMul)
QC_AAD_BINOP(/, OpDiv)
#undef QC_AAD_BINOP

template <class A> QC_AAD_INLINE Un<A, OpNeg> operator-(const Expr<A>& a) { return {a.self()}; }
template <class A> QC_AAD_INLINE Un<A, OpExp> exp(const Expr<A>& a) { return {a.self()}; }
template <class A> QC_AAD_INLINE Un<A, OpExpm1> expm1(const Expr<A>& a) { return {a.self()}; }
template <class A> QC_AAD_INLINE Un<A, OpLog> log(const Expr<A>& a) { return {a.self()}; }
template <class A> QC_AAD_INLINE Un<A, OpSqrt> sqrt(const Expr<A>& a) { return {a.self()}; }
template <class A> QC_AAD_INLINE Un<A, OpSin> sin(const Expr<A>& a) { return {a.self()}; }
template <class A> QC_AAD_INLINE Un<A, OpCos> cos(const Expr<A>& a) { return {a.self()}; }
template <class A> QC_AAD_INLINE Un<A, OpAbs> abs(const Expr<A>& a) { return {a.self()}; }
template <class A> QC_AAD_INLINE Un<A, OpNcdf> ncdf(const Expr<A>& a) { return {a.self()}; }
template <class A> QC_AAD_INLINE Un<A, OpPowK> pow(const Expr<A>& a, double k) { return {a.self(), k}; }
template <class A> QC_AAD_INLINE Un<A, OpMaxK> max(const Expr<A>& a, double k) { return {a.self(), k}; }
template <class A> QC_AAD_INLINE Un<A, OpMaxK> max(double k, const Expr<A>& a) { return {a.self(), k}; }
template <class A> inline double value(const Expr<A>& a) { return a.self().value(); }
inline double value(double a) { return a; }

template <class E> AD& AD::operator+=(const Expr<E>& e) { return *this = *this + e; }
template <class E> AD& AD::operator-=(const Expr<E>& e) { return *this = *this - e; }
template <class E> AD& AD::operator*=(const Expr<E>& e) { return *this = *this * e; }
template <class E> AD& AD::operator/=(const Expr<E>& e) { return *this = *this / e; }
inline AD& AD::operator+=(double x) { return *this = *this + x; }
inline AD& AD::operator-=(double x) { return *this = *this - x; }
inline AD& AD::operator*=(double x) { return *this = *this * x; }
inline AD& AD::operator/=(double x) { return *this = *this / x; }

template <class A, class B> inline bool operator<(const Expr<A>& a, const Expr<B>& b) { return value(a) < value(b); }
template <class A, class B> inline bool operator>(const Expr<A>& a, const Expr<B>& b) { return value(a) > value(b); }
template <class A> inline bool operator<(const Expr<A>& a, double b) { return value(a) < b; }
template <class A> inline bool operator>(const Expr<A>& a, double b) { return value(a) > b; }

// ---- operation-level reference type (with full tape-instance & node-identity checks) ----
// naive::Var has public fields, so every operation checks all of them (owner address, tape uid,
// node index and node id) instead of relying on the id alone.
namespace naive {
struct Var {
  double v = 0;
  Tape::Node n = Tape::kPassive;
  std::uintptr_t owner_addr = 0;
  uint64_t tape_uid = 0;
  uint64_t id = 0;
  Var() = default;
  Var(double x) : v(x) {}  // NOLINT
  void make_input() {
    Tape* t = Tape::active();
    if (!t) throw std::logic_error("aad::naive: make_input() requires an active Tape");
    n = t->new_input();
    owner_addr = reinterpret_cast<std::uintptr_t>(t);
    tape_uid = t->uid();
    id = t->node_id(n);
  }
  static void check_live(const Var& a, const Tape& t) {
    if (a.n != Tape::kPassive && !t.handle_ok(a.owner_addr, a.tape_uid, a.n, a.id))
      throw std::logic_error("aad::naive: variable belongs to a foreign, destroyed, rewound, or cleared Tape");
  }
  bool active() const { return n != Tape::kPassive; }
  void require_live_if_active() const {
    if (n == Tape::kPassive) return;
    check_live(*this, require_tape());
  }
  // Identity-checked adjoint access (mirrors AD::adjoint()): std::logic_error for passive,
  // foreign-tape, destroyed, rewound, cleared, reused-slot handles or when no tape is active.
  double& adjoint() const {
    Tape* t = Tape::active();
    if (n == Tape::kPassive || !t || !t->handle_ok(owner_addr, tape_uid, n, id))
      throw std::logic_error("aad::naive: adjoint() called on passive, foreign-tape, destroyed, or invalidated handle");
    return t->adjoint(n, id);
  }
  // Fail closed: active operands require an active Tape (never silently become passive).
  static Tape& require_tape() {
    Tape* t = Tape::active();
    if (!t)
      throw std::logic_error("aad::naive: active variable used with no active Tape (ended UseTape scope or destroyed Tape)");
    return *t;
  }
  static Var unary(double v, const Var& a, double da) {
    Var r(v);
    if (a.n == Tape::kPassive) return r;
    Tape* t = &require_tape();
    check_live(a, *t);
    // append_node() checks the index limits before mutating and commits the node as one step,
    // so a rejected or failed operation leaves the tape unchanged.
    const Tape::Node node = t->append_node(&a.n, &da, 1);
    r.n = node;
    r.owner_addr = reinterpret_cast<std::uintptr_t>(t);
    r.tape_uid = t->uid();
    r.id = t->node_id(node);
    return r;
  }
  static Var binary(double v, const Var& a, double da, const Var& b, double db) {
    Var r(v);
    if (a.n == Tape::kPassive && b.n == Tape::kPassive) return r;
    Tape* t = &require_tape();
    check_live(a, *t);
    check_live(b, *t);
    Tape::Node args[2];
    double partials[2];
    size_t n_act = 0;
    if (a.n != Tape::kPassive) { args[n_act] = a.n; partials[n_act] = da; ++n_act; }
    if (b.n != Tape::kPassive) { args[n_act] = b.n; partials[n_act] = db; ++n_act; }
    const Tape::Node node = t->append_node(args, partials, n_act);
    r.n = node;
    r.owner_addr = reinterpret_cast<std::uintptr_t>(t);
    r.tape_uid = t->uid();
    r.id = t->node_id(node);
    return r;
  }
};
inline Var operator+(const Var& a, const Var& b) { return Var::binary(a.v + b.v, a, 1, b, 1); }
inline Var operator-(const Var& a, const Var& b) { return Var::binary(a.v - b.v, a, 1, b, -1); }
inline Var operator*(const Var& a, const Var& b) { return Var::binary(a.v * b.v, a, b.v, b, a.v); }
inline Var operator/(const Var& a, const Var& b) { const double q = a.v / b.v; return Var::binary(q, a, 1 / b.v, b, -q / b.v); }
inline Var operator-(const Var& a) { return Var::unary(-a.v, a, -1); }
inline Var exp(const Var& a) { const double e = std::exp(a.v); return Var::unary(e, a, e); }
inline Var expm1(const Var& a) { return Var::unary(std::expm1(a.v), a, std::exp(a.v)); }
inline Var log(const Var& a) { return Var::unary(std::log(a.v), a, 1 / a.v); }
inline Var sqrt(const Var& a) { const double s = std::sqrt(a.v); return Var::unary(s, a, 0.5 / s); }
inline Var max(const Var& a, double k) {
  if (a.v > k) return Var::unary(a.v, a, 1.0);
  if (a.n != Tape::kPassive) Var::check_live(a, Var::require_tape());
  return Var(k);
}
inline Var& operator+=(Var& a, const Var& b) { return a = a + b; }
inline double value(const Var& a) { return a.v; }
}  // namespace naive

inline void require_live_if_active(double) {}
inline void require_live_if_active(const AD& a) { a.require_live_if_active(); }
inline void require_live_if_active(const naive::Var& a) { a.require_live_if_active(); }

inline uint64_t handle_id(double) { return 0ull; }
inline uint64_t handle_id(const AD& a) { return a.id(); }
inline uint64_t handle_id(const naive::Var& a) { return a.id; }

inline bool is_live_on_active(double) { return true; }
inline bool is_live_on_active(const AD& a) {
  if (!a.active()) return true;
  const Tape* t = Tape::active();
  return t != nullptr && t->is_live(a.node(), a.id());
}
inline bool is_live_on_active(const naive::Var& a) {
  if (!a.active()) return true;
  const Tape* t = Tape::active();
  return t != nullptr && a.owner_addr == reinterpret_cast<std::uintptr_t>(t) &&
         a.tape_uid == t->uid() && t->is_live(a.n, a.id);
}

}  // namespace qc::aad

#undef QC_AAD_INLINE
#undef QC_AAD_COLD
#undef QC_AAD_OUTLINE
