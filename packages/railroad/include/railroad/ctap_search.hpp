#pragma once

// ############## CTAP search over system states ###############
//
// The search of continuous-time anticipatory planning (ctap: docs/theoretical_framework.md in ctap-dev). It extends
// timed A* (timed_astar.hpp) in four ways:
//
//   1. Waits of a chosen length (Def 4.3). Besides the applicable actions, a free robot can wait until any
//      candidate time u: the times of pending effects plus the times the model names (deadlines, the end of the
//      arrival window), and for zero time when an effect is due now but has not fired (the left limit at the end of
//      a piece). A robot that is not free can only wait until it is (the commitment of Def 6.1).
//   2. A terminal cost at the goal (Eq 8.6b). A node where the model's goal holds gets a terminal child that costs
//      terminal_cost and is not expanded further; the search ends when it pops a terminal node.
//   3. Focal search. Among the open nodes with f <= (1 + epsilon) * min f, it expands the one with the lowest
//      secondary value. With epsilon = 0 (or no secondary) it is A*.
//   4. System states. A node's handle belongs to the model, which tracks what the world state does not (the open
//      tasks); the model adds a hash of it to the state's key.
//
//   g' = g + step_cost(s, move, s'),   f = g' + heuristic(s')
//
// Duplicates and time dominance (Eq 8.12) work as in timed A*: copies with the same key (fluents, pending effects at
// absolute times, the model's extra hash) are compared, and a copy is pruned if another was reached no later at no
// greater cost, after paying idle_cost for the wait between them.
//
// A Model provides:
//   using Handle = ...;
//   Handle make(const Handle &parent, const CtapMove &move, State &&s);  // the system state after the move
//   const State &state(const Handle &h);
//   double step_cost(const Handle &s, const CtapMove &move, const Handle &s2);
//   double heuristic(const Handle &s);
//   bool is_goal(const Handle &s);           // nothing open and the robot free: the plan ends here
//   double terminal_cost(const Handle &s);   // the cost of stopping (the end term)
//   std::size_t key_extra(const Handle &s);  // a hash of what the world state does not hold
//   std::vector<double> wait_times(const Handle &s);
//   double idle_cost(const Handle &s, double t0, double t1);  // if params.idle_slack
//   double secondary(const Handle &s);                        // if params.epsilon > 0
//   void check_interrupt();

#include "railroad/core.hpp"
#include "railroad/planner.hpp"
#include "railroad/state.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <limits>
#include <queue>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace railroad {

// ---------- Advancing the clock (adv(s, u), Eq 4.2) ----------

// Fire every pending effect due by u, in time order, then set the clock to u. Effects must be deterministic.
// If trace is given, it receives the state after each effect time (for completion times and step pieces).
inline State advance_to(const State &s, double u, std::vector<State> *trace = nullptr) {
  State out = s;
  while (!out.upcoming_effects().empty() && out.upcoming_effects().front().first <= u) {
    auto [t, effect] = out.upcoming_effects().front();
    if (effect->is_probabilistic()) throw std::runtime_error("advance_to: probabilistic effects are not supported");
    if (t > out.time()) {
      if (trace) trace->push_back(out);  // the state just before the clock moves on
      out.set_time(t);
    }
    out.pop_effect();
    auto triggered = collect_triggered_effects(*effect, out.fluents());
    out.update_with_effect(effect);
    for (const auto &e : triggered) out.queue_effect(e);
  }
  if (u > out.time()) {
    if (trace) trace->push_back(out);
    out.set_time(u);
  }
  if (trace) trace->push_back(out);
  return out;
}

inline bool robot_free(const State &s) {
  return std::any_of(s.fluents().begin(), s.fluents().end(), [](const Fluent &f) { return f.is_free(); });
}

// ---------- Search ----------

// A move is an action (an index into the actions) or a wait until a time.
struct CtapMove {
  long action = -1;  // -1: a wait
  double until = 0.0;
  bool is_wait() const { return action < 0; }
};

struct CtapParams {
  int budget = 20000;              // node expansions
  double epsilon = 0.0;            // focal bound; 0: A*
  bool idle_slack = false;         // the model prices waiting (idle_cost) in dominance
  double key_per_second = 1000.0;  // pending effects' times in keys are rounded to 1/this
  double seconds_left = -1.0;      // wall-clock budget; < 0: none
  int check_interval = 256;        // expansions between deadline and interrupt checks
};

struct CtapResult {
  std::vector<CtapMove> plan;
  double cost = std::numeric_limits<double>::infinity();
  bool success = false;  // a terminal node was reached
  bool timed_out = false;
  int expanded = 0;
  int generated = 0;
  int pushed = 0;
};

namespace ctap_detail {

struct Key {
  const State *state;
  std::vector<std::pair<std::int64_t, std::size_t>> pending;
  std::size_t extra;
  std::size_t hash;
};

inline Key make_key(const State &s, std::size_t extra, double per_second) {
  Key k{&s, {}, extra, 0};
  for (const auto &[t, e] : s.upcoming_effects()) {
    k.pending.emplace_back(static_cast<std::int64_t>(std::nearbyint(t * per_second)), e->hash());
  }
  std::sort(k.pending.begin(), k.pending.end());
  std::size_t h_fluents = 0;
  for (const auto &f : s.fluents()) {
    std::size_t x = f.hash();
    hash_combine(x, 0);
    h_fluents ^= x;
  }
  std::size_t h = 0;
  hash_combine(h, h_fluents);
  hash_combine(h, extra);
  for (const auto &[t, eh] : k.pending) {
    hash_combine(h, std::hash<std::int64_t>{}(t));
    hash_combine(h, eh);
  }
  k.hash = h;
  return k;
}

struct KeyHash {
  std::size_t operator()(const Key &k) const { return k.hash; }
};

struct KeyEq {
  bool operator()(const Key &a, const Key &b) const {
    return a.hash == b.hash && a.extra == b.extra && a.pending == b.pending &&
           a.state->fluents() == b.state->fluents();
  }
};

// (cost, time) of the copies of a key seen so far
using Table = std::unordered_map<Key, std::vector<std::pair<double, double>>, KeyHash, KeyEq>;

template <class Handle>
struct Node {
  Handle handle;
  const State *state;  // null for a terminal node
  long parent;         // -1 for the root
  CtapMove move;
  double g;
  double f;
  double h;
  bool terminal;
};

// OPEN, ordered by (f, h, insertion order)
using OpenEntry = std::tuple<double, double, long>;  // f, h, node

template <class Handle>
std::vector<CtapMove> plan_of(const std::deque<Node<Handle>> &nodes, long n) {
  std::vector<CtapMove> plan;
  for (; nodes[n].parent >= 0; n = nodes[n].parent) {
    if (!nodes[n].terminal) plan.push_back(nodes[n].move);
  }
  return {plan.rbegin(), plan.rend()};
}

}  // namespace ctap_detail

template <class Model>
CtapResult ctap_search(typename Model::Handle root, const std::vector<Action> &actions, Model &model,
                       const CtapParams &params) {
  using namespace ctap_detail;
  using Handle = typename Model::Handle;
  using Clock = std::chrono::steady_clock;
  const bool has_deadline = params.seconds_left >= 0;
  const auto deadline = Clock::now() + std::chrono::duration_cast<Clock::duration>(
                                           std::chrono::duration<double>(std::max(0.0, params.seconds_left)));
  const bool use_focal = params.epsilon > 0;

  std::unordered_map<const Action *, long> index_of;
  for (std::size_t i = 0; i < actions.size(); ++i) index_of[&actions[i]] = static_cast<long>(i);

  std::deque<Node<Handle>> nodes;  // never moves its elements: states and keys point into it
  Table closed, reached;
  std::set<OpenEntry> open;
  std::vector<char> in_focal;  // per node: already offered to the focal list
  // FOCAL: (secondary, f, node), smallest first
  std::priority_queue<std::tuple<double, double, long>, std::vector<std::tuple<double, double, long>>,
                      std::greater<>>
      focal;
  double focal_bound = -std::numeric_limits<double>::infinity();
  CtapResult result;

  // Copy (c, u) dominates copy (cost, t) of the same key if it is no later and, after paying for the wait between
  // them, no dearer (Eq 8.12). For a copy reached by a wait the comparison is strict: a wait's child costs exactly
  // its parent plus the wait, and must not be pruned by the parent it came from. A copy reached by an action is
  // pruned on a tie too: a round trip that costs what waiting costs (an objective that does not price requests
  // during the plan) adds nothing the wait does not.
  auto dominates = [&](double c, double u, double cost, double t, const Handle &s, bool strict) {
    if (u > t) return false;
    if (u == t) return c <= cost;
    const double wait = params.idle_slack ? model.idle_cost(s, u, t) : 0.0;
    const double slack = 1e-9 * std::max(1.0, std::abs(cost));
    return strict ? c + wait < cost - slack : c + wait <= cost + slack;
  };
  auto dominated = [&](const Table &table, const Key &k, double cost, double t, const Handle &s, bool strict) {
    auto it = table.find(k);
    if (it == table.end()) return false;
    for (const auto &[c, u] : it->second) {
      if (dominates(c, u, cost, t, s, strict)) return true;
    }
    return false;
  };

  auto push = [&](Node<Handle> &&node) {
    nodes.push_back(std::move(node));
    const long n = static_cast<long>(nodes.size() - 1);
    open.emplace(nodes[n].f, nodes[n].h, n);
    in_focal.push_back(0);
    if (use_focal && nodes[n].f <= focal_bound) {
      focal.emplace(nodes[n].terminal ? -std::numeric_limits<double>::infinity() : model.secondary(nodes[n].handle),
                    nodes[n].f, n);
      in_focal[n] = 1;
    }
    ++result.pushed;
  };

  // The next node to expand: the best by f (A*), or the best by secondary within the focal bound.
  auto pop = [&]() -> long {
    if (!use_focal) {
      const long n = std::get<2>(*open.begin());
      open.erase(open.begin());
      return n;
    }
    const double bound = (1.0 + params.epsilon) * std::get<0>(*open.begin());
    if (bound > focal_bound) {  // f_min rose: offer the open nodes now within the bound
      focal_bound = bound;
      for (auto it = open.begin(); it != open.end() && std::get<0>(*it) <= focal_bound; ++it) {
        const long n = std::get<2>(*it);
        if (in_focal[n]) continue;
        focal.emplace(nodes[n].terminal ? -std::numeric_limits<double>::infinity() : model.secondary(nodes[n].handle),
                      nodes[n].f, n);
        in_focal[n] = 1;
      }
    }
    while (true) {
      const long n = std::get<2>(focal.top());
      focal.pop();
      auto it = open.find(OpenEntry{nodes[n].f, nodes[n].h, n});
      if (it == open.end()) continue;  // already expanded
      open.erase(it);
      return n;
    }
  };

  auto add_child = [&](long parent, const CtapMove &move, State &&s2) {
    ++result.generated;
    Handle h2 = model.make(nodes[parent].handle, move, std::move(s2));
    const State *p2 = &model.state(h2);
    const double g = nodes[parent].g + model.step_cost(nodes[parent].handle, move, h2);
    Key k2 = make_key(*p2, model.key_extra(h2), params.key_per_second);
    const double t = p2->time();
    const bool strict = move.is_wait();
    if (dominated(closed, k2, g, t, h2, strict) || dominated(reached, k2, g, t, h2, strict)) return;
    auto &copies = reached[k2];
    std::vector<std::pair<double, double>> kept;
    for (const auto &[c, u] : copies) {  // drop the copies this one dominates
      if (!dominates(g, t, c, u, h2, true)) kept.emplace_back(c, u);
    }
    kept.emplace_back(g, t);
    copies = std::move(kept);
    const double h = model.heuristic(h2);
    push(Node<Handle>{std::move(h2), p2, parent, move, g, g + h, h, false});
  };

  {
    const State *s0 = &model.state(root);
    push(Node<Handle>{std::move(root), s0, -1, CtapMove{}, 0.0, 0.0, 0.0, false});
  }

  while (result.expanded < params.budget) {
    if (open.empty()) return result;  // nothing reachable stops: plan empty, cost infinite
    const long current = pop();
    if (nodes[current].terminal) {
      result.plan = plan_of(nodes, current);
      result.cost = nodes[current].g;
      result.success = true;
      return result;
    }
    const State &s = *nodes[current].state;
    Key k = make_key(s, model.key_extra(nodes[current].handle), params.key_per_second);
    if (dominated(closed, k, nodes[current].g, s.time(), nodes[current].handle, nodes[current].move.is_wait())) {
      continue;
    }
    closed[k].emplace_back(nodes[current].g, s.time());
    ++result.expanded;
    if (result.expanded % params.check_interval == 0) {
      model.check_interrupt();
      if (has_deadline && Clock::now() > deadline) {
        result.timed_out = true;
        break;
      }
    }

    // The goal's terminal cost (Eq 8.6b)
    if (model.is_goal(nodes[current].handle)) {
      const double g = nodes[current].g + model.terminal_cost(nodes[current].handle);
      push(Node<Handle>{nodes[current].handle, nullptr, current, CtapMove{}, g, g, 0.0, true});
      continue;
    }

    if (!robot_free(s)) {  // committed: the only move is to wait until the robot is free (Def 6.1)
      auto outcomes = transition(s, nullptr);
      if (outcomes.size() != 1) throw std::runtime_error("ctap_search: needs deterministic effects");
      State s2 = std::move(outcomes[0].first);
      const double u = s2.time();
      add_child(current, CtapMove{-1, u}, std::move(s2));
      continue;
    }

    for (const Action *a : get_next_actions(s, actions)) {
      auto outcomes = transition(s, a);
      if (outcomes.size() != 1 || outcomes[0].second != 1.0) {
        throw std::runtime_error("ctap_search: needs deterministic transitions (" + a->name() + ")");
      }
      add_child(current, CtapMove{index_of.at(a), 0.0}, std::move(outcomes[0].first));
    }

    // Waits of a chosen length (Def 4.3): until each pending effect, and each time the model names
    std::vector<double> times = model.wait_times(nodes[current].handle);
    for (const auto &[t, e] : s.upcoming_effects()) times.push_back(t);
    std::sort(times.begin(), times.end());
    times.erase(std::unique(times.begin(), times.end()), times.end());
    // An effect due now has not fired yet (a state at the very end of a piece, the left limit there): the robot may
    // act before it, or let it fire with a wait of length zero.
    const bool due_now = !s.upcoming_effects().empty() && s.upcoming_effects().front().first <= s.time();
    for (double u : times) {
      if (u > s.time() || (due_now && u == s.upcoming_effects().front().first)) {
        add_child(current, CtapMove{-1, std::max(u, s.time())}, advance_to(s, std::max(u, s.time())));
      }
    }
  }

  // Out of budget or time: the best open node's plan (not a terminal one, or the search would have returned)
  if (!open.empty()) {
    const long best = std::get<2>(*open.begin());
    result.plan = plan_of(nodes, best);
    result.cost = nodes[best].g;
    result.success = nodes[best].terminal;
  }
  return result;
}

}  // namespace railroad
