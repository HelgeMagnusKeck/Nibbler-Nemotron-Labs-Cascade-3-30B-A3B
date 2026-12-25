// gbnf_fsm.h - a parsed grammar (gbnf_parse.h) turned into the byte-level pushdown automaton the matcher walks: one
// deterministic automaton per rule over bytes, with edges that call other rules (push), edges for special tokens, and
// final nodes (pop). Small rules and rules used once are inlined into their callers, so that most of a grammar is one
// automaton and the stack only grows where the grammar recurses (JSON's nested objects and arrays).
#pragma once

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "src/grammar/gbnf_parse.h"

namespace fp4::grammar::gbnf {

enum : uint8_t { kNodeBytes = 1, kNodeRefs = 2, kNodeFinal = 4, kNodeSpecials = 8 };

struct Edge {
    int32_t arg;    // refs: the rule called; specials: the token id
    int32_t node;   // refs: where the caller goes on after the rule (kTailCall: nowhere; kLoopEdge - j: loop j);
                    // specials: the node after the token
};

// A call after which the caller can only end: the callee takes the caller's place on the stack (no frame), so loops
// written as rules calling each other at their ends (a ::= "x" b, b ::= "y" a | "") run in constant stack space.
inline constexpr int32_t kTailCall = -1;

// A counted repetition x{m,n} of a long range is not copied out: x becomes a rule of its own (the loop's body, used by
// that loop alone) and the count lives in the frame below it. A state loop (`@{m,n} s`, gbnf_parse.h) is the same with
// a state: each state is a slot, each round a body rule that leads to a slot, and every slot has its own way out. A
// plain loop is a state loop of one slot and one round. A ref edge with node kLoopEdge - j calls a round whose slot
// after it is j; a frame whose node is below kTailCall is a loop's frame (Machine::loop_frame): the slot the running
// round leads to, and the rounds done before it. Zero rounds are an ordinary path beside the edges, so a loop takes a
// round at least once: min >= 1. Every slot can end and go on (build_machine checks it), so a count within the bounds
// never strands a text.
inline constexpr int32_t kLoopEdge = -2;
struct Loop {                // one slot
    int32_t exit = -1;       // where the caller goes on after the last round, ending in this slot
    int32_t min = 1;         // rounds before the exit (the loop's, as max)
    int32_t max = -1;        // rounds at most, -1 none (the count then stops at min)
    uint32_t move_at = 0, move_end = 0;   // into Machine::moves: the rounds that may follow
    int32_t first = 0, size = 1;          // the loop's slots: first .. first + size - 1
};
struct Move {
    int32_t body;            // the round's rule
    int32_t to;              // the slot after it
};

// Nodes are numbered across all rules. A node's byte edges are deterministic; a node may at the same time take bytes,
// call rules and end its rule: that choice is what the matcher's set of stacks keeps open.
struct Machine {
    int32_t nodes = 0, rules = 0, root = 0, ncls = 0;
    uint8_t cls[256] = {};              // byte -> class: bytes of a class lead every node to the same place
    std::vector<uint16_t> next;         // nodes * ncls: 1 + the node after a byte of class c, 0 none (half the bytes
                                        // of int32: the largest table of a Program; nodes stay below 65535)
    std::vector<uint8_t> flags;         // kNode*
    std::vector<int32_t> rule_of;
    std::vector<uint32_t> ref_at;       // nodes + 1, into refs
    std::vector<Edge> refs;
    std::vector<uint32_t> spec_at;      // nodes + 1, into specs
    std::vector<Edge> specs;
    std::vector<int32_t> rule_start;
    std::vector<uint32_t> ret_at;       // rules + 1, into rets
    std::vector<int32_t> rets;          // where a rule's end may return to, over all its calls, tail calls followed
                                        // through to their callers' returns (for context-free masks)
    std::vector<uint8_t> ends_text;     // per rule: its end may be the root's end (the root, and what it tail-calls)
    std::vector<std::string> rule_name;
    std::vector<Loop> loops;            // per slot
    std::vector<Move> moves;
    std::vector<int32_t> loop_of_rule;  // per rule: the slot its round leads to, -1 for a rule that is no round

    // The node after byte class entry i (node * ncls + class), -1 none.
    int32_t next_at(size_t i) const { return static_cast<int32_t>(next[i]) - 1; }
    int32_t step(int32_t node, uint8_t byte) const {
        return next_at(static_cast<size_t>(node) * static_cast<size_t>(ncls) + cls[byte]);
    }
    // The frame node of slot j after `count` rounds, and back.
    int32_t loop_frame(int32_t j, int32_t count) const {
        return kLoopEdge - (j + static_cast<int32_t>(loops.size()) * count);
    }
    void loop_of_frame(int32_t node, int32_t& j, int32_t& count) const {
        const int32_t v = kLoopEdge - node, n = static_cast<int32_t>(loops.size());
        j = v % n, count = v / n;
    }
    // Where the caller goes on after a ref edge: its return node, the loop's exit, or -1 (a tail call).
    int32_t after(const Edge& e) const {
        return e.node >= 0 ? e.node : e.node == kTailCall ? -1 : loops[static_cast<size_t>(kLoopEdge - e.node)].exit;
    }
    size_t bytes() const;
};

struct BuildOptions {
    int inline_states = 256;                 // a narrow rule used more than once is inlined up to this many NFA states
    int loop_from = 8;                       // x{m,n} with n (or m, for x{m,}) at least this is a counted loop; 0: none
    size_t max_nfa_states = size_t{1} << 18; // 256K: refused fast (huge {m,n} bounds); real grammars need ~10K
    size_t max_dfa_nodes = 65534;            // 64K (Machine::next holds 1 + a node in 16 bits): a schema with 60
                                             // properties has about 1,100
    uint64_t max_machine_work = 100000000;   // automaton states visited building the Machine (about 1 s, one core)
    uint64_t max_walk_cost = 2000000000;     // trie steps and closure steps of all mask walks (about 1 s on 20 cores)
    double max_ms = 1500;                    // and whatever the units cost: the whole compile (a busy machine)
};

// The work one compile may do: units of about one trie step or automaton state (some 10 ns of one core), summed over
// threads, and a deadline behind them for inputs whose units cost far more than that. Once spent it stays spent, so
// every thread stops at its next charge; whatever the text, a compile ends within about max_ms.
class Budget {
public:
    Budget(uint64_t max_units, std::chrono::steady_clock::time_point deadline) : max_(max_units), deadline_(deadline) {}
    // False once the units are spent or the deadline has passed. Charge every few thousand units: the clock is read
    // on each call.
    bool charge(uint64_t units) {
        if (over_.load(std::memory_order_relaxed)) return false;
        if (spent_.fetch_add(units, std::memory_order_relaxed) + units > max_) return stop(1);
        if (std::chrono::steady_clock::now() > deadline_) return stop(2);
        return true;
    }
    bool over() const { return over_.load(std::memory_order_relaxed) != 0; }
    bool out_of_time() const { return over_.load(std::memory_order_relaxed) == 2; }
    uint64_t spent() const { return spent_.load(std::memory_order_relaxed); }

private:
    bool stop(int why) {
        int none = 0;
        over_.compare_exchange_strong(none, why, std::memory_order_relaxed);
        return false;
    }
    std::atomic<uint64_t> spent_{0};
    uint64_t max_;
    std::chrono::steady_clock::time_point deadline_;
    std::atomic<int> over_{0};   // 1: the units, 2: the deadline
};

// The deadline of a compile that starts now.
inline std::chrono::steady_clock::time_point deadline_in(double ms) {
    return std::chrono::steady_clock::now() + std::chrono::microseconds(static_cast<int64_t>(ms * 1000));
}

// False and `err` (with line and column) when a rule recurses on the left, the root matches nothing, or the grammar
// is too large or too costly to build (`budget`, if given; else options.max_machine_work and options.max_ms).
// Undefined rules and the root's existence were checked by parse().
bool build_machine(const Ast& ast, std::string_view text, const BuildOptions& options, Machine& m, std::string& err,
                   Budget* budget = nullptr);

}  // namespace fp4::grammar::gbnf
