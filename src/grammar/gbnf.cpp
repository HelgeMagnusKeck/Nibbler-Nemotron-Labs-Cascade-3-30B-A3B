// gbnf.cpp - compile_gbnf (gbnf.h): parse (gbnf_parse), build the byte-level pushdown automaton (gbnf_fsm), walk the
// vocabulary trie from every node to precompute its mask (gbnf_mask, in parallel), and hand out the result as a shared
// Program whose States (gbnf_state) the engine walks. src/grammar/README.md "The engine" has the design and numbers.
#include "src/grammar/gbnf.h"

#include <chrono>

#include "src/grammar/gbnf_fsm.h"
#include "src/grammar/gbnf_mask.h"
#include "src/grammar/gbnf_parse.h"
#include "src/grammar/gbnf_state.h"
#include "src/grammar/gbnf_vocab.h"

namespace fp4::grammar {

std::shared_ptr<const Program> compile_gbnf(std::string_view text, const chat::TokenIndex& vocab, std::string& err,
                                            CompileStats* stats) {
    const auto t0 = std::chrono::steady_clock::now();
    const text::Tokenizer& tok = vocab.tokenizer();
    gbnf::Ast ast;
    gbnf::ParseLimits limits;   // the added tokens come first in this vocabulary, the byte tokens after them
    limits.special_lo = 0;
    limits.special_hi = tok.special_count();
    if (!gbnf::parse(text, limits, ast, err)) return nullptr;
    auto prog = std::make_shared<gbnf::Compiled>();
    const gbnf::BuildOptions options;
    // one deadline for the whole compile (the server waits on it): whatever the text, it ends within about max_ms
    const auto deadline = gbnf::deadline_in(options.max_ms);
    gbnf::Budget machine_budget(options.max_machine_work, deadline), walk_budget(options.max_walk_cost, deadline);
    const auto refused = [&] {
        if (stats) {
            stats->ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            stats->timed_out = machine_budget.out_of_time() || walk_budget.out_of_time();
        }
        return nullptr;
    };
    if (!gbnf::build_machine(ast, text, options, prog->m, err, &machine_budget)) return refused();
    const std::shared_ptr<const gbnf::VocabTrie> trie = gbnf::vocab_trie(vocab);
    if (!gbnf::build_masks(prog->m, *trie, 0, options.max_walk_cost, prog->masks, err, gbnf::kGroupFrom, &walk_budget))
        return refused();
    prog->tok = &tok;
    prog->first_byte = tok.special_count();
    prog->vocab = tok.vocab_size();
    if (stats) {
        stats->ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        stats->bytes = prog->bytes();
        stats->rules = static_cast<int>(ast.rules.size());
        stats->states = prog->m.nodes;
    }
    err.clear();
    return prog;
}

}  // namespace fp4::grammar
