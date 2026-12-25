// copy_views.h - the prompt's text as the model writes it back inside a diff or a JSON string (docs/LEVERS.md levers 85
// and 86, src/engine/README.md "Diff and JSON views"). A diff writes the file's lines after ' ', '-' or '+', a JSON
// string writes them escaped; either way its tokens differ from the file's at every line start (the prefix fuses with
// the indentation or the first word) or every escape, so prompt-lookup drafts copied from the file break there. The
// server tokenizes these views as side text for the lookup, as the line-numbered views (line_numbers.h).
#pragma once

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

#include "src/text/line_numbers.h"

namespace fp4::text {

namespace copy_views_detail {

// The text cut where each message starts (the chat template's "<|im_start|>"), without the marker: a block is one
// message, so a file read by a tool sits in one block and the views of the newest messages come last.
inline std::vector<std::string_view> blocks(std::string_view text) {
    constexpr std::string_view kStart = "<|im_start|>";
    std::vector<std::string_view> out;
    size_t pos = 0;
    while (pos < text.size()) {
        size_t next = text.find(kStart, pos);
        if (next == std::string_view::npos) next = text.size();
        if (next > pos) out.push_back(text.substr(pos, next - pos));
        pos = next == text.size() ? next : next + kStart.size();
    }
    return out;
}

}  // namespace copy_views_detail

// Whether the text may lead the model to write a diff: it has the word diff or patch (any case, a plural too, not
// inside a longer word: "apply_patch", "*** Begin Patch", "git diff", "a unified diff", not "dispatch" or "different")
// or a hunk's "@@" at a line start. The views cost about three times the prompt's tokens in the server and the lookup,
// so prompts without either are not given them.
inline bool shows_diffs(std::string_view text) {
    if (text.find("\n@@") != std::string_view::npos) return true;
    const auto letter = [](char c) { return (c | 0x20) >= 'a' && (c | 0x20) <= 'z'; };
    const size_t n = text.size();
    for (size_t i = 0; i < n; ++i) {
        const char c = static_cast<char>(text[i] | 0x20);
        if ((c != 'd' && c != 'p') || (i > 0 && letter(text[i - 1]))) continue;
        const std::string_view word = c == 'd' ? "diff" : "patch";
        size_t k = 1;
        while (k < word.size() && i + k < n && (text[i + k] | 0x20) == word[k]) ++k;
        if (k < word.size()) continue;
        size_t e = i + k;
        if (e + 1 < n && (text[e] | 0x20) == 'e' && (text[e + 1] | 0x20) == 's') e += 2;
        else if (e < n && (text[e] | 0x20) == 's') e += 1;
        if (e >= n || !letter(text[e])) return true;
    }
    return false;
}

// The diff views (lever 85): for each block of at least two lines, its lines after "+", after "-", then after " ",
// each a piece; a line-numbered run without its numbers (line_numbers.h). The context form is the last: the lookup's
// walk goes newest first and has a limited number of tries per token, and context lines are most of a diff.
inline std::vector<std::string> diff_views(std::string_view text) {
    std::vector<std::string> out;
    for (std::string_view b : copy_views_detail::blocks(text)) {
        const std::string plain = without_line_numbers(b);
        size_t lines = 0;
        for (char c : plain) lines += c == '\n';
        if (lines < 2) continue;
        for (char prefix : {'+', '-', ' '}) {
            std::string v;
            v.reserve(plain.size() + lines + 1);
            for (size_t pos = 0; pos < plain.size();) {
                const size_t nl = plain.find('\n', pos);
                const size_t end = nl == std::string::npos ? plain.size() : nl + 1;
                v.push_back(prefix);
                v.append(plain, pos, end - pos);
                pos = end;
            }
            out.push_back(std::move(v));
        }
    }
    return out;
}

// The JSON views (lever 86): each block (line-numbered runs without their numbers) as the inside of a JSON string, as
// a JSON writer escapes it: \" \\ \n \r \t, other control characters \u00XX, '/' and non-ASCII as they are.
inline std::vector<std::string> json_views(std::string_view text) {
    std::vector<std::string> out;
    for (std::string_view b : copy_views_detail::blocks(text)) {
        const std::string plain = without_line_numbers(b);
        if (plain.size() < 2) continue;
        std::string v;
        v.reserve(plain.size() + plain.size() / 8);
        for (char c : plain) {
            switch (c) {
                case '"': v += "\\\""; break;
                case '\\': v += "\\\\"; break;
                case '\n': v += "\\n"; break;
                case '\r': v += "\\r"; break;
                case '\t': v += "\\t"; break;
                default:
                    if (const auto u = static_cast<unsigned char>(c); u < 0x20) {
                        v += "\\u00";
                        v.push_back("0123456789abcdef"[u >> 4]);
                        v.push_back("0123456789abcdef"[u & 15]);
                    } else {
                        v.push_back(c);
                    }
            }
        }
        out.push_back(std::move(v));
    }
    return out;
}

}  // namespace fp4::text
