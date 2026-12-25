// line_numbers.h - the file views of agents' read tools without their line numbers (docs/LEVERS.md lever 10,
// src/engine/README.md "Line-numbered views"). Read tools show a file as "     1\tint x;" (cat -n), "     1→int x;",
// "1: int x;" or "   1 | int x;"; the model writes the file back without the numbers, and its tokens differ from the
// view's at every line start (the separator fuses with the indentation or the first word), so prompt-lookup drafts
// copied from the view break at every line. The server tokenizes these views without their numbers as a side text.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace fp4::text {

namespace line_numbers_detail {

// A line's number prefix: optional spaces, 1-9 digits, then "\t", "→", ":" or "|" (" |" too); after ":" and "|" one
// space belongs to the prefix. sep: 1 tab, 2 arrow, 3 colon, 4 bar; 0: none.
struct Prefix {
    int64_t number = 0;
    int sep = 0;
    size_t length = 0;
};

inline Prefix parse(std::string_view line) {
    Prefix p;
    size_t i = 0;
    const size_t n = line.size();
    while (i < n && i < 16 && line[i] == ' ') ++i;
    const size_t d0 = i;
    int64_t v = 0;
    while (i < n && line[i] >= '0' && line[i] <= '9' && i - d0 < 9) v = v * 10 + (line[i++] - '0');
    if (i == d0 || (i < n && line[i] >= '0' && line[i] <= '9')) return p;
    if (i + 1 < n && line[i] == ' ' && line[i + 1] == '|') ++i;
    if (i >= n) return p;
    int sep = 0;
    if (line[i] == '\t') sep = 1, i += 1;
    else if (line.substr(i, 3) == "\xE2\x86\x92") sep = 2, i += 3;
    else if (line[i] == ':') sep = 3, i += 1;
    else if (line[i] == '|') sep = 4, i += 1;
    else return p;
    if ((sep == 3 || sep == 4) && i < n && line[i] == ' ') ++i;
    p.number = v, p.sep = sep, p.length = i;
    return p;
}

}  // namespace line_numbers_detail

// Every run of at least two lines numbered n, n + 1, n + 2, .. with the same separator, its lines without their
// prefixes (line ends kept, "\r\n" too), in text order. A gap in the numbers or another separator ends a run.
inline std::vector<std::string> strip_line_numbers(std::string_view text) {
    std::vector<std::string> runs;
    std::string cur;
    int lines = 0, sep = 0;
    int64_t last = 0;
    auto close = [&] {
        if (lines >= 2) runs.push_back(std::move(cur));
        cur.clear();
        lines = 0;
    };
    for (size_t pos = 0; pos < text.size();) {
        const size_t nl = text.find('\n', pos);
        const size_t end = nl == std::string_view::npos ? text.size() : nl + 1;
        const std::string_view line = text.substr(pos, end - pos);
        pos = end;
        const line_numbers_detail::Prefix p = line_numbers_detail::parse(line);
        if (p.sep == 0) {
            close();
            continue;
        }
        if (lines > 0 && (p.sep != sep || p.number != last + 1)) close();
        if (lines == 0) sep = p.sep;
        cur.append(line.substr(p.length));
        last = p.number;
        ++lines;
    }
    close();
    return runs;
}

// The text with the prefixes of strip_line_numbers' runs removed in place, every other line as it is (the diff and
// JSON views of copy_views.h, levers 85 and 86, start from a file's text without its numbers).
inline std::string without_line_numbers(std::string_view text) {
    std::string out;
    out.reserve(text.size());
    std::string cur;
    size_t first = 0;   // where the current run's first line starts in text
    int lines = 0, sep = 0;
    int64_t last = 0;
    auto close = [&](size_t end) {
        if (lines >= 2) out += cur;
        else if (lines == 1) out.append(text.substr(first, end - first));   // a lone numbered line stays as it is
        cur.clear();
        lines = 0;
    };
    for (size_t pos = 0; pos < text.size();) {
        const size_t nl = text.find('\n', pos);
        const size_t end = nl == std::string_view::npos ? text.size() : nl + 1;
        const std::string_view line = text.substr(pos, end - pos);
        const size_t start = pos;
        pos = end;
        const line_numbers_detail::Prefix p = line_numbers_detail::parse(line);
        if (p.sep == 0) {
            close(start);
            out.append(line);
            continue;
        }
        if (lines > 0 && (p.sep != sep || p.number != last + 1)) close(start);
        if (lines == 0) sep = p.sep, first = start;
        cur.append(line.substr(p.length));
        last = p.number;
        ++lines;
    }
    close(text.size());
    return out;
}

}  // namespace fp4::text
