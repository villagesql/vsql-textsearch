/* Copyright (c) 2026 VillageSQL Contributors
 *
 * This program is free software; you can redistribute it and/or
 * modify it under the terms of the GNU General Public License
 * as published by the Free Software Foundation; either version 2
 * of the License, or (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program; if not, see <https://www.gnu.org/licenses/>.
 */

#include "query/query.h"

#include <algorithm>
#include <charconv>
#include <stdexcept>

#include "analysis/utf8.h"

namespace vts::query {

namespace {

using analysis::Analyzer;
using analysis::Token;

// Largest distance in a <N> operator, as in PostgreSQL.
constexpr uint32_t kMaxDistance = 16384;

class ParseError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

enum class Tok { kEnd, kAnd, kOr, kNot, kOpen, kClose, kWord, kQuoted, kDistance };

struct Lexeme {
  Tok type = Tok::kEnd;
  std::string text;       // kWord, kQuoted
  bool prefix = false;    // kWord followed by * or :*
  uint32_t distance = 0;  // kDistance
  size_t offset = 0;      // byte offset in the query, for messages
};

bool is_space(char c) {
  return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' ||
         c == '\v';
}

bool is_word_char(char c) {
  return !is_space(c) && c != '&' && c != '|' && c != '!' && c != '(' &&
         c != ')' && c != '"' && c != '<' && c != '*' && c != '\'';
}

class Lexer {
 public:
  explicit Lexer(std::string_view text) : text_(text) { advance(); }

  const Lexeme &peek() const { return current_; }

  Lexeme take() {
    Lexeme l = current_;
    advance();
    return l;
  }

 private:
  void advance() {
    while (pos_ < text_.size() && is_space(text_[pos_])) pos_++;
    current_ = Lexeme{};
    current_.offset = pos_;
    if (pos_ >= text_.size()) return;

    const char c = text_[pos_];
    switch (c) {
      case '&':
        current_.type = Tok::kAnd;
        pos_++;
        return;
      case '|':
        current_.type = Tok::kOr;
        pos_++;
        return;
      case '!':
        current_.type = Tok::kNot;
        pos_++;
        return;
      case '(':
        current_.type = Tok::kOpen;
        pos_++;
        return;
      case ')':
        current_.type = Tok::kClose;
        pos_++;
        return;
      case '"': {
        const size_t close = text_.find('"', pos_ + 1);
        if (close == std::string_view::npos) {
          throw ParseError("unterminated quoted phrase at offset " +
                           std::to_string(pos_));
        }
        current_.type = Tok::kQuoted;
        current_.text = std::string(text_.substr(pos_ + 1, close - pos_ - 1));
        pos_ = close + 1;
        return;
      }
      case '<':
        lex_distance();
        return;
      case '\'':
        lex_quoted_term();
        return;
      case '*':
        throw ParseError("'*' must directly follow a word, at offset " +
                         std::to_string(pos_));
      default:
        lex_word();
        return;
    }
  }

  void lex_distance() {
    if (text_.substr(pos_, 3) == "<->") {
      current_.type = Tok::kDistance;
      current_.distance = 1;
      pos_ += 3;
      return;
    }
    size_t end = pos_ + 1;
    while (end < text_.size() && text_[end] >= '0' && text_[end] <= '9') end++;
    uint32_t n = 0;
    const auto [ptr, ec] =
        std::from_chars(text_.data() + pos_ + 1, text_.data() + end, n);
    if (end == pos_ + 1 || end >= text_.size() || text_[end] != '>' ||
        ec != std::errc() || ptr != text_.data() + end || n > kMaxDistance) {
      throw ParseError("invalid phrase operator at offset " +
                       std::to_string(pos_) + " (use <-> or <N>, N up to " +
                       std::to_string(kMaxDistance) + ")");
    }
    current_.type = Tok::kDistance;
    current_.distance = n;
    pos_ = end + 1;
  }

  // A word, which may contain apostrophes ("it's") but not start with one.
  void lex_word() {
    const size_t start = pos_;
    while (pos_ < text_.size() &&
           (is_word_char(text_[pos_]) ||
            (text_[pos_] == '\'' && pos_ > start))) {
      pos_++;
    }
    std::string_view word = text_.substr(start, pos_ - start);
    current_.type = Tok::kWord;
    if (pos_ < text_.size() && text_[pos_] == '*') {
      current_.prefix = true;
      pos_++;
      if (!word.empty() && word.back() == ':') word.remove_suffix(1);
    }
    current_.text = std::string(word);
  }

  // A term in single quotes, as to_string() writes it: '' is a quote inside
  // the term, and :* or * after the closing quote makes it a prefix.
  void lex_quoted_term() {
    const size_t start = pos_;
    std::string term;
    size_t i = pos_ + 1;
    while (true) {
      if (i >= text_.size()) {
        throw ParseError("unterminated quoted term at offset " +
                         std::to_string(start));
      }
      if (text_[i] == '\'') {
        if (i + 1 < text_.size() && text_[i + 1] == '\'') {
          term += '\'';
          i += 2;
          continue;
        }
        break;
      }
      term += text_[i++];
    }
    pos_ = i + 1;
    current_.type = Tok::kWord;
    current_.text = std::move(term);
    if (text_.substr(pos_, 2) == ":*") {
      current_.prefix = true;
      pos_ += 2;
    } else if (pos_ < text_.size() && text_[pos_] == '*') {
      current_.prefix = true;
      pos_++;
    }
  }

  std::string_view text_;
  size_t pos_ = 0;
  Lexeme current_;
};

// The result of parsing part of a query: a node, or nothing when every word
// in it was dropped by the analyzer.
using Parsed = std::optional<Node>;

// An analyzed word or quoted phrase: its terms with offsets from its first
// term, and the number of positions it spans (dropped words count).
struct Piece {
  std::vector<PhraseTerm> terms;
  uint32_t width = 1;
};

Parsed node_from_terms(std::vector<PhraseTerm> terms) {
  if (terms.empty()) return std::nullopt;
  std::stable_sort(terms.begin(), terms.end(),
                   [](const PhraseTerm &a, const PhraseTerm &b) {
                     return a.offset < b.offset;
                   });
  const uint32_t base = terms.front().offset;
  for (PhraseTerm &t : terms) t.offset -= base;
  Node node;
  if (terms.size() == 1) {
    node.kind = Node::Kind::kTerm;
    node.term = std::move(terms.front().term);
    node.prefix = terms.front().prefix;
  } else {
    node.kind = Node::Kind::kPhrase;
    node.phrase = std::move(terms);
  }
  return node;
}

// Joins parts with an AND or OR, dropping empty parts and flattening nested
// nodes of the same kind.
Parsed combine(Node::Kind kind, std::vector<Parsed> parts) {
  std::vector<Node> children;
  for (Parsed &part : parts) {
    if (!part) continue;
    if (part->kind == kind) {
      for (Node &c : part->children) children.push_back(std::move(c));
    } else {
      children.push_back(std::move(*part));
    }
  }
  if (children.empty()) return std::nullopt;
  if (children.size() == 1) return std::move(children.front());
  Node node;
  node.kind = kind;
  node.children = std::move(children);
  return node;
}

class Parser {
 public:
  Parser(const Analyzer &analyzer, std::string_view text)
      : analyzer_(analyzer), lexer_(text) {}

  Parsed parse() {
    if (lexer_.peek().type == Tok::kEnd) return std::nullopt;  // empty text
    Parsed result = parse_or();
    if (lexer_.peek().type != Tok::kEnd) throw unexpected();
    return result;
  }

 private:
  static bool starts_operand(Tok t) {
    return t == Tok::kWord || t == Tok::kQuoted || t == Tok::kOpen ||
           t == Tok::kNot;
  }

  ParseError unexpected() const {
    const Lexeme &l = lexer_.peek();
    if (l.type == Tok::kEnd) return ParseError("unexpected end of query");
    return ParseError("unexpected token at offset " + std::to_string(l.offset));
  }

  Parsed parse_or() {
    std::vector<Parsed> parts;
    parts.push_back(parse_and());
    while (lexer_.peek().type == Tok::kOr) {
      lexer_.take();
      parts.push_back(parse_and());
    }
    return combine(Node::Kind::kOr, std::move(parts));
  }

  Parsed parse_and() {
    std::vector<Parsed> parts;
    parts.push_back(parse_not());
    while (true) {
      if (lexer_.peek().type == Tok::kAnd) {
        lexer_.take();
        parts.push_back(parse_not());
      } else if (starts_operand(lexer_.peek().type)) {
        parts.push_back(parse_not());  // implicit AND
      } else {
        break;
      }
    }
    return combine(Node::Kind::kAnd, std::move(parts));
  }

  Parsed parse_not() {
    if (lexer_.peek().type != Tok::kNot) return parse_phrase();
    lexer_.take();
    Parsed child = parse_not();
    if (!child) return std::nullopt;
    if (child->kind == Node::Kind::kNot) return std::move(child->children[0]);
    Node node;
    node.kind = Node::Kind::kNot;
    node.children.push_back(std::move(*child));
    return node;
  }

  Parsed parse_phrase() {
    const Tok t = lexer_.peek().type;
    if (t != Tok::kWord && t != Tok::kQuoted) {
      Parsed group = parse_group();
      if (lexer_.peek().type == Tok::kDistance) throw phrase_operand_error();
      return group;
    }

    // Each piece starts at its distance from the end of the previous one.
    std::vector<PhraseTerm> terms;
    uint32_t start = 0;
    Piece piece = analyze(lexer_.take());
    while (true) {
      for (const PhraseTerm &term : piece.terms) {
        terms.push_back(
            PhraseTerm{term.term, start + term.offset, term.prefix});
      }
      if (lexer_.peek().type != Tok::kDistance) break;
      const uint32_t distance = lexer_.take().distance;
      const Tok next = lexer_.peek().type;
      if (next != Tok::kWord && next != Tok::kQuoted) {
        throw phrase_operand_error();
      }
      start = start + piece.width - 1 + distance;
      piece = analyze(lexer_.take());
    }
    return node_from_terms(std::move(terms));
  }

  Parsed parse_group() {
    if (lexer_.peek().type != Tok::kOpen) {
      const Lexeme &l = lexer_.peek();
      if (l.type == Tok::kEnd) throw ParseError("unexpected end of query");
      throw ParseError("expected a word, a quoted phrase or '(' at offset " +
                       std::to_string(l.offset));
    }
    lexer_.take();
    Parsed inner = parse_or();
    if (lexer_.peek().type != Tok::kClose) {
      throw ParseError("missing ')' at offset " +
                       std::to_string(lexer_.peek().offset));
    }
    lexer_.take();
    return inner;
  }

  ParseError phrase_operand_error() const {
    return ParseError(
        "phrase operators only join words and quoted phrases, at offset " +
        std::to_string(lexer_.peek().offset));
  }

  Piece analyze(const Lexeme &l) {
    Piece piece;
    uint32_t first = 0;
    analyzer_.analyze(l.text, [&](const Token &token) {
      if (piece.terms.empty()) first = token.position;
      piece.terms.push_back(
          PhraseTerm{std::string(token.term), token.position - first, false});
    });
    if (piece.terms.empty()) return piece;
    piece.width = piece.terms.back().offset + 1;
    if (l.prefix) piece.terms.back().prefix = true;
    return piece;
  }

  const Analyzer &analyzer_;
  Lexer lexer_;
};

std::string quote(const std::string &term, bool prefix) {
  std::string s = "'";
  for (char c : term) {
    if (c == '\'') s += '\'';
    s += c;
  }
  s += '\'';
  if (prefix) s += ":*";
  return s;
}

// Binding strength of a node in to_string(); a child that binds less than
// its parent needs parentheses.
int precedence(const Node &node) {
  switch (node.kind) {
    case Node::Kind::kOr:
      return 1;
    case Node::Kind::kAnd:
      return 2;
    case Node::Kind::kNot:
      return 3;
    case Node::Kind::kPhrase:
    case Node::Kind::kTerm:
      return 4;
  }
  return 4;
}

std::string node_to_string(const Node &node) {
  switch (node.kind) {
    case Node::Kind::kTerm:
      return quote(node.term, node.prefix);
    case Node::Kind::kPhrase: {
      std::string s = quote(node.phrase[0].term, node.phrase[0].prefix);
      for (size_t i = 1; i < node.phrase.size(); i++) {
        const uint32_t d = node.phrase[i].offset - node.phrase[i - 1].offset;
        s += d == 1 ? " <-> " : " <" + std::to_string(d) + "> ";
        s += quote(node.phrase[i].term, node.phrase[i].prefix);
      }
      return s;
    }
    case Node::Kind::kNot: {
      const Node &child = node.children[0];
      // ! binds tighter than the phrase operators, so only a term goes
      // without parentheses.
      if (child.kind == Node::Kind::kTerm) return "!" + node_to_string(child);
      return "!(" + node_to_string(child) + ")";
    }
    case Node::Kind::kAnd:
    case Node::Kind::kOr: {
      const char *op = node.kind == Node::Kind::kAnd ? " & " : " | ";
      std::string s;
      for (size_t i = 0; i < node.children.size(); i++) {
        if (i > 0) s += op;
        const Node &child = node.children[i];
        if (precedence(child) < precedence(node)) {
          s += "(" + node_to_string(child) + ")";
        } else {
          s += node_to_string(child);
        }
      }
      return s;
    }
  }
  return {};
}

void collect_ranking_terms(const Node &node, std::vector<RankingTerm> *out) {
  const auto add = [out](const std::string &term, bool prefix) {
    const RankingTerm t{term, prefix};
    if (std::find(out->begin(), out->end(), t) == out->end()) out->push_back(t);
  };
  switch (node.kind) {
    case Node::Kind::kTerm:
      add(node.term, node.prefix);
      return;
    case Node::Kind::kPhrase:
      for (const PhraseTerm &t : node.phrase) add(t.term, t.prefix);
      return;
    case Node::Kind::kNot:
      return;  // negated terms do not rank
    case Node::Kind::kAnd:
    case Node::Kind::kOr:
      for (const Node &child : node.children) {
        collect_ranking_terms(child, out);
      }
      return;
  }
}

bool guarantees(const Node &node) {
  switch (node.kind) {
    case Node::Kind::kTerm:
    case Node::Kind::kPhrase:
      return true;
    case Node::Kind::kNot:
      return false;
    case Node::Kind::kAnd:
      return std::any_of(node.children.begin(), node.children.end(),
                         guarantees);
    case Node::Kind::kOr:
      return std::all_of(node.children.begin(), node.children.end(),
                         guarantees);
  }
  return false;
}

}  // namespace

namespace {

std::vector<char32_t> code_points(std::string_view s) {
  std::vector<char32_t> out;
  for (size_t pos = 0; pos < s.size();) {
    out.push_back(analysis::decode_utf8(s, &pos));
  }
  return out;
}

// InnoDB's operator characters: fts0blex.l's [*()+\-<>~@].
bool is_operator(char c) {
  return c == '*' || c == '(' || c == ')' || c == '+' || c == '-' || c == '<' ||
         c == '>' || c == '~' || c == '@';
}

// A lexeme of ranked text, as InnoDB's lexer splits it.
struct RankedLexeme {
  enum class Type { kEnd, kOperator, kWord, kText };
  Type type = Type::kEnd;
  char op = 0;            // kOperator
  std::string_view text;  // kWord; kText: inside the quotes
};

class RankedLexer {
 public:
  explicit RankedLexer(std::string_view text) : text_(text) { advance(); }

  const RankedLexeme &peek() const { return current_; }

  RankedLexeme take() {
    RankedLexeme l = current_;
    advance();
    return l;
  }

 private:
  void advance() {
    current_ = RankedLexeme{};
    // Characters no rule takes, such as %, are skipped.
    while (pos_ < text_.size() &&
           (is_space(text_[pos_]) || text_[pos_] == '%')) {
      pos_++;
    }
    if (pos_ >= text_.size()) return;
    const char c = text_[pos_];
    if (is_operator(c)) {
      current_.type = RankedLexeme::Type::kOperator;
      current_.op = c;
      pos_++;
    } else if (c == '"') {
      size_t close = text_.find('"', pos_ + 1);
      if (close == std::string_view::npos) close = text_.size();
      current_.type = RankedLexeme::Type::kText;
      current_.text = text_.substr(pos_ + 1, close - pos_ - 1);
      pos_ = std::min(close + 1, text_.size());
    } else {
      const size_t start = pos_;
      while (pos_ < text_.size() && !is_space(text_[pos_]) &&
             !is_operator(text_[pos_]) && text_[pos_] != '"' &&
             text_[pos_] != '%') {
        pos_++;
      }
      current_.type = RankedLexeme::Type::kWord;
      current_.text = text_.substr(start, pos_ - start);
    }
  }

  std::string_view text_;
  size_t pos_ = 0;
  RankedLexeme current_;
};

// The number of an @N, or nothing.
std::optional<uint32_t> take_number(RankedLexer *lexer) {
  if (lexer->peek().type != RankedLexeme::Type::kOperator ||
      lexer->peek().op != '@') {
    return std::nullopt;
  }
  lexer->take();
  const RankedLexeme n = lexer->peek();
  if (n.type != RankedLexeme::Type::kWord || n.text.empty() ||
      n.text.size() > 6 ||
      !std::all_of(n.text.begin(), n.text.end(),
                   [](char c) { return c >= '0' && c <= '9'; })) {
    return std::nullopt;
  }
  lexer->take();
  return static_cast<uint32_t>(std::stoul(std::string(n.text)));
}

class RankedParser {
 public:
  RankedParser(const Analyzer &analyzer, std::string_view text)
      : analyzer_(analyzer), lexer_(text) {}

  RankedNode parse() {
    RankedNode root;
    parse_list(&root, /*in_group=*/false);
    return root;
  }

 private:
  using Type = RankedLexeme::Type;

  // Fills group until its ) or the end of the text.
  void parse_list(RankedNode *group, bool in_group) {
    char pending = 0;  // the operator for the next word, phrase or group
    while (lexer_.peek().type != Type::kEnd) {
      const RankedLexeme l = lexer_.take();
      if (l.type == Type::kOperator) {
        switch (l.op) {
          case '+':
          case '-':
          case '<':
          case '>':
          case '~':
            pending = l.op;
            break;
          case '(': {
            RankedNode child;
            parse_list(&child, /*in_group=*/true);
            if (!child.children.empty()) add(group, std::move(child), pending);
            pending = 0;
            break;
          }
          case ')':
            if (in_group) return;
            break;
          default:  // a * or @ with no word before it
            break;
        }
      } else if (l.type == Type::kWord) {
        add_word(group, l.text, pending);
        pending = 0;
      } else {
        add_phrase(group, l.text, pending);
        pending = 0;
      }
    }
  }

  // Sets node's presence and weight from op, and adds it to group.
  static void add(RankedNode *group, RankedNode node, char op) {
    switch (op) {
      case '+':
        node.presence = RankedNode::Presence::kRequired;
        break;
      case '-':
        node.presence = RankedNode::Presence::kExcluded;
        break;
      case '>':
        node.weight = 1.5;
        break;
      case '<':
        node.weight = 1.0 / 1.5;
        break;
      case '~':
        node.weight = -0.5;
        break;
    }
    group->children.push_back(std::move(node));
  }

  void add_word(RankedNode *group, std::string_view text, char op) {
    bool prefix = false;
    uint32_t edits = 0;
    if (lexer_.peek().type == Type::kOperator && lexer_.peek().op == '*') {
      lexer_.take();
      prefix = true;
    } else if (const std::optional<uint32_t> n = take_number(&lexer_)) {
      edits = std::min<uint32_t>(*n, 2);
    }
    // The analyzer may split the word; a prefix applies to its last term.
    std::vector<std::string> terms;
    analyzer_.analyze(
        text, [&](const Token &token) { terms.emplace_back(token.term); });
    for (size_t k = 0; k < terms.size(); k++) {
      RankedNode node;
      node.kind = RankedNode::Kind::kWord;
      node.word.term = std::move(terms[k]);
      node.word.max_edits = edits;
      node.word.prefix = prefix && k + 1 == terms.size();
      add(group, std::move(node), op);
    }
  }

  void add_phrase(RankedNode *group, std::string_view text, char op) {
    RankedNode node;
    node.distance = take_number(&lexer_).value_or(0);
    bool first = true;
    uint32_t start = 0;
    analyzer_.analyze(text, [&](const Token &token) {
      if (first) start = token.position;
      first = false;
      node.phrase.push_back(
          PhraseTerm{std::string(token.term), token.position - start, false});
    });
    if (node.phrase.empty()) return;
    if (node.phrase.size() == 1) {
      node.kind = RankedNode::Kind::kWord;
      node.word.term = std::move(node.phrase[0].term);
      node.phrase.clear();
      node.distance = 0;
    } else {
      node.kind = RankedNode::Kind::kPhrase;
    }
    add(group, std::move(node), op);
  }

  const Analyzer &analyzer_;
  RankedLexer lexer_;
};

}  // namespace

bool within_distance(const std::vector<std::vector<uint32_t>> &positions,
                     uint32_t distance) {
  // Every position of every word, by position, labeled with its word; the
  // smallest windows holding all words, by two pointers. A repeated word
  // ("fox fox") has the same positions each time, so one position can
  // stand for both, as in InnoDB.
  std::vector<std::pair<uint32_t, size_t>> all;
  for (size_t w = 0; w < positions.size(); w++) {
    if (positions[w].empty()) return false;
    for (const uint32_t p : positions[w]) all.emplace_back(p, w);
  }
  std::sort(all.begin(), all.end());
  std::vector<size_t> count(positions.size(), 0);
  size_t covered = 0;
  size_t left = 0;
  for (size_t right = 0; right < all.size(); right++) {
    if (count[all[right].second]++ == 0) covered++;
    while (covered == positions.size()) {
      if (all[right].first - all[left].first < distance) return true;
      if (--count[all[left].second] == 0) covered--;
      left++;
    }
  }
  return false;
}

RankedNode parse_ranked(const analysis::Analyzer &analyzer,
                        std::string_view text, bool operators) {
  if (operators) return RankedParser(analyzer, text).parse();
  RankedNode root;
  analyzer.analyze(text, [&](const Token &token) {
    RankedNode node;
    node.kind = RankedNode::Kind::kWord;
    node.word.term = std::string(token.term);
    root.children.push_back(std::move(node));
  });
  return root;
}

uint32_t edit_distance(std::string_view a, std::string_view b, uint32_t limit) {
  const std::vector<char32_t> s = code_points(a);
  const std::vector<char32_t> t = code_points(b);
  const size_t gap =
      s.size() > t.size() ? s.size() - t.size() : t.size() - s.size();
  if (gap > limit) return limit + 1;
  // Optimal string alignment: three rows of the edit matrix.
  std::vector<uint32_t> before(t.size() + 1), prev(t.size() + 1),
      row(t.size() + 1);
  for (size_t j = 0; j <= t.size(); j++) prev[j] = static_cast<uint32_t>(j);
  for (size_t i = 1; i <= s.size(); i++) {
    row[0] = static_cast<uint32_t>(i);
    uint32_t best = row[0];
    for (size_t j = 1; j <= t.size(); j++) {
      const uint32_t cost = s[i - 1] == t[j - 1] ? 0 : 1;
      row[j] = std::min({prev[j] + 1, row[j - 1] + 1, prev[j - 1] + cost});
      if (i > 1 && j > 1 && s[i - 1] == t[j - 2] && s[i - 2] == t[j - 1]) {
        row[j] = std::min(row[j], before[j - 2] + 1);
      }
      best = std::min(best, row[j]);
    }
    if (best > limit) return limit + 1;
    std::swap(before, prev);
    std::swap(prev, row);
  }
  return std::min(prev[t.size()], limit + 1);
}

std::optional<BooleanQuery> BooleanQuery::parse(
    const analysis::Analyzer &analyzer, std::string_view text,
    std::string *error) {
  try {
    Parser parser(analyzer, text);
    return BooleanQuery(parser.parse());
  } catch (const ParseError &e) {
    if (error != nullptr) *error = e.what();
    return std::nullopt;
  }
}

std::string BooleanQuery::to_string() const {
  return root_ ? node_to_string(*root_) : std::string();
}

std::vector<RankingTerm> BooleanQuery::ranking_terms() const {
  std::vector<RankingTerm> terms;
  if (root_) collect_ranking_terms(*root_, &terms);
  return terms;
}

bool BooleanQuery::guarantees_ranking_term() const {
  return root_ && guarantees(*root_);
}

}  // namespace vts::query
