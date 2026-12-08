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

#include "analysis/tokenizer.h"

#include <string>
#include <vector>

#include "analysis/unicode.h"
#include "analysis/utf8.h"

namespace vts::analysis {

namespace {

// Class of the code point at pos, or kSeparator at the end of the text.
// Malformed bytes decode to U+FFFD, which is a separator.
CharClass peek_class(std::string_view s, size_t pos) {
  if (pos >= s.size()) return CharClass::kSeparator;
  return classify(decode_utf8(s, &pos));
}

// Byte offset just past the combining marks that start at pos.
size_t skip_extend(std::string_view s, size_t pos) {
  while (pos < s.size()) {
    size_t next = pos;
    if (classify(decode_utf8(s, &next)) != CharClass::kExtend) break;
    pos = next;
  }
  return pos;
}

bool is_whitespace(char32_t cp) {
  return (cp >= 0x09 && cp <= 0x0D) || cp == 0x20 || cp == 0x85 ||
         cp == 0xA0 || cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200A) ||
         cp == 0x2028 || cp == 0x2029 || cp == 0x202F || cp == 0x205F ||
         cp == 0x3000;
}

}  // namespace

void UnicodeTokenizer::tokenize(std::string_view utf8, TokenSink out) const {
  uint32_t position = 0;
  bool in_token = false;
  bool has_word = false;  // the token has a letter, digit or Katakana
  size_t token_start = 0;
  size_t token_end = 0;
  // Class of the last letter, digit, Katakana or connector in the token.
  CharClass last = CharClass::kSeparator;

  const auto end_token = [&]() {
    if (in_token && has_word) {
      out(Token{utf8.substr(token_start, token_end - token_start), position++,
                token_start, token_end});
    }
    in_token = false;
    has_word = false;
    last = CharClass::kSeparator;
  };
  const auto extend_token = [&](size_t start, size_t end, CharClass cls) {
    if (!in_token) {
      in_token = true;
      token_start = start;
    }
    token_end = end;
    last = cls;
  };

  size_t pos = 0;
  while (pos < utf8.size()) {
    const size_t start = pos;
    CharClass cls = classify(decode_utf8(utf8, &pos));
    if (version_ < 2 &&
        (cls == CharClass::kColon || cls == CharClass::kLetterlike ||
         cls == CharClass::kPictographic)) {
      cls = CharClass::kSeparator;
    } else if (cls == CharClass::kColon) {
      cls = CharClass::kMidLetter;
    } else if (cls == CharClass::kLetterlike) {
      cls = CharClass::kLetter;
    }
    switch (cls) {
      case CharClass::kExtend:
        if (in_token) token_end = pos;
        break;

      case CharClass::kLetter:
      case CharClass::kDigit:
        if (in_token && last == CharClass::kKatakana) end_token();
        extend_token(start, pos, cls);
        has_word = true;
        break;

      case CharClass::kKatakana:
        if (in_token &&
            (last == CharClass::kLetter || last == CharClass::kDigit)) {
          end_token();
        }
        extend_token(start, pos, cls);
        has_word = true;
        break;

      case CharClass::kExtendNumLet:
        extend_token(start, pos, cls);
        break;

      case CharClass::kIdeographic:
      case CharClass::kPictographic: {
        end_token();
        const size_t end = skip_extend(utf8, pos);
        out(Token{utf8.substr(start, end - start), position++, start, end});
        pos = end;
        break;
      }

      case CharClass::kMidLetter:
      case CharClass::kMidNum:
      case CharClass::kMidNumLet: {
        CharClass next = peek_class(utf8, pos);
        if (version_ >= 2 && next == CharClass::kLetterlike) {
          next = CharClass::kLetter;
        }
        const bool joins_letters =
            (cls == CharClass::kMidLetter || cls == CharClass::kMidNumLet) &&
            last == CharClass::kLetter && next == CharClass::kLetter;
        const bool joins_digits =
            (cls == CharClass::kMidNum || cls == CharClass::kMidNumLet) &&
            last == CharClass::kDigit && next == CharClass::kDigit;
        if (in_token && (joins_letters || joins_digits)) {
          token_end = pos;
        } else {
          end_token();
        }
        break;
      }

      case CharClass::kSeparator:
      case CharClass::kColon:       // mapped above
      case CharClass::kLetterlike:  // mapped above
        end_token();
        break;
    }
  }
  end_token();
}

void WhitespaceTokenizer::tokenize(std::string_view utf8,
                                   TokenSink out) const {
  uint32_t position = 0;
  std::string term;
  size_t term_start = 0;
  size_t pos = 0;
  while (pos < utf8.size()) {
    const size_t start = pos;
    const char32_t cp = decode_utf8(utf8, &pos);
    if (is_whitespace(cp)) {
      if (!term.empty()) out(Token{term, position++, term_start, start});
      term.clear();
    } else {
      if (term.empty()) term_start = start;
      append_utf8(cp, &term);
    }
  }
  if (!term.empty()) out(Token{term, position++, term_start, utf8.size()});
}

void NgramTokenizer::tokenize(std::string_view utf8, TokenSink out) const {
  uint32_t position = 0;
  // Byte range of each character of the current run, combining marks
  // included.
  struct Unit {
    size_t start;
    size_t end;
  };
  std::vector<Unit> run;

  const auto end_run = [&]() {
    if (run.empty()) return;
    if (run.size() <= n_) {
      out(Token{
          utf8.substr(run.front().start, run.back().end - run.front().start),
          position++, run.front().start, run.back().end});
    } else {
      for (size_t i = 0; i + n_ <= run.size(); i++) {
        const size_t start = run[i].start;
        const size_t end = run[i + n_ - 1].end;
        out(Token{utf8.substr(start, end - start), position++, start, end});
      }
    }
    run.clear();
  };

  size_t pos = 0;
  while (pos < utf8.size()) {
    const size_t start = pos;
    const CharClass cls = classify(decode_utf8(utf8, &pos));
    if (cls == CharClass::kExtend) {
      // A mark belongs to the character before it; one at the start of a
      // run has none and is dropped.
      if (!run.empty()) run.back().end = pos;
    } else if (cls == CharClass::kLetter || cls == CharClass::kDigit ||
               cls == CharClass::kIdeographic ||
               cls == CharClass::kKatakana) {
      run.push_back(Unit{start, pos});
    } else {
      // Separators, the punctuation that joins words ('.', ',', '\'',
      // '_', ':'), Letterlike Symbols and pictographs end the run.
      end_run();
    }
  }
  end_run();
}

}  // namespace vts::analysis
