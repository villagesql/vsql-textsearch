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

// How a search reaches the index: the second argument of bm25_distance(),
// a plain string, or a bm25_query(text) value, whose text may use the
// operators of query::parse_ranked(). A plain string is plain ranked text.
//
//   SET @q = bm25_query('+lazy -cat fox');
//   ... ORDER BY bm25_distance(body, @q)

#ifndef VTS_VEF_QUERY_VALUE_H
#define VTS_VEF_QUERY_VALUE_H

#include <string>
#include <string_view>

namespace vts::vef {

struct QueryValue {
  std::string_view text;
  bool operators = false;  // the text uses operators
};

// A bm25_query() value is this marker, then the text. Its control
// characters keep it apart from text anyone would search for.
inline constexpr std::string_view kQueryValueMarker = "\x1f" "bm25_query\x1f";

inline std::string encode_query_value(std::string_view text) {
  std::string out(kQueryValueMarker);
  out += text;
  return out;
}

// What scores depend on, to match a scan with the calls that score its rows:
// the text, and whether it uses operators.
inline std::string scoring_key(const QueryValue &q) {
  std::string key;
  if (q.operators) key += '\x1f';
  key += q.text;
  return key;
}

// The parts of value, which views into it.
inline QueryValue decode_query_value(std::string_view value) {
  if (value.substr(0, kQueryValueMarker.size()) != kQueryValueMarker) {
    return QueryValue{value, false};
  }
  return QueryValue{value.substr(kQueryValueMarker.size()), true};
}

}  // namespace vts::vef

#endif  // VTS_VEF_QUERY_VALUE_H
