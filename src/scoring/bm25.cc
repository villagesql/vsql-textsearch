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

#include "scoring/bm25.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>

namespace vts::scoring {

namespace {

// Lengths below this are stored exactly.
constexpr uint32_t kExactLengths = 24;
constexpr uint64_t kMaxLength = std::numeric_limits<int32_t>::max();

// A value as a small float: below 16 exactly, otherwise three stored mantissa
// bits under an implicit leading one, and the shift in the bits above them.
uint32_t to_small_float(uint32_t value) {
  const int width = std::bit_width(value);
  if (width < 4) return value;
  const int shift = width - 4;
  return ((value >> shift) & 0x7) | (static_cast<uint32_t>(shift + 1) << 3);
}

uint32_t from_small_float(uint32_t code) {
  const uint32_t mantissa = code & 0x7;
  const int shift = static_cast<int>(code >> 3) - 1;
  return shift < 0 ? mantissa : (mantissa | 0x8) << shift;
}

}  // namespace

double CollectionStats::average_length() const {
  if (doc_count == 0 || total_length == 0) return 1.0;
  return static_cast<double>(total_length) / static_cast<double>(doc_count);
}

double idf(uint64_t doc_count, uint64_t doc_freq) {
  const double n = static_cast<double>(doc_count);
  const double df = static_cast<double>(std::min(doc_freq, doc_count));
  return std::log(1.0 + (n - df + 0.5) / (df + 0.5));
}

uint8_t encode_length(uint64_t length) {
  length = std::min(length, kMaxLength);
  if (length < kExactLengths) return static_cast<uint8_t>(length);
  return static_cast<uint8_t>(
      kExactLengths +
      to_small_float(static_cast<uint32_t>(length - kExactLengths)));
}

uint32_t decode_length(uint8_t norm) {
  if (norm < kExactLengths) return norm;
  return kExactLengths + from_small_float(norm - kExactLengths);
}

TermScorer::TermScorer(const Bm25Params &params, const CollectionStats &stats,
                       uint64_t doc_freq, double query_weight)
    : weight_(query_weight * idf(stats.doc_count, doc_freq) *
              (params.k1 + 1.0)) {
  const double average = stats.average_length();
  for (size_t norm = 0; norm < length_factor_.size(); norm++) {
    const double length =
        static_cast<double>(decode_length(static_cast<uint8_t>(norm)));
    length_factor_[norm] =
        params.k1 * (1.0 - params.b + params.b * length / average);
  }
}

}  // namespace vts::scoring
