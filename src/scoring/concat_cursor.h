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

#ifndef VTS_SCORING_CONCAT_CURSOR_H
#define VTS_SCORING_CONCAT_CURSOR_H

#include <memory>
#include <vector>

#include "scoring/posting_cursor.h"

namespace vts::scoring {

// One term's postings from several sources whose document ranges do not
// overlap and come in ascending order (segments, then the memtable), as one
// list.
class ConcatCursor final : public PostingCursor {
 public:
  explicit ConcatCursor(std::vector<std::unique_ptr<PostingCursor>> parts);

  DocId doc() const override { return doc_; }
  void next() override;
  void advance(DocId target) override;
  uint32_t tf() const override { return parts_[current_]->tf(); }
  uint8_t norm() const override { return parts_[current_]->norm(); }
  bool block_info(DocId target, BlockInfo *out) const override;
  uint32_t max_tf() const override { return max_tf_; }
  uint8_t min_norm() const override { return min_norm_; }

 private:
  // Moves past exhausted parts and sets doc_.
  void settle();

  std::vector<std::unique_ptr<PostingCursor>> parts_;
  size_t current_ = 0;
  DocId doc_ = kNoMoreDocs;
  uint32_t max_tf_ = 0;
  uint8_t min_norm_ = 255;
};

}  // namespace vts::scoring

#endif  // VTS_SCORING_CONCAT_CURSOR_H
