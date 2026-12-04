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

#include "scoring/concat_cursor.h"

#include <algorithm>
#include <utility>

namespace vts::scoring {

ConcatCursor::ConcatCursor(std::vector<std::unique_ptr<PostingCursor>> parts)
    : parts_(std::move(parts)) {
  for (const auto &p : parts_) {
    max_tf_ = std::max(max_tf_, p->max_tf());
    min_norm_ = std::min(min_norm_, p->min_norm());
  }
  settle();
}

void ConcatCursor::settle() {
  while (current_ < parts_.size() &&
         parts_[current_]->doc() == kNoMoreDocs) {
    current_++;
  }
  doc_ = current_ < parts_.size() ? parts_[current_]->doc() : kNoMoreDocs;
}

void ConcatCursor::next() {
  if (current_ >= parts_.size()) return;
  parts_[current_]->next();
  settle();
}

void ConcatCursor::advance(DocId target) {
  if (doc_ >= target) return;
  while (current_ < parts_.size()) {
    parts_[current_]->advance(target);
    doc_ = parts_[current_]->doc();
    if (doc_ != kNoMoreDocs) return;
    current_++;
  }
}

bool ConcatCursor::block_info(DocId target, BlockInfo *out) const {
  // Parts before current_ hold only documents before the current one, which
  // are below any target a caller asks about.
  for (size_t i = current_; i < parts_.size(); i++) {
    if (parts_[i]->block_info(target, out)) return true;
  }
  return false;
}

}  // namespace vts::scoring
