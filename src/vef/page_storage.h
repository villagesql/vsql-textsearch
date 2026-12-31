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

// index::Storage on VEF storage pages.
//
// One storage segment per index. Its root page holds, after the segment
// header: the index metadata (analyzer spec, k1, b), the list of blobs, a
// list of free pages and the manifest. A blob is a header page (its size
// and its data pages, as runs of consecutive page numbers) plus data pages
// whose DATA areas, in run order, hold the blob's bytes. The blob id is the
// header page number.
//
// The storage API cannot return a page to the tablespace, so a dropped
// blob's pages go to the free list and new blobs take pages from it first.
//
// Each Storage call is one mini-transaction, so it is atomic and durable
// through redo. Calls are thread safe; reads run in parallel with each
// other.

#ifndef VTS_VEF_PAGE_STORAGE_H
#define VTS_VEF_PAGE_STORAGE_H

#include <villagesql/preview/storage_api.h>

#include <cstdint>
#include <map>
#include <memory>
#include <shared_mutex>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "index/storage.h"

namespace vts::vef {

using vsql::preview_storage::MtrCtx;
using vsql::preview_storage::Page;
using vsql::preview_storage::Segment;
using vsql::preview_storage::Space;

// What the root page records about the index besides its storage: its
// settings, which the server passes only to create().
struct IndexMeta {
  std::string analyzer_spec;  // canonical analyzer spec
  double k1 = 0.0;
  double b = 0.0;
  uint64_t memtable_docs = 0;
  uint64_t segments_per_level = 0;
};

class PageStorage final : public index::Storage {
 public:
  static constexpr size_t kMaxSpecBytes = 1024;

  PageStorage() = default;
  PageStorage(const PageStorage &) = delete;
  PageStorage &operator=(const PageStorage &) = delete;

  // Creates the storage segment and its root page. On success *root is the
  // segment root, to be kept as the index's storage reference.
  static index::Status create(Space::Ref space, Segment::TrxRef trx,
                              const IndexMeta &meta, Page::Ref *root);

  // Opens the storage at root and reads the index metadata.
  index::Status open(Space::Ref space, Page::Ref root, IndexMeta *meta);

  index::Status create_blob(index::BlobId *id) override;
  index::Status drop_blob(index::BlobId id) override;
  index::Status append(index::BlobId id, std::string_view bytes) override;
  index::Status overwrite(index::BlobId id, uint64_t offset,
                          std::string_view bytes) override;
  index::Status read(index::BlobId id, uint64_t offset, size_t length,
                     std::string *out) const override;
  index::Status size(index::BlobId id, uint64_t *size) const override;
  index::Status list_blobs(std::vector<index::BlobId> *blobs) const override;
  index::Status read_manifest(std::string *manifest) const override;
  index::Status write_manifest(std::string_view manifest) override;

 private:
  // A run of consecutive pages: first page, count.
  using Run = std::pair<Page::Ref, uint32_t>;

  // The root page's contents after the segment header.
  struct Root {
    IndexMeta meta;
    std::vector<Page::Ref> blobs;  // header pages
    std::vector<Run> free;         // sorted, not adjacent
    std::string manifest;
  };

  struct Blob {
    uint64_t size = 0;
    std::vector<Run> runs;
    uint64_t pages() const;
    // The page holding the i-th DATA area of the blob.
    Page::Ref page(uint64_t i) const;
  };

  static std::string encode_root(const Root &root);
  static index::Status decode_root(std::string_view bytes, Root *root);
  static std::string encode_blob(const Blob &blob);
  static index::Status decode_blob(std::string_view bytes, Blob *blob);

  // Writes root to the latched root page; fails if it does not fit.
  index::Status write_root(Page *root_page, const Root &root,
                           MtrCtx::Ref mtr) const;
  // Takes n pages, latched exclusively in mtr, for a blob: from
  // root->free first, then new pages from the segment. Changes root only
  // on success.
  index::Status allocate(Page *root_page, Root *root, size_t n,
                         MtrCtx::Ref mtr,
                         std::vector<std::unique_ptr<Page>> *pages);
  index::Status blob_of(index::BlobId id, const Blob **blob) const;

  Space::Ref space_ = 0;
  Page::Ref root_page_ = Page::INVALID_REF;
  uint32_t capacity_ = 0;  // bytes in a page's DATA area
  // Where the index's data starts on the root page (Segment::RootInfo).
  Page::Offset root_off_ = 0;

  mutable std::shared_mutex mutex_;
  Root root_;
  std::map<index::BlobId, Blob> blobs_;
};

}  // namespace vts::vef

#endif  // VTS_VEF_PAGE_STORAGE_H
