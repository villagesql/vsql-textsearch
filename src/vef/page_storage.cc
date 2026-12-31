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

#include "vef/page_storage.h"

#include <algorithm>
#include <cstring>
#include <memory>
#include <mutex>

#include "index/bytes.h"

namespace vts::vef {
namespace {

namespace bytes = vts::index::bytes;
using index::BlobId;
using index::Status;
using vsql::preview_storage::Error;

// Root page contents, from the root page's data offset (integers
// little-endian):
//   u32 length of what follows, then
//   u32 magic, u8 version, f64 k1, f64 b, u64 memtable docs, u64 segments
//   per level, u16 + analyzer spec,
//   u32 blob count + u32 header pages, u32 free run count + (u32 first,
//   u32 count) runs, u32 + manifest
// Blob header page DATA area:
//   u32 magic, u64 size, u32 run count, (u32 first, u32 count) runs
constexpr uint32_t kRootMagic = 0x32535456;  // "VTS2"
constexpr uint8_t kRootVersion = 2;
constexpr uint32_t kBlobMagic = 0x42535456;  // "VTSB"

Status storage_error(const char *what) {
  return Status::error(std::string("text index storage: ") + what + ": " +
                       std::string(vsql::preview_storage::last_error()));
}

Status corrupt(const char *what) {
  return Status::error(std::string("text index storage is corrupt: ") + what);
}

void put_double(std::string *out, double d) {
  uint64_t v;
  std::memcpy(&v, &d, sizeof(v));
  bytes::put_u64(out, v);
}

double to_double(uint64_t v) {
  double d;
  std::memcpy(&d, &v, sizeof(d));
  return d;
}

uint32_t data_capacity(Space::Ref space) {
  return Page::get_size(space) - Page::HEADER_SIZE - Page::TRAILER_SIZE;
}

// Bytes the root page holds from its data offset.
uint32_t root_capacity(Space::Ref space, Page::Offset root_off) {
  return Page::get_size(space) - Page::TRAILER_SIZE - root_off;
}

// Adds run to sorted, non-adjacent runs.
void add_free(std::vector<std::pair<Page::Ref, uint32_t>> *runs,
              std::pair<Page::Ref, uint32_t> run) {
  runs->push_back(run);
  std::sort(runs->begin(), runs->end());
  std::vector<std::pair<Page::Ref, uint32_t>> merged;
  for (const auto &r : *runs) {
    if (!merged.empty() &&
        uint64_t{merged.back().first} + merged.back().second >= r.first) {
      const uint64_t end = std::max<uint64_t>(
          uint64_t{merged.back().first} + merged.back().second,
          uint64_t{r.first} + r.second);
      merged.back().second =
          static_cast<uint32_t>(end - merged.back().first);
    } else {
      merged.push_back(r);
    }
  }
  *runs = std::move(merged);
}

void add_page(std::vector<std::pair<Page::Ref, uint32_t>> *runs,
              Page::Ref page) {
  if (!runs->empty() &&
      uint64_t{runs->back().first} + runs->back().second == page) {
    runs->back().second++;
  } else {
    runs->emplace_back(page, 1);
  }
}

}  // namespace

uint64_t PageStorage::Blob::pages() const {
  uint64_t n = 0;
  for (const Run &r : runs) n += r.second;
  return n;
}

Page::Ref PageStorage::Blob::page(uint64_t i) const {
  for (const Run &r : runs) {
    if (i < r.second) return r.first + static_cast<Page::Ref>(i);
    i -= r.second;
  }
  return Page::INVALID_REF;
}

std::string PageStorage::encode_root(const Root &root) {
  std::string body;
  bytes::put_u32(&body, kRootMagic);
  bytes::put_u8(&body, kRootVersion);
  put_double(&body, root.meta.k1);
  put_double(&body, root.meta.b);
  bytes::put_u64(&body, root.meta.memtable_docs);
  bytes::put_u64(&body, root.meta.segments_per_level);
  bytes::put_u16(&body, static_cast<uint16_t>(root.meta.analyzer_spec.size()));
  body.append(root.meta.analyzer_spec);
  bytes::put_u32(&body, static_cast<uint32_t>(root.blobs.size()));
  for (Page::Ref b : root.blobs) bytes::put_u32(&body, b);
  bytes::put_u32(&body, static_cast<uint32_t>(root.free.size()));
  for (const Run &r : root.free) {
    bytes::put_u32(&body, r.first);
    bytes::put_u32(&body, r.second);
  }
  bytes::put_u32(&body, static_cast<uint32_t>(root.manifest.size()));
  body.append(root.manifest);
  std::string out;
  bytes::put_u32(&out, static_cast<uint32_t>(body.size()));
  out.append(body);
  return out;
}

Status PageStorage::decode_root(std::string_view in, Root *root) {
  bytes::Reader r(in);
  Root out;
  uint32_t magic;
  uint8_t version;
  uint64_t k1;
  uint64_t b;
  uint64_t memtable_docs;
  uint64_t segments_per_level;
  uint16_t spec_len;
  std::string_view spec;
  if (!r.u32(&magic) || magic != kRootMagic) return corrupt("bad root magic");
  if (!r.u8(&version) || version != kRootVersion) {
    return corrupt("unknown root version");
  }
  if (!r.u64(&k1) || !r.u64(&b) || !r.u64(&memtable_docs) ||
      !r.u64(&segments_per_level) || !r.u16(&spec_len) ||
      !r.bytes(spec_len, &spec)) {
    return corrupt("bad index metadata");
  }
  out.meta = IndexMeta{std::string(spec), to_double(k1), to_double(b),
                       memtable_docs, segments_per_level};
  uint32_t n;
  if (!r.u32(&n) || n > r.remaining() / 4) return corrupt("bad blob list");
  for (uint32_t i = 0; i < n; i++) {
    uint32_t page;
    if (!r.u32(&page)) return corrupt("bad blob list");
    out.blobs.push_back(page);
  }
  if (!r.u32(&n) || n > r.remaining() / 8) return corrupt("bad free list");
  for (uint32_t i = 0; i < n; i++) {
    uint32_t first;
    uint32_t count;
    if (!r.u32(&first) || !r.u32(&count)) return corrupt("bad free list");
    out.free.emplace_back(first, count);
  }
  std::string_view manifest;
  if (!r.u32(&n) || !r.bytes(n, &manifest)) return corrupt("bad manifest");
  out.manifest = std::string(manifest);
  if (!r.empty()) return corrupt("trailing bytes in the root page");
  *root = std::move(out);
  return Status::ok();
}

std::string PageStorage::encode_blob(const Blob &blob) {
  std::string out;
  bytes::put_u32(&out, kBlobMagic);
  bytes::put_u64(&out, blob.size);
  bytes::put_u32(&out, static_cast<uint32_t>(blob.runs.size()));
  for (const Run &r : blob.runs) {
    bytes::put_u32(&out, r.first);
    bytes::put_u32(&out, r.second);
  }
  return out;
}

Status PageStorage::decode_blob(std::string_view in, Blob *blob) {
  bytes::Reader r(in);
  Blob out;
  uint32_t magic;
  uint32_t n;
  if (!r.u32(&magic) || magic != kBlobMagic) return corrupt("bad blob magic");
  if (!r.u64(&out.size) || !r.u32(&n) || n > r.remaining() / 8) {
    return corrupt("bad blob header");
  }
  for (uint32_t i = 0; i < n; i++) {
    uint32_t first;
    uint32_t count;
    if (!r.u32(&first) || !r.u32(&count) || count == 0) {
      return corrupt("bad blob run");
    }
    out.runs.emplace_back(first, count);
  }
  *blob = std::move(out);
  return Status::ok();
}

Status PageStorage::create(Space::Ref space, Segment::TrxRef trx,
                           const IndexMeta &meta, Page::Ref *root) {
  if (meta.analyzer_spec.size() > kMaxSpecBytes) {
    return Status::error("analyzer spec is too long");
  }
  Root r;
  r.meta = meta;
  const std::string image = encode_root(r);

  Page::Ref root_ref = Page::INVALID_REF;
  Segment::RootInfo info;
  if (Segment::create(space, 1, trx, root_ref, info) != Error::SUCCESS) {
    return storage_error("create segment");
  }
  if (image.size() > root_capacity(space, info.data_offset)) {
    (void)Segment::drop(space, trx, root_ref);
    return Status::error("page size too small for the index metadata");
  }
  MtrCtx mtr_ctx;
  const MtrCtx::Ref mtr = mtr_ctx.start();
  Page page;
  const bool loaded =
      page.load(space, root_ref, Page::Latch::EXCLUSIVE, mtr) == Error::SUCCESS;
  if (loaded) {
    page.write_string(info.data_offset,
                      reinterpret_cast<const unsigned char *>(image.data()),
                      image.size(), mtr);
  }
  mtr_ctx.commit();
  if (!loaded) {
    const Status s = storage_error("load root page");
    (void)Segment::drop(space, trx, root_ref);
    return s;
  }
  *root = root_ref;
  return Status::ok();
}

Status PageStorage::open(Space::Ref space, Page::Ref root, IndexMeta *meta) {
  std::unique_lock lock(mutex_);
  space_ = space;
  root_page_ = root;
  capacity_ = data_capacity(space);

  std::string image;
  {
    MtrCtx mtr_ctx;
    const MtrCtx::Ref mtr = mtr_ctx.start();
    Page page;
    if (page.load(space, root, Page::Latch::SHARED, mtr) != Error::SUCCESS) {
      mtr_ctx.commit();
      return storage_error("load root page");
    }
    Segment::RootInfo info;
    if (Segment::get_root_info(page, info) != Error::SUCCESS) {
      mtr_ctx.commit();
      return storage_error("read root page layout");
    }
    root_off_ = info.data_offset;
    const char *p =
        reinterpret_cast<const char *>(page.get_data()) + root_off_;
    const uint32_t length = bytes::get_u32(p);
    if (length > root_capacity(space, root_off_) - 4) {
      mtr_ctx.commit();
      return corrupt("bad root length");
    }
    image.assign(p + 4, length);
    mtr_ctx.commit();
  }
  Root r;
  Status s = decode_root(image, &r);
  if (!s.is_ok()) return s;

  std::map<BlobId, Blob> blobs;
  for (Page::Ref id : r.blobs) {
    std::string header;
    {
      MtrCtx mtr_ctx;
      const MtrCtx::Ref mtr = mtr_ctx.start();
      Page page;
      if (page.load(space, id, Page::Latch::SHARED, mtr) != Error::SUCCESS) {
        mtr_ctx.commit();
        return storage_error("load blob header page");
      }
      header.assign(
          reinterpret_cast<const char *>(page.get_data()) + Page::HEADER_SIZE,
          capacity_);
      mtr_ctx.commit();
    }
    // decode_blob stops at the runs; the rest of the page is unused.
    bytes::Reader probe(header);
    uint32_t magic;
    uint64_t size;
    uint32_t n;
    if (!probe.u32(&magic) || !probe.u64(&size) || !probe.u32(&n) ||
        n > probe.remaining() / 8) {
      return corrupt("bad blob header");
    }
    Blob blob;
    s = decode_blob(std::string_view(header).substr(0, 16 + size_t{n} * 8),
                    &blob);
    if (!s.is_ok()) return s;
    if (blob.size > blob.pages() * capacity_) {
      return corrupt("blob larger than its pages");
    }
    blobs[id] = std::move(blob);
  }
  root_ = std::move(r);
  blobs_ = std::move(blobs);
  *meta = root_.meta;
  return Status::ok();
}

Status PageStorage::write_root(Page *root_page, const Root &root,
                               MtrCtx::Ref mtr) const {
  const std::string image = encode_root(root);
  if (image.size() > root_capacity(space_, root_off_)) {
    return Status::error(
        "text index storage: the index has too many segments for its root "
        "page");
  }
  root_page->write_string(root_off_,
                          reinterpret_cast<const unsigned char *>(image.data()),
                          image.size(), mtr);
  return Status::ok();
}

Status PageStorage::allocate(Page *root_page, Root *root, size_t n,
                             MtrCtx::Ref mtr,
                             std::vector<std::unique_ptr<Page>> *pages) {
  std::vector<Run> free = root->free;
  pages->clear();
  while (pages->size() < n && !free.empty()) {
    const Page::Ref ref = free.front().first;
    if (--free.front().second == 0) {
      free.erase(free.begin());
    } else {
      free.front().first++;
    }
    auto page = std::make_unique<Page>();
    if (page->load(space_, ref, Page::Latch::EXCLUSIVE, mtr) !=
        Error::SUCCESS) {
      return storage_error("load free page");
    }
    pages->push_back(std::move(page));
  }
  if (pages->size() < n) {
    Segment::Ref seg = nullptr;
    if (Segment::get_header(*root_page, 0, seg) != Error::SUCCESS) {
      return Status::error("text index storage: segment header not found");
    }
    while (pages->size() < n) {
      auto page = std::make_unique<Page>();
      if (page->load_new(seg, mtr) != Error::SUCCESS) {
        return storage_error("allocate page");
      }
      pages->push_back(std::move(page));
    }
  }
  root->free = std::move(free);
  return Status::ok();
}

Status PageStorage::blob_of(BlobId id, const Blob **blob) const {
  const auto it = blobs_.find(id);
  if (it == blobs_.end()) {
    return Status::error("text index storage: no such blob");
  }
  *blob = &it->second;
  return Status::ok();
}

Status PageStorage::create_blob(BlobId *id) {
  std::unique_lock lock(mutex_);
  MtrCtx mtr_ctx;
  const MtrCtx::Ref mtr = mtr_ctx.start();
  Page root_page;
  if (root_page.load(space_, root_page_, Page::Latch::EXCLUSIVE, mtr) !=
      Error::SUCCESS) {
    mtr_ctx.commit();
    return storage_error("load root page");
  }
  Root r = root_;
  std::vector<std::unique_ptr<Page>> pages;
  Status s = allocate(&root_page, &r, 1, mtr, &pages);
  if (!s.is_ok()) {
    mtr_ctx.commit();
    return s;
  }
  const Page::Ref header = pages[0]->get_ref();
  r.blobs.push_back(header);
  if (encode_root(r).size() > root_capacity(space_, root_off_)) {
    mtr_ctx.commit();
    return Status::error(
        "text index storage: the index has too many segments for its root "
        "page");
  }
  const Blob blob;
  const std::string image = encode_blob(blob);
  pages[0]->write_string(Page::HEADER_SIZE,
                         reinterpret_cast<const unsigned char *>(image.data()),
                         image.size(), mtr);
  s = write_root(&root_page, r, mtr);
  mtr_ctx.commit();
  if (!s.is_ok()) return s;
  root_ = std::move(r);
  blobs_[header] = blob;
  *id = header;
  return Status::ok();
}

Status PageStorage::drop_blob(BlobId id) {
  std::unique_lock lock(mutex_);
  const Blob *blob;
  Status s = blob_of(id, &blob);
  if (!s.is_ok()) return s;
  Root r = root_;
  std::erase(r.blobs, static_cast<Page::Ref>(id));
  add_free(&r.free, Run{static_cast<Page::Ref>(id), 1});
  for (const Run &run : blob->runs) add_free(&r.free, run);
  // If the free list outgrows the root page, its largest page numbers are
  // forgotten: those pages stay allocated to the segment, unused.
  while (encode_root(r).size() > root_capacity(space_, root_off_) &&
         !r.free.empty()) {
    r.free.pop_back();
  }

  MtrCtx mtr_ctx;
  const MtrCtx::Ref mtr = mtr_ctx.start();
  Page root_page;
  if (root_page.load(space_, root_page_, Page::Latch::EXCLUSIVE, mtr) !=
      Error::SUCCESS) {
    mtr_ctx.commit();
    return storage_error("load root page");
  }
  s = write_root(&root_page, r, mtr);
  mtr_ctx.commit();
  if (!s.is_ok()) return s;
  root_ = std::move(r);
  blobs_.erase(id);
  return Status::ok();
}

Status PageStorage::append(BlobId id, std::string_view bytes) {
  std::unique_lock lock(mutex_);
  const Blob *current;
  Status s = blob_of(id, &current);
  if (!s.is_ok()) return s;
  if (bytes.empty()) return Status::ok();

  Blob blob = *current;
  const uint64_t used_pages = (blob.size + capacity_ - 1) / capacity_;
  const uint64_t needed_pages =
      (blob.size + bytes.size() + capacity_ - 1) / capacity_;
  const size_t extra = static_cast<size_t>(needed_pages - used_pages);

  MtrCtx mtr_ctx;
  const MtrCtx::Ref mtr = mtr_ctx.start();
  // Latch order: root page, blob header page, data pages.
  Page root_page;
  Root r = root_;
  std::vector<std::unique_ptr<Page>> fresh;
  if (extra > 0) {
    if (root_page.load(space_, root_page_, Page::Latch::EXCLUSIVE, mtr) !=
        Error::SUCCESS) {
      mtr_ctx.commit();
      return storage_error("load root page");
    }
    s = allocate(&root_page, &r, extra, mtr, &fresh);
    if (!s.is_ok()) {
      mtr_ctx.commit();
      return s;
    }
    for (const auto &p : fresh) add_page(&blob.runs, p->get_ref());
  }
  const std::string header_image = encode_blob(blob);
  if (header_image.size() > capacity_) {
    mtr_ctx.commit();
    return Status::error(
        "text index storage: a blob has too many page runs");
  }
  Page header;
  if (header.load(space_, static_cast<Page::Ref>(id), Page::Latch::EXCLUSIVE,
                  mtr) != Error::SUCCESS) {
    mtr_ctx.commit();
    return storage_error("load blob header page");
  }

  // Nothing fails from here on.
  uint64_t at = blob.size;
  size_t done = 0;
  Page last;  // the partly filled page, if the blob ends inside one
  while (done < bytes.size()) {
    const uint64_t index = at / capacity_;
    const uint32_t offset = static_cast<uint32_t>(at % capacity_);
    Page *page;
    if (index < used_pages) {
      if (!last.is_loaded()) {
        if (last.load(space_, blob.page(index), Page::Latch::EXCLUSIVE, mtr) !=
            Error::SUCCESS) {
          mtr_ctx.commit();
          return storage_error("load data page");
        }
      }
      page = &last;
    } else {
      page = fresh[index - used_pages].get();
    }
    const size_t n = std::min<size_t>(capacity_ - offset, bytes.size() - done);
    page->write_string(
        static_cast<Page::Offset>(Page::HEADER_SIZE + offset),
        reinterpret_cast<const unsigned char *>(bytes.data()) + done, n, mtr);
    at += n;
    done += n;
  }
  blob.size = at;
  const std::string final_header = encode_blob(blob);
  header.write_string(Page::HEADER_SIZE,
                      reinterpret_cast<const unsigned char *>(
                          final_header.data()),
                      final_header.size(), mtr);
  if (extra > 0) {
    // allocate() only shrinks the free list, so the root still fits.
    s = write_root(&root_page, r, mtr);
  }
  mtr_ctx.commit();
  if (!s.is_ok()) return s;
  if (extra > 0) root_ = std::move(r);
  blobs_[id] = std::move(blob);
  return Status::ok();
}

Status PageStorage::overwrite(BlobId id, uint64_t offset,
                              std::string_view bytes) {
  std::unique_lock lock(mutex_);
  const Blob *blob;
  Status s = blob_of(id, &blob);
  if (!s.is_ok()) return s;
  if (offset > blob->size || bytes.size() > blob->size - offset) {
    return Status::error("text index storage: overwrite outside the blob");
  }
  MtrCtx mtr_ctx;
  const MtrCtx::Ref mtr = mtr_ctx.start();
  std::vector<std::unique_ptr<Page>> pages;
  uint64_t at = offset;
  size_t done = 0;
  while (done < bytes.size()) {
    const uint64_t index = at / capacity_;
    const uint32_t in_page = static_cast<uint32_t>(at % capacity_);
    auto page = std::make_unique<Page>();
    if (page->load(space_, blob->page(index), Page::Latch::EXCLUSIVE, mtr) !=
        Error::SUCCESS) {
      mtr_ctx.commit();
      return storage_error("load data page");
    }
    const size_t n = std::min<size_t>(capacity_ - in_page, bytes.size() - done);
    page->write_string(
        static_cast<Page::Offset>(Page::HEADER_SIZE + in_page),
        reinterpret_cast<const unsigned char *>(bytes.data()) + done, n, mtr);
    pages.push_back(std::move(page));
    at += n;
    done += n;
  }
  mtr_ctx.commit();
  return Status::ok();
}

Status PageStorage::read(BlobId id, uint64_t offset, size_t length,
                         std::string *out) const {
  std::shared_lock lock(mutex_);
  const Blob *blob;
  Status s = blob_of(id, &blob);
  if (!s.is_ok()) return s;
  if (offset > blob->size || length > blob->size - offset) {
    return Status::error("text index storage: read outside the blob");
  }
  out->clear();
  out->reserve(length);
  uint64_t at = offset;
  while (out->size() < length) {
    const uint64_t index = at / capacity_;
    const uint32_t in_page = static_cast<uint32_t>(at % capacity_);
    const size_t n = std::min<size_t>(capacity_ - in_page, length - out->size());
    MtrCtx mtr_ctx;
    const MtrCtx::Ref mtr = mtr_ctx.start();
    Page page;
    if (page.load(space_, blob->page(index), Page::Latch::SHARED, mtr) !=
        Error::SUCCESS) {
      mtr_ctx.commit();
      return storage_error("load data page");
    }
    out->append(reinterpret_cast<const char *>(page.get_data()) +
                    Page::HEADER_SIZE + in_page,
                n);
    mtr_ctx.commit();
    at += n;
  }
  return Status::ok();
}

Status PageStorage::size(BlobId id, uint64_t *size) const {
  std::shared_lock lock(mutex_);
  const Blob *blob;
  Status s = blob_of(id, &blob);
  if (!s.is_ok()) return s;
  *size = blob->size;
  return Status::ok();
}

Status PageStorage::list_blobs(std::vector<BlobId> *blobs) const {
  std::shared_lock lock(mutex_);
  blobs->clear();
  for (const auto &[id, blob] : blobs_) blobs->push_back(id);
  return Status::ok();
}

Status PageStorage::read_manifest(std::string *manifest) const {
  std::shared_lock lock(mutex_);
  *manifest = root_.manifest;
  return Status::ok();
}

Status PageStorage::write_manifest(std::string_view manifest) {
  std::unique_lock lock(mutex_);
  Root r = root_;
  r.manifest = manifest;
  MtrCtx mtr_ctx;
  const MtrCtx::Ref mtr = mtr_ctx.start();
  Page root_page;
  if (root_page.load(space_, root_page_, Page::Latch::EXCLUSIVE, mtr) !=
      Error::SUCCESS) {
    mtr_ctx.commit();
    return storage_error("load root page");
  }
  Status s = write_root(&root_page, r, mtr);
  mtr_ctx.commit();
  if (!s.is_ok()) return s;
  root_ = std::move(r);
  return Status::ok();
}

}  // namespace vts::vef
