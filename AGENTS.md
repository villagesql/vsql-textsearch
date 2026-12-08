# AGENTS.md

This file provides guidance to AI coding assistants when working with code in this repository.

**Note**: Also check `AGENTS.local.md` for additional local development instructions when present.

## Project Overview

`vsql-textsearch` is a BM25 full-text search index for VillageSQL, built as a VEF extension. It adds the `DOC(n)` column type, the `bm25` index type, and the search functions.

Install name (underscores): `vsql_textsearch`
GitHub repo name (hyphens): `vsql-textsearch`

`README.md` owns the user-facing facts: the server it needs, the preview flag, the SQL surface, the current limits, and the relevance results. Read it before you change behavior, and update it in the same change.

## Layout

Most of the code is a search engine that compiles without the VillageSQL SDK. Only `src/vef/` includes the SDK headers. Keep it that way, so that the unit tests run without a server.

- `src/analysis/` — tokenizer, stopwords, and stemmers (the analyzers)
- `src/query/` — query and filter parsing and matching
- `src/scoring/` — BM25, posting cursors, and top-k selection
- `src/index/` — segments, merging, record logs, and transaction visibility
- `src/storage/` — the `DOC(n)` column store pages, compiled into the extension
- `src/vef/` — the extension: type, index, and function registration (`extension.cc`)
- `third_party/` — vendored Porter and Snowball stemmers and stopword lists; `third_party/README.md` records each source and license
- `test/unit/` — C++ unit tests for the engine, run with `ctest`
- `mysql-test/` — MTR tests against a running server
- `tools/` — relevance checks against other BM25 implementations

`CMakeLists.txt` defines the build options (`VTS_BUILD_EXTENSION`, `VTS_BUILD_TESTS`, `VTS_BUILD_TOOLS`). The extension builds against the dev ABI headers, because it uses preview capabilities.

## Build and Test

The commands are in `README.md`, under "Building" and "MTR tests". `build.sh` builds the extension and installs the `.veb`; it needs `VillageSQL_BUILD_DIR` set to a server build directory.

CI runs the commands in `.github/workflows/ci.yml`. Run those commands, with the same flags, before you call a change verified. The extension job builds against the server's nightly build.

## Conventions

- C++20 (`CMakeLists.txt`). Naming: lowercase with underscores.
- Every new `.cc`, `.h`, and `CMakeLists.txt` file starts with the GPL v2 copyright header. Copy it from `src/vef/extension.cc`.
- Every change to engine code gets a unit test in `test/unit/`. Every change to SQL behavior gets an MTR test in `mysql-test/`.
- The version is in `manifest.json`. Raise it in the first change after a release, and tag a GitHub release for it.
