# shellcheck shell=bash
# Sourced by scripts/release.sh: builds, gates and stages the speaker-helper that ships inside every hark archive.
# Needs from the caller: root, work, dry, die, log, VULKAN_SDK_URL, VULKAN_SDK_SHA256, VULKAN_SDK_VERSION, HELPER_TAG, HELPER_DIR.
# root and work come from the caller, and the helper_*_out results are read there.
# shellcheck disable=SC2154,SC2034

HELPER_IMAGE_BASE="ubuntu:22.04"
HELPER_CMAKE_VERSION="3.31.6"
# build.rs of speaker-helper assumes the pre-1.100 target/<profile>/build/<pkg>-<hash>/out layout, so stable is pinned.
HELPER_RUST_VERSION="1.95.0"
helper_cache="$root/target/helper-cache"
helper_deps="$root/target/helper-deps"
helper_license_hits=""

# Refuses a helper checkout that is not exactly the tag; with soft=1 (dry run with HARK_RELEASE_ALLOW_DIRTY=1) problems are warnings.
helper_preflight() {
  local soft="$1" dir="$HELPER_DIR" problems=() out
  [[ -d "$dir" ]] || die "HARK_RELEASE_HELPER_DIR is not a directory"
  git -C "$dir" rev-parse --git-dir >/dev/null 2>&1 || die "HARK_RELEASE_HELPER_DIR is not a git checkout"
  [[ "$(git -C "$dir" describe --exact-match --tags HEAD 2>/dev/null || true)" == "$HELPER_TAG" ]] \
    || problems+=("speaker-helper HEAD is not exactly $HELPER_TAG")
  [[ -z "$(git -C "$dir" status --porcelain)" ]] || problems+=("speaker-helper tree is not clean")
  out="$(git -C "$dir" submodule status 2>/dev/null || true)"
  if grep -qE '^[-+]' <<<"$out"; then problems+=("a top-level speaker-helper submodule is uninitialised or at another commit"); fi
  out="$(git -C "$dir" submodule status --recursive 2>/dev/null || true)"
  if grep -qE '^\+' <<<"$out"; then problems+=("a nested speaker-helper submodule is at another commit"); fi
  local p
  if (( ${#problems[@]} )); then
    for p in "${problems[@]}"; do
      if (( soft )); then echo "warning: $p (dry run with HARK_RELEASE_ALLOW_DIRTY=1)"; else echo "release: $p" >&2; fi
    done
    (( soft )) || die "speaker-helper checkout at HARK_RELEASE_HELPER_DIR does not match $HELPER_TAG"
  fi
  [[ -f "$dir/LICENSE" && -f "$dir/THIRD_PARTY_NOTICES.md" ]] || die "speaker-helper LICENSE or THIRD_PARTY_NOTICES.md is missing"
  echo "speaker-helper: $HELPER_TAG at $(git -C "$dir" rev-parse --short HEAD)"
}

# Copies the helper's tracked files, submodules included, to $1 keeping mtimes so cached builds stay valid.
helper_copy_src() {
  local dst="$1"
  mkdir -p "$dst"
  git -C "$HELPER_DIR" ls-files --recurse-submodules -z | rsync -a --from0 --files-from=- "$HELPER_DIR/" "$dst/"
}

# Fails when the helper lacks any file that THIRD_PARTY_NOTICES.md names under third_party/; prints the files to ship.
helper_notice_files() {
  local p f
  while read -r p; do
    f="${p%[.,;:\`\)]}"; f="${f%/}"
    [[ -d "$HELPER_DIR/$f" ]] && continue
    [[ -f "$HELPER_DIR/$f" ]] || die "THIRD_PARTY_NOTICES.md names $f but the helper checkout has no such file"
    echo "$f"
  done < <(grep -oE 'third_party/[A-Za-z0-9._/+-]+' "$HELPER_DIR/THIRD_PARTY_NOTICES.md" | sort -u)
}

# Fills $1/speaker-helper: $2 = built output dir (binary or exe, plus lib/ or the DLLs), $3 = linux|macos|windows.
helper_stage() {
  local d="$1/speaker-helper" out="$2" os="$3" f
  rm -rf "$d"; mkdir -p "$d"
  case "$os" in
    windows)
      cp "$out/speaker-helper.exe" "$d/"
      [[ -s "$out/shipped-dlls.txt" ]] || die "windows helper: $out/shipped-dlls.txt is missing or empty"
      while read -r f; do cp "$out/$f" "$d/$f" || die "windows helper: $f listed in shipped-dlls.txt is missing"; done < "$out/shipped-dlls.txt" ;;
    *)
      cp -a "$out/speaker-helper" "$d/speaker-helper"
      [[ -d "$out/lib" ]] || die "$os helper: no lib/ beside the binary"
      cp -a "$out/lib" "$d/lib"
      chmod 755 "$d/speaker-helper" ;;
  esac
  cp "$HELPER_DIR/LICENSE" "$HELPER_DIR/THIRD_PARTY_NOTICES.md" "$d/"
  while read -r f; do
    mkdir -p "$d/$(dirname "$f")"
    cp "$HELPER_DIR/$f" "$d/$f"
  done < <(helper_notice_files)
}

# Licence gate: no lm:: or flashlight symbol may ship. Prints and enforces the count: $1 = label, $2 = binaries checked, $3 = symbols found.
helper_gate_report() {
  local label="$1" files="$2" hits="$3"
  echo "licence gate $label: $files binaries checked, $hits lm::/flashlight symbols"
  helper_license_hits="$helper_license_hits$label=$hits/$files;"
  (( hits == 0 )) || die "$label helper: $hits symbols match lm:: or flashlight, and none may ship"
}

helper_gate_linux() {
  local out="$1" f n=0 hits=0 c
  for f in "$out/speaker-helper" "$out"/lib/*.so*; do
    [[ -L "$f" ]] && continue
    n=$((n + 1))
    c="$(nm -DC "$f" 2>/dev/null | grep -c -E 'lm::|flashlight' || true)"
    hits=$((hits + c))
  done
  helper_gate_report linux "$n" "$hits"
}

# The exe and DLLs carry no COFF symbol table, so besides llvm-nm the bytes are scanned for MSVC-mangled and demangled lm and flashlight namespaces.
helper_gate_windows() {
  local out="$1" f n=0 hits=0 c
  command -v llvm-nm >/dev/null || die "missing tool llvm-nm"
  for f in "$out/speaker-helper.exe" $(sed "s|^|$out/|" "$out/shipped-dlls.txt"); do
    n=$((n + 1))
    c="$(llvm-nm --demangle "$f" 2>/dev/null | grep -c -E 'lm::|flashlight' || true)"
    hits=$((hits + c))
    c="$( { grep -a -o -E '@lm@@|@flashlight@@|lm::|flashlight::' "$f" || true; } | wc -l)"
    hits=$((hits + c))
  done
  helper_gate_report windows "$n" "$hits"
}

# Smoke on an extracted archive root ($1): the helper starts, the loader finds every library, a missing model argument exits 2 with an error line.
helper_smoke_script() {
  local f="$work/helper-smoke.sh"
  cat > "$f" <<'SMOKE'
set -u
cd "$1/speaker-helper" || { echo "HELPER: no speaker-helper/ in the archive"; exit 1; }
for x in speaker-helper LICENSE THIRD_PARTY_NOTICES.md; do [ -e "$x" ] || { echo "HELPER: missing $x"; exit 1; }; done
[ -d lib ] || { echo "HELPER: missing lib/"; exit 1; }
out="$(mktemp)"
./speaker-helper --protocol 1 < /dev/null > "$out" 2> /dev/null
rc=$?
first="$(head -n 1 "$out")"
rm -f "$out"
case "$first" in *'"type":"error"'*) ;; *) echo "HELPER: first stdout line is not an error line: $first"; exit 1 ;; esac
[ "$rc" = 2 ] || { echo "HELPER: exit code $rc, expected 2"; exit 1; }
echo "HELPER: exit 2, $first"
SMOKE
  echo "$f"
}

# ---- Linux: Ubuntu 22.04 container (glibc 2.35), static SentencePiece, the pinned LunarG SDK for headers, loader and glslc
build_helper_linux() {
  log "speaker-helper linux build (container $HELPER_IMAGE_BASE)"
  local cache="$helper_cache/linux"
  mkdir -p "$cache/cargo" "$cache/target" "$cache/sentencepiece" "$helper_deps" "$work/helper-src"
  cat > "$cache/Containerfile" <<EOF
FROM $HELPER_IMAGE_BASE
ENV DEBIAN_FRONTEND=noninteractive RUSTUP_HOME=/opt/rustup VULKAN_SDK=/opt/vksdk CMAKE_PREFIX_PATH=/opt/vksdk PATH=/opt/vksdk/bin:/opt/cargo/bin:\$PATH
RUN apt-get update && apt-get install -y --no-install-recommends \\
      ca-certificates curl xz-utils bzip2 build-essential ninja-build git pkg-config python3 python3-pip \\
    && rm -rf /var/lib/apt/lists/* && pip3 install --no-cache-dir cmake==$HELPER_CMAKE_VERSION
RUN curl -fsSL -o /tmp/sdk.tar.xz $VULKAN_SDK_URL \\
    && echo "$VULKAN_SDK_SHA256  /tmp/sdk.tar.xz" | sha256sum -c - \\
    && mkdir -p /opt/vksdk/lib /tmp/sdkx \\
    && tar -xJf /tmp/sdk.tar.xz -C /tmp/sdkx --strip-components=2 $VULKAN_SDK_VERSION/x86_64/bin/glslc $VULKAN_SDK_VERSION/x86_64/include $VULKAN_SDK_VERSION/x86_64/lib/VulkanLoader $VULKAN_SDK_VERSION/x86_64/share/cmake/SPIRV-Headers \\
    && cp -r /tmp/sdkx/bin /tmp/sdkx/include /opt/vksdk/ && mkdir -p /opt/vksdk/share/cmake && cp -r /tmp/sdkx/share/cmake/SPIRV-Headers /opt/vksdk/share/cmake/ && cp -a /tmp/sdkx/lib/VulkanLoader/lib/libvulkan.so* /opt/vksdk/lib/ \\
    && rm -rf /tmp/sdk.tar.xz /tmp/sdkx && glslc --version
RUN CARGO_HOME=/opt/cargo curl -fsSL https://sh.rustup.rs | CARGO_HOME=/opt/cargo sh -s -- -y --profile minimal --default-toolchain $HELPER_RUST_VERSION
EOF
  local img
  img="hark-helper-linux:$(sha256sum "$cache/Containerfile" | cut -c1-12)"
  podman image exists "$img" || podman build -q -t "$img" -f "$cache/Containerfile" "$cache" >/dev/null
  helper_copy_src "$work/helper-src"
  # SentencePiece is a static archive built once per cache by the NeMo-Speech.cpp script; the sources it clones are cached with it.
  podman run --rm --security-opt label=disable \
    -v "$work/helper-src:/src" -v "$cache/target:/src/target" -v "$cache/sentencepiece:/src/third_party/NeMo-Speech.cpp/.deps" \
    -v "$cache/cargo:/cache/cargo" -v "$helper_deps:/deps" \
    -e CARGO_HOME=/cache/cargo -e SH_DEPS_DIR=/deps -w /src "$img" bash -euc '
      [ -f third_party/NeMo-Speech.cpp/.deps/sentencepiece/lib/libsentencepiece.a ] || (cd third_party/NeMo-Speech.cpp && JOBS=4 scripts/build_sentencepiece_static.sh)
      scripts/fetch-deps.sh
      cargo build --release --locked'
  local out="$work/helper-linux"
  rm -rf "$out"; mkdir -p "$out"
  cp -a "$cache/target/release/speaker-helper" "$cache/target/release/lib" "$out/"
  echo "linux helper needs glibc >= $(objdump -T "$out/speaker-helper" | grep -o 'GLIBC_[0-9.]*' | sed 's/GLIBC_//' | sort -V | tail -1)"
  helper_gate_linux "$out"
  helper_linux_out="$out"
}

# ---- Windows: the helper's own cross build on this machine (cargo-xwin), DLLs from shipped-dlls.txt
build_helper_windows() {
  log "speaker-helper windows build (cargo-xwin)"
  local src="$helper_cache/windows/src" t=x86_64-pc-windows-msvc
  mkdir -p "$src" "$helper_deps"
  helper_copy_src "$work/helper-src-win"
  rsync -a --delete --exclude /target "$work/helper-src-win/" "$src/"
  rm -rf "$work/helper-src-win"
  # The mirror sits inside the hark checkout; the ceiling keeps NeMo-Speech.cpp from taking hark's git metadata for llama.cpp's.
  ( cd "$src" && GIT_CEILING_DIRECTORIES="$helper_cache/windows" SH_DEPS_DIR="$helper_deps" scripts/build-windows.sh )
  local out="$src/target/$t/release"
  [[ -f "$out/speaker-helper.exe" ]] || die "the windows helper build produced no exe"
  helper_gate_windows "$out"
  helper_windows_out="$out"
}

# ---- macOS: build on the Mac from the same source; signing and the license gate run in the caller's ssh session
build_helper_macos_remote() {
  log "speaker-helper macos build ($MAC_HOST)"
  local dst="hark-release-helper"
  # target/ is kept between runs so cargo and CMake can reuse earlier compiles; everything else is replaced.
  git -C "$HELPER_DIR" ls-files --recurse-submodules -z | tar -C "$HELPER_DIR" --null -T - -cf - \
    | ssh "$MAC_HOST" "mkdir -p ~/$dst && cd ~/$dst && find . -mindepth 1 -maxdepth 1 ! -name target -exec rm -rf {} + && tar -x -C ~/$dst"
  ssh "$MAC_HOST" "bash -lc 'cd ~/$dst && scripts/build-macos.sh'"
}

# Fetches the signed helper from the Mac into $work/helper-macos.
fetch_helper_macos() {
  local out="$work/helper-macos"
  rm -rf "$out"; mkdir -p "$out"
  ssh "$MAC_HOST" 'cd ~/hark-release-helper/target/release && tar -cf - speaker-helper lib' | tar -x -C "$out"
  helper_macos_out="$out"
}
