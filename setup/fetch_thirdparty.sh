#!/usr/bin/env bash
# Fetch ENACT's third-party dependencies into src/.
#
# Each repository is cloned at the exact commit recorded in
# setup/thirdparty/manifest.tsv, then ENACT's local changes are applied from
# setup/thirdparty/patches/<name>.patch and setup/thirdparty/overlay/<name>/.
#
# ENACT does not redistribute any of this code; it is fetched from upstream and
# stays under its own licence. See src/README.md for the licence of each.
#
#   bash setup/fetch_thirdparty.sh            # fetch everything
#   bash setup/fetch_thirdparty.sh MoGe GVHMR # fetch only these
#   FORCE=1 bash setup/fetch_thirdparty.sh    # re-fetch, discarding existing trees

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MANIFEST="$ROOT/setup/thirdparty/manifest.tsv"
PATCHES="$ROOT/setup/thirdparty/patches"
OVERLAY="$ROOT/setup/thirdparty/overlay"
WANT=("$@")

command -v git >/dev/null || { echo "git is required" >&2; exit 1; }
[ -f "$MANIFEST" ] || { echo "missing $MANIFEST" >&2; exit 1; }

wanted () {
    [ ${#WANT[@]} -eq 0 ] && return 0
    local n; for n in "${WANT[@]}"; do [ "$n" = "$1" ] && return 0; done
    return 1
}

mkdir -p "$ROOT/src"
failed=()

while IFS=$'\t' read -r name url commit licence; do
    case "$name" in ''|\#*) continue;; esac
    wanted "$name" || continue

    dest="$ROOT/src/$name"
    echo
    echo "── $name  ($licence)"

    if [ -d "$dest" ]; then
        if [ "${FORCE:-0}" = "1" ]; then
            echo "   removing existing tree (FORCE=1)"
            rm -rf "$dest"
        else
            echo "   already present, skipping (FORCE=1 to re-fetch)"
            continue
        fi
    fi

    # Clone without submodules: ENACT uses only each repository's own code.
    if ! git clone -q --no-checkout --filter=blob:none "$url" "$dest"; then
        echo "   !! clone failed" >&2; failed+=("$name"); continue
    fi
    if ! git -C "$dest" checkout -q "$commit"; then
        echo "   !! commit $commit not found" >&2; failed+=("$name"); continue
    fi
    echo "   at $(git -C "$dest" rev-parse --short HEAD)"

    if [ -f "$PATCHES/$name.patch" ]; then
        if git -C "$dest" apply --verbose "$PATCHES/$name.patch" 2>/dev/null; then
            echo "   applied $name.patch"
        else
            echo "   !! $name.patch did not apply" >&2; failed+=("$name"); continue
        fi
    fi

    if [ -d "$OVERLAY/$name" ]; then
        cp -r "$OVERLAY/$name/." "$dest/"
        echo "   copied overlay files"
    fi
done < "$MANIFEST"

echo
if [ ${#failed[@]} -gt 0 ]; then
    echo "FAILED: ${failed[*]}" >&2
    exit 1
fi
echo "Third-party sources ready in src/."
