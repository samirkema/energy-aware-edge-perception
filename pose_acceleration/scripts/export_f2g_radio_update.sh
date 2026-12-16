#!/usr/bin/env bash
# Fetch and export a teammate revision for inspection without changing the checkout.
set -euo pipefail

if (( $# > 1 )); then
  printf 'Usage: bash %s [branch-or-commit; default: main]\n' "$0" >&2
  exit 2
fi

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
repo="${F2G_TEAMMATE_REPO:-$HOME/projects/f2g_pose/energy-aware-edge-perception}"
ref="${1:-main}"
export_root="$script_dir/../f2g-radio-update"

if [[ ! -d "$repo" ]] || ! git -C "$repo" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  printf 'Missing teammate checkout: %s\nSet F2G_TEAMMATE_REPO to its existing path.\n' "$repo" >&2
  exit 1
fi

git -C "$repo" fetch --no-tags origin "$ref"
commit="$(git -C "$repo" rev-parse --verify 'FETCH_HEAD^{commit}')"
mkdir -p -- "$export_root"
snapshot="$(mktemp -d "$export_root/${commit:0:12}-XXXXXXXX")"
mkdir -- "$snapshot/source"
git -C "$repo" archive --format=tar "$commit" | tar -xf - -C "$snapshot/source"

printf '%s\n' "$commit" > "$snapshot/commit.txt"
printf '%s\n' "$ref" > "$snapshot/requested-ref.txt"
git -C "$repo" show -s --format=fuller "$commit" > "$snapshot/commit-details.txt"
# Submodule content is not included by git archive; record exact pinned revisions.
git -C "$repo" ls-tree -r "$commit" | awk '$1 == "160000" { print }' > "$snapshot/submodules.txt"

printf 'Exported teammate revision %s\nSaved source for inspection: %s/source\n' "$commit" "$snapshot"
printf 'The F2G checkout, installed environment and working tree were not changed.\n'
