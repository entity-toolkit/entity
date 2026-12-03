#!/usr/bin/env bash
#
# Create a release-candidate branch for a new version off the latest master.
#
#   usage: scripts/new_rc_branch.sh [-y] [-r REMOTE] X.Y.Z
#
# The script:
#   1. fetches REMOTE (default: origin) with tags;
#   2. creates an empty "start X.Y.Z development" commit on top of REMOTE/master
#      (without touching the current checkout);
#   3. creates the branch `X.Y.Zrc` and the annotated tag `vX.Y.Z-dev` on it;
#   4. after confirmation (skip with -y), pushes both to REMOTE.
#
# With the tag in place, `git describe --tags --first-parent` on the branch
# reports `vX.Y.Z-dev-N-g<hash>`, which is what CMake uses as the version.
# The empty commit keeps the -dev tag off the commit already tagged on master.

set -euo pipefail

usage() {
  sed -n '3,6p' "$0" | sed 's/^# \{0,1\}//'
  exit "${1:-1}"
}

die() {
  echo "error: $*" >&2
  exit 1
}

remote="origin"
assume_yes=false
while getopts ":yr:h" opt; do
  case "${opt}" in
    y) assume_yes=true ;;
    r) remote="${OPTARG}" ;;
    h) usage 0 ;;
    *) usage ;;
  esac
done
shift $((OPTIND - 1))
[[ $# -eq 1 ]] || usage

version="${1#v}"
[[ "${version}" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] ||
  die "version must look like X.Y.Z (got '$1')"

branch="${version}rc"
tag="v${version}-dev"
base="${remote}/master"

git rev-parse --git-dir >/dev/null 2>&1 || die "not inside a git repository"
git remote get-url "${remote}" >/dev/null 2>&1 || die "no remote '${remote}'"

echo "Fetching ${remote} ..."
git fetch --quiet --tags "${remote}"

git rev-parse --verify --quiet "${base}^{commit}" >/dev/null ||
  die "${base} does not exist"

# refuse to clobber anything that already exists, locally or on the remote
git rev-parse --verify --quiet "refs/heads/${branch}" >/dev/null &&
  die "local branch '${branch}' already exists"
git rev-parse --verify --quiet "refs/tags/${tag}" >/dev/null &&
  die "tag '${tag}' already exists"
[[ -z "$(git ls-remote --heads "${remote}" "refs/heads/${branch}")" ]] ||
  die "branch '${branch}' already exists on ${remote}"
[[ -z "$(git ls-remote --tags "${remote}" "refs/tags/${tag}")" ]] ||
  die "tag '${tag}' already exists on ${remote}"

# the new version must be newer than the latest release on master
latest="$(git describe --tags --first-parent --abbrev=0 --match 'v[0-9]*' \
  "${base}" 2>/dev/null || true)"
latest_num="$(sed -E 's/^v([0-9]+\.[0-9]+\.[0-9]+).*/\1/' <<<"${latest}")"
if [[ -n "${latest_num}" ]]; then
  newest="$(printf '%s\n%s\n' "${latest_num}" "${version}" | sort -V | tail -1)"
  if [[ "${version}" == "${latest_num}" || "${newest}" != "${version}" ]]; then
    die "${version} is not newer than the latest release on master (${latest})"
  fi
fi

base_sha="$(git rev-parse "${base}")"
commit="$(git commit-tree "${base}^{tree}" -p "${base_sha}" \
  -m "start ${version} development")"
git branch "${branch}" "${commit}"
git tag -a "${tag}" -m "start of ${version} development" "${commit}"

cat <<EOF

Created (locally):
  branch  ${branch}  ->  $(git log --oneline -1 "${commit}")
  tag     ${tag}
  base    ${base} ($(git log --oneline -1 "${base_sha}"))
  latest release on master: ${latest:-none}

EOF

if ! ${assume_yes}; then
  read -r -p "Push branch '${branch}' and tag '${tag}' to ${remote}? [y/N] " reply
  if [[ ! "${reply}" =~ ^[Yy]$ ]]; then
    echo "Not pushed. To push later:"
    echo "  git push -u ${remote} ${branch} ${tag}"
    echo "To undo:"
    echo "  git branch -D ${branch} && git tag -d ${tag}"
    exit 0
  fi
fi

git push --set-upstream "${remote}" "refs/heads/${branch}" "refs/tags/${tag}"

echo
echo "Done. Check it out with:  git switch ${branch}"
echo "or in a separate folder:  git worktree add ../entity-${branch} ${branch}"
