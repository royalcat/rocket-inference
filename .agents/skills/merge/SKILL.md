---
name: merge
description: >-
  Merge a completed change into the rocket-inference repository's main branch:
  inspect the worktree, integrate the change, run the repository's CI and
  documented aarch64 checks on the final tree, push main, and verify the pushed
  commit's GitHub Actions runs. Use only when the user has explicitly requested
  merging or landing the change; never for review, preparation, checking whether
  a change passes, or skill installation.
disable-model-invocation: true
metadata:
  delta-action: land
---

# Merge a change into rocket-inference

This skill performs an explicitly requested merge into `main` for the
`rocket-inference` repository. The request to merge is the authorization to
land the change. Do not ask whether to merge, and do not ask for the same
permission again. Stop only for a genuine blocker listed below.

## Repository facts to re-check

At installation time (2026-12-10):

- `origin` is `https://github.com/royalcat/rocket-inference`; the default branch
  is `main`.
- `main` has no branch protection and no rulesets; changes land by direct push.
  Recent history mixes direct commits with occasional `--no-ff` feature-branch
  merges.
- There is no `CONTRIBUTING` file, CLA, commit-signing requirement, changelog,
  or PR template, and no required review.
- `.github/workflows/ci.yml` runs fmt, clippy and tests on pushes to `main` and
  on pull requests. `.github/workflows/build-images.yml` builds and publishes
  the two container images on pushes to `main`.
- The authenticated `gh` CLI is available; use it for GitHub operations.

Re-check the destination before pushing (Step 5). If protection, rulesets or
repository settings now require a pull request, reviews or status checks, use
the pull-request path instead of a direct push. Do not use `--admin` to bypass
a requirement.

## Step 1: Inspect the worktree

Run from the repository root:

```sh
git rev-parse --show-toplevel
git remote get-url origin
git fetch origin --prune
git status --short --branch
git branch --show-current
git log --oneline --decorate --graph origin/main..HEAD
git diff --stat origin/main...HEAD
git diff --stat
```

Confirm the top level is the `rocket-inference` checkout (the root `Cargo.toml`
names the package `rocket-inference`). If it is a different repository, stop.

Identify the change:

- Commits in `origin/main..HEAD` are the committed change.
- Uncommitted tracked or untracked changes are the uncommitted part.
- If both are empty, stop: there is nothing to merge.

If `HEAD` is detached, create a temporary branch at `HEAD` before committing
or switching:

```sh
git switch -c "merge/$(date -u +%Y%m%d-%H%M%S)"
```

If `HEAD` is not `main`, record the branch name for the merge. Do not rename or
delete a branch you did not create.

## Step 2: Protect unrelated work

Before staging anything:

- Inspect every changed path. If a change is clearly unrelated to the requested
  merge (a different feature, generated build output, model weights, editor
  state), stop and report it. Do not commit it.
- Never stage `.env` files, tokens, private keys, credentials, or files that
  look like them. If one appears, stop.
- Do not add build outputs (`target/`), model checkpoints, or files larger than
  roughly 10 MB unless they are clearly intended test fixtures already covered
  by the repository's conventions.
- Do not discard, stash and forget, or overwrite uncommitted work.

The worktree belongs to the requested change, so changes that are part of that
change are in scope. When in doubt about a file's relationship to the change,
stop rather than guessing.

## Step 3: Prepare the final tree

Choose the case that matches the worktree.

### A. The change is committed on a non-main branch

If local `main` does not exist, create it from the remote first:

```sh
git switch -c main --track origin/main
```

Then integrate the change:

```sh
git switch main
git merge --ff-only origin/main
git merge --no-ff <change-branch> -m "Merge branch '<change-branch>': <summary>"
```

If `git merge --ff-only origin/main` fails because local `main` already has the
change's commits, do not force anything. Use `git merge origin/main` to bring
the remote tip in with a merge commit, then continue. If local `main` contains
unrelated commits, stop.

### B. The change is uncommitted

If `HEAD` is `main`, create a temporary branch before committing; if `HEAD` is
already a feature branch, commit on that branch. Then:

```sh
git switch -c "merge/$(date -u +%Y%m%d-%H%M%S)"   # only when HEAD is main
git add <paths>                                    # after the Step 2 review
git commit -m "<area>: <imperative summary>" \
  -m "<what changed and which checks were run>"
git switch main
git merge --ff-only origin/main
git merge --no-ff <change-branch> -m "Merge branch '<change-branch>': <summary>"
```

`<change-branch>` is the branch you committed on: the temporary branch when
HEAD was `main`, otherwise the existing feature branch. Use `git add -A` only
after confirming every path belongs to the change. Never commit ignored or
generated files.

### C. The change is committed on local `main`

If `origin/main` is an ancestor of `main`, no merge commit is needed. If
`main` is behind `origin/main`, fast-forward it:

```sh
git merge --ff-only origin/main
```

If `origin/main` has moved and the histories diverged, bring it in without
rewriting history:

```sh
git merge origin/main
```

Do not rebase `main` and do not force-push.

### Commit messages

Preserve existing commits and their messages. For a new commit, follow the
repository's style: `area: imperative summary` in the subject (lowercase area,
no trailing period), then a body describing the change and the verification
that was run. For a merge commit, use the existing form:

```text
Merge branch '<branch>': <short summary>
```

Examples from this repository: `clef: read the joint head from its BF16
mapping`, `docs: close out the extension fold refactor`.

## Step 4: Verify the final tree

Verification must run on the exact tree that will be pushed, after all merges
and conflict resolution. Do not verify a pre-merge branch and push a different
tree.

### Required host CI suite

These are the exact commands from `.github/workflows/ci.yml` (the `test` job):

```sh
cargo fmt --all -- --check
cargo clippy -p rocket-npu --all-targets -- -D warnings
cargo clippy -p rocket-inference --no-default-features --features npu -- -D warnings
cargo test -p rocket-npu
cargo test -p rocket-inference --no-default-features --features npu
cargo clippy -p rocket-inference --no-default-features -- -D warnings
cargo test -p rocket-inference --no-default-features
```

Source: `.github/workflows/ci.yml` lines 30-43.

Every command must succeed. If any fails, stop before touching `main` on the
remote. Report the failing command and the relevant output.

### Documented aarch64 checks

`AGENTS.md` requires clippy to be clean on both targets. For a diff that
touches Rust code, `Cargo.toml`, `.cargo/config.toml`, or the NPU driver, run:

```sh
cargo clippy -p rocket-npu --all-targets --target aarch64-unknown-linux-gnu -- -D warnings
cargo clippy -p rocket-inference --no-default-features --features npu --all-targets \
    --target aarch64-unknown-linux-gnu -- -D warnings
```

Source: `AGENTS.md` lines 3512-3518. For a docs-only change the host CI suite is
the gate. If the aarch64 target or linker is missing, stop and report the check
as unverified; do not silently skip it.

### Documentation rule

`AGENTS.md` (lines 30-36) and `docs/AGENTS.md` require documentation to stay in
sync: the root `README.md` carries the headline numbers, `docs/recipes/` stays
short and human, and flags, env knobs, measurements and design notes belong in
the aligned `AGENTS.md` or `docs/experiments/`.

If the diff changes a CLI flag, default, env knob, preset, measured number,
headline speed, model behavior or public API, confirm the matching README,
AGENTS or docs update is present in the diff. If it is missing, stop and report
which documentation is required. Do not invent measurements.

### Not part of this gate

Do not SSH to the board, run board self-tests, or invoke the C oracle
(`crates/rocket-npu/tools/c-oracle/parity.py`) as part of the merge. Those
checks need the board or a built C oracle and are not part of CI. Do not claim
them. If the change's own commits record board results, leave them in the commit
body; do not re-run or embellish them here.

Do not make a local `docker build` a prerequisite. The post-push `build images`
workflow is the image check.

## Step 5: Re-check the destination

Before pushing, check the current GitHub settings:

```sh
gh api repos/royalcat/rocket-inference \
  --jq '{default: .default_branch, merge: .allow_merge_commit, squash: .allow_squash_merge, rebase: .allow_rebase_merge}'
gh api repos/royalcat/rocket-inference/rulesets
gh api repos/royalcat/rocket-inference/branches/main/protection
```

A 404 from the protection endpoint means `main` is not branch-protected. If
protection or a ruleset now requires pull requests, reviews or status checks,
use the pull-request path below instead of pushing `main` directly. Do not use
`--admin`.

## Step 6: Land

Confirm the worktree is clean (`git status --short` shows nothing except
ignored files) and the final commit is the one you verified. Then:

```sh
git push origin main
```

If the push is rejected because `origin/main` moved:

```sh
git fetch origin
git merge origin/main
# If this conflicts, stop and report; do not resolve it automatically.
# Re-run the entire Step 4 verification on the merged tree.
git push origin main
```

Do not force-push, do not rewrite shared history, and do not push tags. Do not
push or delete unrelated remote branches (for example
`origin/decision-vllm-sr-d3` and `origin/rust-rocket` are not yours to clean
up).

If a conflict occurs during any merge, stop immediately. Record the conflicting
paths, abort the in-progress merge so the worktree is not left half-merged
(`git merge --abort`), and report the conflict and the two sides. Do not resolve
it automatically.

### Pull-request fallback

Use this only when `main` is protected or a ruleset requires a pull request:

```sh
git push -u origin <change-branch>
gh pr create --base main --head <change-branch> \
  --title "<area>: <summary>" \
  --body "<what changed and the verification run>"
gh pr checks <number> --watch
gh pr view <number> --json reviewDecision,mergeStateStatus,statusCheckRollup
```

Wait until every required check has completed successfully. If a review is
required, stop and report it; do not approve your own change or bypass the
requirement. Merge with the strategy the repository allows:

```sh
gh pr merge <number> --merge --delete-branch
```

Use `--merge` when merge commits are allowed; otherwise use `--squash` or
`--rebase`, whichever the repository permits. Do not use `--admin`. Then update
the local branch and re-verify the final tree:

```sh
git switch main
git pull --ff-only origin main
```

## Step 7: Confirm the landing

```sh
git fetch origin
git rev-parse HEAD
git rev-parse origin/main
git status --short --branch
gh run list --commit "$(git rev-parse HEAD)" --limit 10 \
  --json databaseId,workflowName,status,conclusion,url
```

`HEAD` and `origin/main` must be the same commit, and the worktree must be
clean. Wait for the pushed commit's `ci` run to pass:

```sh
gh run watch <ci-run-id> --exit-status --interval 10
```

Then wait for the `build images` run for the same commit:

```sh
gh run watch <build-images-run-id> --exit-status --interval 10
```

If a run has not appeared yet, re-list after a short wait. If no run appears,
report the check as unverifiable rather than successful.

Success requires both workflows to complete successfully. If either fails, the
landing is not successful: report the commit SHA, the failing workflow, the run
URL and that the commit is already on `main`. Do not force-push, rewrite
history, or auto-revert without the user's decision.

If you created the temporary branch in Step 1 or Step 3B and it is fully
merged, delete it with `git branch -d <branch>`; never delete a branch you did
not create.

## Completion report

Report:

- the commit SHA (or merge commit SHA) now on `origin/main`;
- the branch or temporary branch used, and whether it was deleted;
- the exact local verification commands that ran and their result;
- the `ci` and `build images` run URLs and conclusions;
- any check that was not run and why (for example board-only gates);
- any blocker that stopped the merge.

Do not claim a merge succeeded if the push did not happen, a required check is
still pending, or a required check failed.
