# Fork maintenance

This repository is a fork of the official
[CPlantBox](https://github.com/Plant-Root-Soil-Interactions-Modelling/CPlantBox). It keeps a small
set of changes needed to generate the PhloemPhysGNN datasets (research code: `phloemphysgnn`).

## Branches and remotes

| Name | Meaning |
|---|---|
| `upstream` (remote) | official CPlantBox, read-only, source of updates |
| `origin` (remote) | this fork, where changes are pushed |
| `master` | exact mirror of `upstream/master`; never commit here |
| `phloem-dataset-export` | our changes, kept on top of `master` |
| `develop`, tag `thesis-v1` | code state used for the MSc thesis results |

Check the setup with `git remote -v` and `git branch -vv`.

## Update from the official repository

```bash
cd /home/mmv/workspaces/git/CPlantBox
git fetch upstream
git switch master && git merge --ff-only upstream/master && git push origin master
git switch phloem-dataset-export && git rebase master
git push --force-with-lease origin phloem-dataset-export
```

What each line does:

1. `git fetch upstream` downloads the new commits of the official repository (nothing in your
   files changes yet).
2. On `master`, `merge --ff-only` moves `master` forward to `upstream/master` and fails instead of
   creating a merge commit if `master` has diverged (it should not, since nothing is committed there).
   `git push origin master` updates the fork's `master` on GitHub (the GitHub "Sync fork" button
   does the same).
3. `git rebase master` re-applies our commits on top of the updated `master`. If upstream changed
   the same lines, Git stops on a conflict: fix the files, `git add` them, run
   `git rebase --continue` (or `git rebase --abort` to go back to the previous state).
4. Rebasing rewrites the branch history, so the push must be forced. `--force-with-lease` refuses
   to overwrite the remote branch if it contains commits you have not fetched.

After updating, rebuild CPlantBox before generating data, and record the CPlantBox commit hash
(`git rev-parse HEAD`) with every generated dataset.
