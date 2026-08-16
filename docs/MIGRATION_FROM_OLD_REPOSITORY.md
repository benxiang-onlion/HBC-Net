# Migration from the old repository

Do not copy the previous repository wholesale into this clean tree. Migrate only artifacts that can be tied to the manuscript configuration.

## Preserve the old repository

Create an immutable archive tag or ZIP before changing the remote. The old history may be useful for provenance even though it should not remain the public default branch.

## Recommended clean migration

1. Create a new local directory from this release candidate.
2. Copy only verified historical artifacts into the designated `artifacts/` locations.
3. Replace `AUTHOR_REQUIRED` fields with checksum-derived values.
4. Change every component-category status to `VERIFIED` only after comparison with the executed decoder.
5. Run tests and both repository checks.
6. Create a new Git history or orphan branch.

## Orphan-branch approach

```bash
git clone <old-remote-url> HBC-Net-clean
cd HBC-Net-clean
git checkout --orphan clean-main
git rm -rf .
# Copy the contents of this clean repository into the directory.
git add .
git commit -m "Rebuild public repository to match the Neurocomputing manuscript"
git branch -M main
git push --force-with-lease origin main
```

Use force-with-lease only after all maintainers agree and the old history is archived. A safer alternative is a new repository named `HBC-Net` and renaming the old one to `HBC-Net-legacy`.

## Files not to migrate blindly

- old default codebooks;
- stale preprocessing commands;
- merge-conflict sections;
- task-specific liver/tooth examples unrelated to this paper;
- checkpoints without a codebook/training manifest;
- evaluation scripts whose comparator or post-processing state is unknown;
- local paths, credentials, logs with patient data, or private server addresses.
