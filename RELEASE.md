Release checklist and GitHub publish steps

1. Update version in README and any metadata (e.g. package files)
2. Ensure `advanced_results/` contains the artifacts you want to publish (plots, CSV, tex)
3. Commit all changes

Commands to push and create a GitHub release (replace <remote> and <tag>):

```bash
git add .
git commit -m "Release: v1.0.0"
git tag -a v1.0.0 -m "v1.0.0"
git push origin main --tags
# Create a GitHub release from tag via web UI or with hub/gh (example with gh):
# gh release create v1.0.0 --title "v1.0.0" --notes "First public release with walk-forward CV results"
```
