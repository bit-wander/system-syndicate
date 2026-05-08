#!/bin/bash

# zip_repo.sh
# This script creates a clean zip archive of the repository, exactly
# respecting the .gitignore rules (so it excludes .venv, etc.) while
# still including your uncommitted work.

OUTPUT_ZIP="task_6_submission.zip"

echo "Creating clean zip archive: $OUTPUT_ZIP..."

# Remove old zip if it exists
if [ -f "$OUTPUT_ZIP" ]; then
    rm "$OUTPUT_ZIP"
fi

# git ls-files lists all tracked files (--cached) and untracked files (--others)
# while strictly excluding anything in .gitignore (--exclude-standard)
git ls-files --others --exclude-standard --cached | zip -@ "$OUTPUT_ZIP"

echo "Done! Your clean repository is saved as: $OUTPUT_ZIP"
