#!/bin/bash
set -euo pipefail

find . -type f -name '*.py' -print0 | while IFS= read -r -d '' file; do
  if ! grep -q 'Copyright' -- "$file"; then
    tmp=$(mktemp "$file.XXXXXX")
    cat license.header "$file" > "$tmp"
    chmod --reference="$file" "$tmp"
    mv -- "$tmp" "$file"
  fi
done
