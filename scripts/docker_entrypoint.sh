#!/bin/sh
# Install the locally built nvdiffrast wheel (see scripts/build_nvdiffrast.sh) if present.
if ! python -c "import nvdiffrast.torch" 2>/dev/null; then
  WHL=$(ls /models/cache/wheels/nvdiffrast-*.whl 2>/dev/null | head -1)
  if [ -n "$WHL" ]; then
    pip install --no-deps --quiet "$WHL" || echo "nvdiffrast wheel install failed; continuing without it"
  else
    echo "nvdiffrast wheel not found; run scripts/build_nvdiffrast.sh inside the container to enable it"
  fi
fi
exec "$@"
