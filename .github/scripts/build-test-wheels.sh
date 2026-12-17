#!/usr/bin/env bash
set -euo pipefail

python_versions=(3.11 3.14t 3.15t)
if [[ "$RUST_TARGET" == armv7-unknown-linux-gnueabihf ]]; then
  python_versions=(3.11)
fi

for version in "${python_versions[@]}"; do
  echo "::group::Build and test the Python $version wheel"
  case "$version" in
    3.11) container_tag=cp311-cp311; wheel_tag=cp311-abi3 ;;
    3.14t) container_tag=cp314-cp314t; wheel_tag=cp314-cp314t ;;
    3.15t) container_tag=cp315-cp315t; wheel_tag=cp315-abi3.abi3t ;;
  esac
  python="$version"
  if [[ -n "${BUILD_CONTAINER:-}" ]]; then
    python="/opt/python/$container_tag/bin/python"
  fi

  uv sync --locked --only-dev --python "$python"
  interpreter=$(uv run --no-sync --python "$python" python -c 'import sys; sys.stdout.write(sys.executable)')
  (
    cd release-source
    uv tool run --from maturin==1.16.0 --python "$python" maturin build \
      --release --locked --target "$RUST_TARGET" --compatibility "$WHEEL_COMPATIBILITY" \
      -i "$interpreter" --out "wheelhouse/$version"
  )

  wheel=(release-source/wheelhouse/"$version"/opencct-*-"$wheel_tag"-*.whl)
  uv pip install --python "$interpreter" --no-deps "${wheel[@]}"
  uv run --no-sync --python "$python" python -I -m pytest -p no:cacheprovider
  mv "${wheel[@]}" release-source/wheelhouse/
  echo '::endgroup::'
done
