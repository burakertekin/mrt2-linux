#!/usr/bin/env bash
# Install our Linux Vite build configs into the upstream magenta-realtime checkout.
#
# Our app lives in THIS repo; the reference React UIs (Collider, Jam) live in
# Google's magenta-realtime repo, which we don't track. These two configs are the
# only files we add to that tree (see README "UI build"). They're version-
# controlled here under ui/ and copied into place before building, so nothing we
# authored lives only inside the upstream clone.
#
# Override the checkout location with MAGENTA_RT=/path/to/magenta-realtime.
set -euo pipefail

MAGENTA_RT="${MAGENTA_RT:-$HOME/repos/magenta-realtime}"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [[ ! -d "$MAGENTA_RT/examples" ]]; then
  echo "magenta-realtime not found at: $MAGENTA_RT" >&2
  echo "Set MAGENTA_RT=/path/to/magenta-realtime and re-run." >&2
  exit 1
fi

cp "$here/ui/collider/vite.linux.config.ts" "$MAGENTA_RT/examples/collider/ui/config/vite.linux.config.ts"
cp "$here/ui/jam/vite.linux.config.ts"      "$MAGENTA_RT/examples/jam/ui/config/vite.linux.config.ts"
cp "$here/ui/mrt2/vite.linux.config.ts"     "$MAGENTA_RT/examples/mrt2/react_ui/config/vite.linux.config.ts"
echo "Installed Linux Vite configs into $MAGENTA_RT/examples/{collider/ui,jam/ui,mrt2/react_ui}/config/"
