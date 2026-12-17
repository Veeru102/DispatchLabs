#!/usr/bin/env bash
# Fetch RoutingKit, the external baseline the routing benchmark compares against, at a
# pinned commit, into .deps/ (ignored by git). Then build the native package with it:
#
#   DISPATCH_ROUTINGKIT_DIR=$PWD/.deps/RoutingKit pip install --no-build-isolation ./native
#
# RoutingKit is BSD-2-Clause licensed; only its contraction hierarchy sources are compiled,
# with the same flags as ours.
set -euo pipefail
COMMIT=c4a4e26f7844e56394864b11e443f3d6e296ae87
DEST=.deps/RoutingKit
if [ ! -d "$DEST/.git" ]; then
  git clone --quiet https://github.com/RoutingKit/RoutingKit.git "$DEST"
fi
git -C "$DEST" fetch --quiet origin
git -C "$DEST" checkout --quiet "$COMMIT"
echo "RoutingKit at $(git -C "$DEST" rev-parse --short HEAD) in $DEST"
