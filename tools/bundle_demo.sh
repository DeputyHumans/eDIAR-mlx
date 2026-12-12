#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
mkdir -p build
xcodebuild -scheme EDiarizationDemo -destination 'platform=macOS,arch=arm64' -configuration Release -derivedDataPath build/DerivedData build > build/demo-build.log 2>&1
app=build/EDiarizationDemo.app
products=build/DerivedData/Build/Products/Release
mkdir -p "$app/Contents/MacOS" "$app/Contents/Resources"
cp "$products/EDiarizationDemo" "$app/Contents/MacOS/"
cp examples/NativeDemo/Info.plist "$app/Contents/Info.plist"
cp -R "$products/mlx-swift_Cmlx.bundle" "$app/Contents/Resources/"
if [ "${1:-}" = "--with-models" ]; then
    mkdir -p "$app/Contents/Resources/Models"
    cp models/*.safetensors models/manifest.json models/NOTICE.txt "$app/Contents/Resources/Models/"
fi
if [ -n "${EDIAR_SMOKE_AUDIO:-}" ]; then cp "$EDIAR_SMOKE_AUDIO" "$app/Contents/Resources/smoke.wav"; fi
codesign --force --sign - --entitlements examples/NativeDemo/Entitlements.plist "$app"
printf '%s\n' "$app"
