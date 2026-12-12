#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
mkdir -p build
if ! xcodebuild -scheme EDiarizationC -destination 'platform=macOS,arch=arm64' -configuration Release -derivedDataPath build/DerivedData build > build/native-build.log 2>&1; then
    tail -80 build/native-build.log
    exit 1
fi
if ! xcodebuild -scheme ediar-native -destination 'platform=macOS,arch=arm64' -configuration Release -derivedDataPath build/DerivedData build > build/cli-build.log 2>&1; then
    tail -80 build/cli-build.log
    exit 1
fi
