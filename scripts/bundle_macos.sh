#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
APP_DIR="$ROOT/dist/Helio.app"

echo "Building Helio release binary..."
cargo build --release --manifest-path "$ROOT/Cargo.toml"

if [ ! -f "$ROOT/assets/helio-vision" ] || [ "$ROOT/swift/helio_vision.swift" -nt "$ROOT/assets/helio-vision" ]; then
  echo "Compiling native Apple Vision OCR & in-place image renderer..."
  swiftc -O "$ROOT/swift/helio_vision.swift" -o "$ROOT/assets/helio-vision"
fi

rm -rf "$APP_DIR"
mkdir -p "$APP_DIR/Contents/MacOS" "$APP_DIR/Contents/Resources"

cp "$ROOT/target/release/helio" "$APP_DIR/Contents/MacOS/helio"
cp "$ROOT/assets/helio-vision" "$APP_DIR/Contents/MacOS/helio-vision"
cp "$ROOT/assets/AppIcon.icns" "$APP_DIR/Contents/Resources/AppIcon.icns"

cat > "$APP_DIR/Contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleName</key>
    <string>Helio</string>
    <key>CFBundleDisplayName</key>
    <string>Helio</string>
    <key>CFBundleIdentifier</key>
    <string>io.sunflower.helio</string>
    <key>CFBundleVersion</key>
    <string>0.1.0</string>
    <key>CFBundleShortVersionString</key>
    <string>0.1.0</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleExecutable</key>
    <string>helio</string>
    <key>CFBundleIconFile</key>
    <string>AppIcon</string>
    <key>LSMinimumSystemVersion</key>
    <string>13.0</string>
    <key>LSUIElement</key>
    <true/>
    <key>NSHighResolutionCapable</key>
    <true/>
</dict>
</plist>
PLIST

# Use HELIO_SIGN_IDENTITY (e.g. "Developer ID Application: ...") when provided; otherwise ad-hoc sign.
SIGN_ID="${HELIO_SIGN_IDENTITY:--}"
codesign --force --sign "$SIGN_ID" --identifier "io.sunflower.helio.vision" "$APP_DIR/Contents/MacOS/helio-vision" >/dev/null 2>&1 || true
codesign --force --sign "$SIGN_ID" "$APP_DIR" >/dev/null 2>&1 || true
echo "Packaged: $APP_DIR"
ls -lh "$APP_DIR/Contents/MacOS/helio" "$APP_DIR/Contents/Resources/AppIcon.icns"
