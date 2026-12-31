#!/usr/bin/env bash
set -euo pipefail

APK=$1
PACKAGE=pl.bombifikator
RESULTS=first-start

mkdir -p "$RESULTS"
adb install -r "$APK"
adb logcat -c
adb shell am start -W -n "$PACKAGE/.MainActivity"
sleep 25
adb exec-out screencap -p > "$RESULTS/start.png"
adb shell input keyevent KEYCODE_BACK
sleep 3
adb shell am start -W -n "$PACKAGE/.MainActivity"
sleep 8
adb exec-out screencap -p > "$RESULTS/second-start.png"
adb logcat -d > "$RESULTS/logcat.txt"
adb shell pidof "$PACKAGE"
! grep -q "FATAL EXCEPTION" "$RESULTS/logcat.txt"
