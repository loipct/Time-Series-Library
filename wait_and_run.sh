#!/bin/bash

TARGET_PATTERN="DePatchTST_Traffic_preRevIN.sh"

# === CẤU HÌNH JOB MỚI CẦN CHẠY ===
NEW_SCRIPT="./scripts/final/DePatchTST/Traffic_script/DePatchTST_Traffic_onlyRevINTrend.sh"
NEW_LOG="logs/DePatchTST/traffic/DePatchTST_Traffic_onlyRevINTrend_v2.log"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Đang theo dõi tiến trình: $TARGET_PATTERN (kiểm tra mỗi 10 phút)"

while pgrep -f "$TARGET_PATTERN" > /dev/null; do
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Tiến trình vẫn đang chạy, chờ 10 phút..."
    sleep 600
done

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Tiến trình cũ đã kết thúc!"

mkdir -p "$(dirname "$NEW_LOG")"
echo "[$(date '+%Y-%m-%d %H:%M:%S')] Bắt đầu chạy job mới: $NEW_SCRIPT"
bash "$NEW_SCRIPT" > "$NEW_LOG" 2>&1

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Job mới đã hoàn tất!"
