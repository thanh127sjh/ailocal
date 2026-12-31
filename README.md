# SKP Local AI — Android Local Automation & Imitation Learning for Soul Knight Prequel (VN)

Hệ thống AI chạy **100% cục bộ trên Android (không Root, không cần PC)** cho **Soul Knight Prequel (`com.chillyroom.skp.vn`)**, tối ưu cho **Redmi K30 Pro Zoom Edition (Snapdragon 865 / Adreno 650 / 8 GB RAM / Android 12 MIUI)**.

> **Lưu ý an toàn (ToS):** Giải pháp chỉ đọc màn hình và giả lập cảm ứng (phi xâm lấn, không sửa APK hay bộ nhớ game). Tuy nhiên mọi hình thức tự động hóa game online đều có rủi ro tài khoản — chỉ thử nghiệm trên tài khoản phụ.

## Kiến trúc & Phân hệ
- **`android-app/`**: App Android Kotlin (`v0.2.0`) + Shizuku `UserService` đa điểm thật (`IInputManager.injectInputEvent`) + đọc trực tiếp `/dev/input/event4` (`fts_ts`) & phím cứng (`event1`/`event5`) + `MediaProjection` (`480x216`) + **LiteRT 2.5.0 GPU (`CompiledModel`)** + **OpenCV 4.12.0** với **Online Per-Map SLAM (`OnlineMapLearner` + `MinimapNavigator`)** tự học bản đồ mới mỗi lần render & dẫn đường BFS theo hành lang, **`EnemyDetector`** tách biệt quái/Boss/vùng che Overlay, **`CombatTacticsEngine`** hợp nhất LiteRT GPU + xoay vòng Skill 1–4/Attack/Dash, và **Overnight Watchdog** (giảm sáng AMOLED phần cứng, hạ FPS theo nhiệt độ, tự mở lại khi crash/rớt mạng).
- **`colab-training/`**: Script & Notebook TensorFlow/Keras huấn luyện Imitation Learning (`4 frames + 9 aux_state -> 17 hướng joystick + 7 nút`) + xuất thẳng `combat_policy.tflite` (FP16) cho GPU Adreno 650.
- **`configs/`**: Cấu hình tọa độ chuẩn hóa (`0..1`), dải màu HSV, vùng cấm tiêu Ngọc và ngưỡng nhiệt độ — sao chép ra `/storage/emulated/0/Documents/SKP_AI/configs/layout_config.json` để chỉnh nóng không cần build lại APK.
- **`tools/`**: Bộ kiểm chứng phần cứng, kiểm thử toán học tọa độ `fts_ts` và công cụ vẽ lại (replay overlay) kiểm tra dataset ngay trên điện thoại bằng Python 3.
- **`.github/workflows/build-apk.yml`**: Tự động chạy JUnit tests và biên dịch `app-debug.apk` (`arm64-v8a`) trên GitHub Actions.

## Quy trình Build & Vận hành Không cần PC
1. **Kiểm thử cục bộ trên điện thoại:**
   ```bash
   python tools/verify_pipeline.py --unit-tests
   ```
2. **Build APK trên GitHub Actions:** Push repo lên GitHub → vào tab **Actions** → tải artifact `skp-local-ai-debug-apk` → cài đặt (`rish -c "pm install -r /storage/emulated/0/Download/app-debug.apk"`).
3. **Thu dữ liệu & Huấn luyện trên Google Colab:** Bấm `REC` trên Overlay để ghi 30–60 phút chơi thật (1 build, 1–3 map) → upload file `.zip` từ `/storage/emulated/0/Documents/SKP_AI/datasets/` lên Google Drive → chạy `colab-training/train_skp_il.ipynb` → tải `combat_policy.tflite` thả vào `/storage/emulated/0/Documents/SKP_AI/models/` và bấm **Reload** trên Overlay.
