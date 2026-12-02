# Báo cáo Day 18

Giữ đúng bốn mục dưới đây. Mỗi mục cần ít nhất 80 ký tự văn xuôi. Bảng, tiêu đề và dòng gợi ý không được tính. Thay các dấu `…` ở chỗ cần điền.

Mã số: 04059
Link fork GitHub: https://github.com/v1nhleee/K5-L2L3-Lab-Day18-LeQuangVinh-04059-DomainGap-Augmentation
Nơi train và thiết bị (CPU/GPU): GPU local

## 1. Rà soát nhãn và chuẩn bị dữ liệu
- Kích thước ảnh chuẩn: `480x300` px; áp dụng quy tắc lọc vật thể nhỏ dưới ngưỡng xấp xỉ `12x12` px.
- Đã rà soát và xuất nhãn cho tập kiểm thử `test_real` (24 ảnh) và tập huấn luyện thật `real_train` (30 ảnh) bằng `python scripts/lab.py labels`.
- Quá trình rà nhãn tập trung kiểm tra các vật thể (`car`, `person`) ở xa, bị che khuất một phần hoặc nằm gần mép khung hình để đảm bảo bounding box ôm đúng chủ thể và loại bỏ các nhãn nhiễu/quá nhỏ.

## 2. Baseline và Domain Gap
- **`real_only` (`30+0+0`, 400 bước, `imgsz=480`, `freeze=10`):** AP50 thật = `51.7` (`car` = `65.2`, `person` = `38.2`), Recall = `59.1`, Precision = `72.3`, AP50 synth = `83.4`.
- **`synth_only` (`0+448+0`, 400 bước, `imgsz=480`, `freeze=10`):** AP50 thật = `34.3` (`car` = `45.3`, `person` = `23.4`), Recall = `29.2`, Precision = `88.9`, AP50 synth = `99.8`.
- **Domain gap (AP50):** `99.8 - 34.3 = 65.5` điểm. Khi chỉ huấn luyện trên `synth_only`, AP50 trên 24 ảnh thật giảm `17.4` điểm so với `real_only` (`34.3` so với `51.7`), đặc biệt ở lớp `person` (`23.4` so với `38.2`) và Recall (`29.2` so với `59.1`).
- **Phân tích lỗi bỏ sót (`synth_only_misses.jpg` và `real_only_misses.jpg`):** Mô hình bỏ sót (khung đỏ) chủ yếu các xe và người đi bộ kích thước nhỏ ở xa, các đối tượng bị che khuất một phần hoặc đứng gần nhau (như nhóm người đi bộ qua đường ở khung dưới phải hoặc dải xe đỗ/xa ở nền), trong khi các vật thể lớn, rõ nét hơn ở làn gần được nhận diện tốt (khung xanh).

## 3. Các thử nghiệm trộn dữ liệu và Augmentation
- **Bảng so sánh tổng hợp (`python scripts/lab.py compare`):**

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| real_only | 30+0+0 | 400 | 480 | 10 | 51.7 | 65.2 | 38.2 | 59.1 | 72.3 | 83.4 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 34.3 | 45.3 | 23.4 | 29.2 | 88.9 | 99.8 |
| thu3 | 30+100+0 | 400 | 480 | 10 | 58.2 | 68.4 | 47.9 | 53.3 | 77.7 | 99.8 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 54.5 | 66.2 | 42.7 | 57.7 | 74.5 | 99.8 |
| thu4 | 30+100+100 | 400 | 480 | 10 | 52.5 | 63.6 | 41.4 | 54.7 | 71.4 | 99.8 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 51.9 | 64.1 | 39.7 | 51.8 | 72.4 | 99.8 |

- **`thu1` (`30+200+0`):**
  - Giả thuyết (`note`): *"Thêm 200 ảnh mô phỏng để xem AP50 trên ảnh thật có tăng không."*
  - Kết quả: AP50 thật = `51.9` (`car` = `64.1`, `person` = `39.7`), Recall = `51.8`, Precision = `72.4`, AP50 synth = `99.8`.
  - Nhận xét: AP50 thật tăng nhẹ `+0.2` điểm so với `real_only` (`51.7`), nhưng Recall giảm từ `59.1` xuống `51.8` do trộn 200 ảnh mô phỏng chiếm tỷ trọng lớn hơn so với 30 ảnh thật.

- **`thu2` (`30+100+0`):**
  - Giả thuyết (`note`): *"Thêm 100 ảnh mô phỏng để xem AP50 trên ảnh thật có tăng không."*
  - Kết quả: AP50 thật = `54.5` (`car` = `66.2`, `person` = `42.7`), Recall = `57.7`, Precision = `74.5`, AP50 synth = `99.8`.
  - Nhận xét: Giảm số lượng ảnh mô phỏng từ `200` xuống `100` giúp cân bằng dữ liệu tốt hơn, nâng AP50 thật lên `54.5` (`+2.8` điểm so với `real_only` và `+2.6` điểm so với `thu1`), cải thiện cả `car` (`66.2`) lẫn `person` (`42.7`).

- **`thu3` (`30+100+0`, `augment.fliplr = 0.5`):**
  - Giả thuyết (`note`): *"Them augment fliplr tren nen thu2 de do rieng tac dong cua lat ngang."*
  - Kết quả: AP50 thật = `58.2` (`car` = `68.4`, `person` = `47.9`), Recall = `53.3`, Precision = `77.7`, AP50 synth = `99.8`.
  - Nhận xét: Bật `fliplr: 0.5` trên nền `thu2` cho kết quả cao nhất trên tập đánh giá thật (`58.2`, tăng `+3.7` điểm so với `thu2` và `+6.5` điểm so với `real_only`), tăng cả `car` (`68.4`), `person` (`47.9`) và Precision (`77.7`).

- **`thu4` (`30+100+100`, `offline: {"copies": 1, "apply_to": "synth", "style": "fda"}`):**
  - Giả thuyết (`note`): *"Dung offline style transfer FDA de muon mau anh that cho tap synth nham giam domain gap."*
  - Kết quả: AP50 thật = `52.5` (`car` = `63.6`, `person` = `41.4`), Recall = `54.7`, Precision = `71.4`, AP50 synth = `99.8`.
  - Nhận xét: Thêm 100 bản sao `synth` biến đổi màu theo FDA nâng AP50 thật lên `52.5` (cao hơn `real_only` `51.7` và `thu1` `51.9`), nhưng thấp hơn `thu2` (`54.5`) và `thu3` (`58.2`), do ảnh biến đổi FDA xuất hiện vùng sáng/màu loang làm giảm độ nét cục bộ trên một số mẫu.

## 4. Kiểm tra trực quan và kết luận
- **Kiểm tra batch và ảnh biến đổi (`*_batch.jpg`, `thu4_augmented.jpg`, `*_misses.jpg`):**
  - Trên `real_only_batch.jpg`, `synth_only_batch.jpg`, `thu1_batch.jpg`, `thu2_batch.jpg` và `thu3_batch_2.jpg`, các bounding box `0` (`person`) và `1` (`car`) nhìn chung bám đúng đối tượng và lật ngang khớp với khung hình ở `thu3_batch_2.jpg`.
  - Trên `thu4_augmented.jpg` và `thu4_batch.jpg`, các ảnh sau biến đổi FDA (`*_c1.jpg`) có sự thay đổi rõ rệt về tông màu và độ sáng so với ảnh gốc bên trái, nhưng một số khung có vùng loang sáng mạnh.
  - Trên các ảnh `*_misses.jpg`, các lỗi bỏ sót vẫn chủ yếu rơi vào vật thể nhỏ ở xa, vùng tối/bóng râm hoặc vật thể bị che khuất một phần.
- **Kết luận:** Domain gap giữa `synth_only` (`99.8` AP50 synth) và `real_only` (`34.3` AP50 thật trên `synth_only`) là yếu tố chính khiến mô hình train thuần mô phỏng kém hiệu quả trên ảnh thật. Việc trộn lượng ảnh mô phỏng vừa phải (`100` ảnh ở `thu2`) kết hợp lật ngang `fliplr: 0.5` (`thu3`) mang lại hiệu quả tốt nhất (`58.2` AP50 thật).
