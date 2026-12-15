# Hệ thống quét tài liệu tự động bằng thị giác máy tính cổ điển

**Học phần:** CO3057 — Xử lý ảnh số và Thị giác máy tính, Trường Đại học Bách khoa — ĐHQG-HCM  
**Loại công trình:** Bài tập lớn cá nhân  
**Phạm vi:** Phát hiện tài liệu phẳng, định vị bốn góc, hiệu chỉnh phối cảnh và tạo ảnh quét; không thực hiện OCR

## Tóm tắt

Báo cáo khảo sát, triển khai và đánh giá một quy trình quét tài liệu từ ảnh chụp bằng các phương pháp thị giác máy tính cổ điển. Hệ thống dùng bộ phát hiện đường biên Canny và contour làm mốc so sánh A0; phiên bản A7 giữ nguyên kết quả A0 khi phát hiện được ứng viên hợp lệ và sử dụng phân đoạn màu Lab cùng các phương án phục hồi dự phòng khi A0 thất bại. Sau phát hiện, hệ thống sắp thứ tự bốn góc, ước lượng homography bằng DLT có chuẩn hóa, hiệu chỉnh phối cảnh và tạo ảnh màu, xám, nhị phân. Thực nghiệm dùng 150 khung hình từ 100 video nguồn của SmartDoc 2015 Challenge 1. A7 tăng tỷ lệ thành công tại ngưỡng polygon IoU ≥ 0,90 từ 56,7% lên 80,0% và mean IoU từ 0,562 lên 0,887, trong khi thời gian phát hiện trung bình tăng từ 4,53 ms lên 9,17 ms. Trên 89 ảnh mà cả hai phương pháp đều trả về đa giác hợp lệ, tọa độ góc của A0 và A7 giống nhau hoàn toàn: cải thiện đo được là **độ bao phủ phát hiện**, không phải độ chính xác định vị góc trên tập ảnh chung. Tập test đã được quan sát trong vòng nghiên cứu trước và chưa có đánh giá trên dữ liệu độc lập; vì vậy kết quả không được diễn giải như bằng chứng tổng quát hóa ngoài SmartDoc.

**Từ khóa:** quét tài liệu; Canny; contour; phân đoạn Lab; homography; SmartDoc; computer vision cổ điển.

## 1. Introduction and Problem Definition

Ảnh chụp tài liệu bằng camera thường chứa nền, phối cảnh xiên, thay đổi chiếu sáng và vật thể che khuất. Muốn tạo ảnh quét có thể đọc được, hệ thống trước hết phải tìm đúng vùng trang giấy, định vị bốn góc và ánh xạ mặt phẳng tài liệu về một hình chữ nhật. Đây là bài toán thị giác máy tính khác với nhận dạng ký tự: một ảnh có thể được phát hiện và hiệu chỉnh hình học dù chưa đọc nội dung văn bản. SmartDoc 2015 Challenge 1 tập trung vào phát hiện/phân đoạn tài liệu trong các khung hình xem trước khi chụp bằng điện thoại [1], [2].

Đầu vào của hệ thống là một ảnh màu; đầu ra là bốn góc theo thứ tự trên-trái, trên-phải, dưới-phải, dưới-trái (TL, TR, BR, BL), một ảnh đã hiệu chỉnh phối cảnh, ảnh xám và ảnh nhị phân. Hệ thống trả về trạng thái lỗi có cấu trúc nếu không tìm được ứng viên hoặc không ước lượng được phép biến đổi; không tự ý coi toàn bộ khung ảnh là tài liệu (`src/processing/scanner.py::DocumentScanner.scan`). Phạm vi được giới hạn ở trang giấy gần phẳng trong một ảnh đơn. OCR, khử cong trang và hợp nhất nhiều khung hình không thuộc phần triển khai hiện tại.

Mục tiêu nghiên cứu gồm: (i) khảo sát các kỹ thuật cổ điển liên quan đến quét tài liệu; (ii) xây dựng baseline đơn giản, có thể lặp lại; (iii) phân tích lỗi để thiết kế bộ phát hiện A7; (iv) so sánh định lượng A0–A7 theo cùng giao thức; và (v) thảo luận những trường hợp phương pháp chưa giải quyết được. Tên dự án trong kho mã có chữ *English*, nhưng `data/manifest.csv` ghi `language_status=unverified` cho toàn bộ 150 ảnh thực nghiệm. Do đó, báo cáo đánh giá việc phát hiện **vùng tài liệu**, không khẳng định đã xác nhận ngôn ngữ của mọi mẫu.

## 2. Survey of Classical Document Detection Techniques

### 2.1. Tiền xử lý và phát hiện biên

Ảnh được thu nhỏ giữ nguyên tỷ lệ để giới hạn chi phí tính toán; ảnh xám có thể được tăng tương phản cục bộ bằng CLAHE rồi lọc Gaussian trước khi tìm biên (`src/processing/preprocessing.py::preprocess`). Lọc Gaussian giảm nhiễu cao tần trước phép lấy đạo hàm, nhưng hạt lọc quá lớn cũng có thể làm yếu cạnh giấy mảnh. Thực nghiệm Gaussian trong `docs/experimental_results.md — Gaussian smoothing` cho thấy hạt 5×5 đạt mean IoU 0,562, cao hơn 3×3 (0,542) và 9×9 (0,446) trên mẫu đã khảo sát. Đây là lý do thực nghiệm cho lựa chọn 5×5, không phải một tối ưu phổ quát.

Canny kết hợp làm trơn, ước lượng gradient, loại cực đại không cục bộ, hai ngưỡng và nối biên bằng hysteresis [3]. Trong bài toán này, Canny đưa ra đường viền để tìm contour; ưu điểm là dựa vào thay đổi cường độ cục bộ, nhưng đường viền có thể đứt khi giấy và nền gần cùng độ sáng hoặc bị che khuất. Ngưỡng Canny cố định 50/150 là cấu hình A0. Cách chọn ngưỡng thích nghi theo trung vị cường độ hoặc gradient cũng được triển khai trong `src/processing/edge_detection.py`, nhưng A1 dùng ngưỡng trung vị cho kết quả thực nghiệm thấp hơn A0 (Mục 5). Vì vậy báo cáo không giả định rằng “thích nghi” luôn tốt hơn.

Một hướng khác là ngưỡng hóa foreground. Otsu chọn ngưỡng từ histogram bằng tiêu chí phân tách các lớp [4]. Cách này đơn giản khi vùng giấy và nền tạo hai nhóm cường độ rõ ràng, nhưng có thể chọn sai vùng sáng lớn hoặc bị ảnh hưởng bởi chiếu sáng không đều. Thực nghiệm ban đầu trong `results/experiments/summary.json` cho thấy ngưỡng hóa + contour tạo 93/150 dự đoán hợp lệ nhưng chỉ 1,3% đạt IoU ≥ 0,90, thấp hơn rõ rệt so với Canny + contour. Số lượng dự đoán hợp lệ vì thế không đủ để đánh giá chất lượng phát hiện.

### 2.2. Contour, hình thái học và ứng viên tứ giác

`findContours` tìm các đường bao từ bản đồ nhị phân. Douglas–Peucker rút gọn một đường bao thành đa giác theo sai số cho phép [5]; trong bài toán quét tài liệu, ứng viên bốn đỉnh được kiểm tra diện tích, độ lồi, cạnh không suy biến và vị trí trong ảnh (`src/processing/contour_detection.py`; `src/processing/corner_detection.py`). Đây là cách khai thác tiên nghiệm hình học rằng trang giấy phẳng thường tạo một tứ giác dưới phép chiếu phối cảnh. Nhược điểm là một contour không khép kín hoặc bị dính với nền/vật thể khác có thể không còn tương ứng trang giấy.

Phép đóng hình thái học giãn rồi co vùng sáng, hữu ích để nối đoạn biên ngắn bị đứt; dùng quá mạnh lại có thể nối biên giấy với cấu trúc nền. A3 thử hạt đóng 7×7 trong hai lần lặp. Các biến thể A4–A6 thử nhiều tỷ lệ epsilon, convex hull, xếp hạng ứng viên và Hough. `src/processing/contour_detection.py::generate_document_candidates` dùng điểm số có trọng số cho diện tích (0,20), mức hỗ trợ cạnh (0,45), độ phù hợp contour–đa giác (0,20) và hình học (0,15). Điểm số là heuristic để chọn ứng viên, không phải xác suất đã được hiệu chuẩn.

### 2.3. Màu, đường thẳng và định vị góc

Ảnh xám bỏ đi khác biệt sắc độ. Kênh `b` của Lab biểu diễn trục xanh–vàng; `src/processing/edge_detection.py::lab_b_foreground` làm mờ kênh này, dùng Otsu đảo cực rồi đóng/mở hình thái để tạo vùng ứng viên. Điều này có thể hữu ích khi trang và nền gần cùng độ sáng nhưng khác màu, như các mẫu background04 đã quan sát. Nó có giới hạn rõ ràng: giấy và nền có sắc độ tương tự có thể không phân tách được; một vùng cùng màu khác cũng có thể tạo tứ giác sai.

Hough chuyển điểm biên thành giả thuyết đường thẳng. `src/processing/hough_detection.py::hough_document_candidates` ghép hai cặp đường gần song song thành ứng viên tứ giác, kiểm tra giao điểm, diện tích và hỗ trợ cạnh. Ưu điểm là có thể dùng đoạn đường thẳng dù contour không kín; nhược điểm là tổ hợp đường lớn và dễ sinh tứ giác giả trong cảnh nhiều cấu trúc thẳng. Mã giới hạn số đường, cặp, giả thuyết và thời gian. Bốn góc ứng viên được sắp thứ tự theo góc quanh tâm và cạnh phía trên (`src/processing/corner_detection.py::order_corners`); đây là bước thiết yếu trước khi tạo các cặp điểm cho homography.

### 2.4. Homography và tăng chất lượng ảnh quét

Với mặt phẳng tài liệu, tọa độ đồng nhất thỏa mãn \(\mathbf{x}'\sim H\mathbf{x}\), với \(H\) là ma trận 3×3 xác định đến một hệ số tỷ lệ [6]. Phép affine chỉ mô tả quay, tịnh tiến, co giãn và shear; homography còn mô tả hiệu ứng phối cảnh của trang giấy nhìn xiên. Từ bốn cặp góc, DLT lập hệ phương trình tuyến tính; chuẩn hóa tọa độ hai phía trước khi giải bằng SVD giúp ổn định số học, sau đó giải chuẩn hóa và dùng `warpPerspective` (`src/processing/homography.py`). Kết quả quét tiếp tục được tạo dưới dạng màu, xám, Otsu và ngưỡng thích nghi cục bộ (`src/processing/enhancement.py`). Ngưỡng thích nghi có thể chịu được thay đổi chiếu sáng trong trang, còn Otsu đơn giản và thường cho nền sạch khi chiếu sáng đều; không phương pháp nào được bảo đảm tốt nhất cho mọi ảnh.

**Tổng hợp đánh đổi:** Canny–contour có chi phí thấp nhưng phụ thuộc cạnh độ sáng; morphology và nhiều epsilon tăng khả năng tạo ứng viên nhưng có thể nhận sai vùng; Lab khôi phục tương phản màu nhưng phụ thuộc màu cảnh; Hough chịu được contour đứt nhưng tốn chi phí tổ hợp; homography giải quyết biến dạng phối cảnh sau khi bốn góc đã đủ chính xác. Các kỹ thuật này giải quyết những khâu khác nhau, nên cần đánh giá cả tỷ lệ tìm được trang lẫn độ chính xác của đa giác.

## 3. Proposed Method and Design Rationale

### 3.1. Lý do chọn cách tiếp cận cổ điển

Mục tiêu học thuật của đề tài là khảo sát và giải thích từng công đoạn của một hệ thống thị giác máy tính: xử lý ảnh, tạo ứng viên, ràng buộc hình học, biến đổi phối cảnh và đánh giá. Cách tiếp cận cổ điển phù hợp với mục tiêu này vì từng quyết định có thể quan sát và thử nghiệm riêng. Nó không đòi hỏi tập huấn luyện có nhãn lớn hoặc quá trình huấn luyện mô hình. Báo cáo **không** tuyên bố rằng phương pháp cổ điển tốt hơn deep learning về độ chính xác hay khả năng tổng quát hóa, vì dự án không thực hiện phép so sánh đó. Việc dùng deep learning cũng không phải yêu cầu của học phần.

### 3.2. A0: baseline có thể giải thích và lặp lại

A0 áp dụng tiền xử lý, Canny 50/150, đóng 5×5, chọn contour diện tích phù hợp và xấp xỉ thành tứ giác. Cấu hình nằm trong `configs/default.yaml`; đường đi A0 được định nghĩa tại `src/processing/detector.py::ImprovedDocumentDetector.detect`. Canny + contour được chọn làm baseline vì thí nghiệm ban đầu cho mean IoU 0,562 và 56,7% thành công, trong khi ngưỡng hóa foreground + contour chỉ đạt mean IoU 0,169 và 1,3% thành công (`results/experiments/summary.json`). A0 vì thế là mốc có tính thực nghiệm, dù bỏ sót nhiều vùng giấy khó.

### 3.3. A7: cascade giữ nguyên kết quả baseline khi có ứng viên

Phân tích `results/improvement_v2/baseline_audit.json` cho thấy A0 có 89 dự đoán hợp lệ trên 150 ảnh, trong đó 85 đạt ngưỡng IoU 0,90; 61 ảnh không có tứ giác hợp lệ và bốn ảnh có tứ giác nhưng không chính xác. Vấn đề chính là **thiếu bao phủ ứng viên**. Vì vậy A7 dùng quy tắc: nếu A0 trả về ứng viên hợp lệ, trả ngay kết quả đó; nếu không, thử vùng Lab `b`; chỉ khi cả hai thất bại mới thử contour sửa chữa/xếp hạng và Hough. Quy tắc “hợp lệ” là điều kiện hình học khi suy luận, không dùng ground truth hoặc IoU để chọn nhánh.

Trình tự này phản ánh hai nguồn thông tin bổ sung: cạnh độ sáng của A0 và khác biệt màu của Lab. Morphology mạnh hơn, nhiều epsilon và Hough được triển khai làm tầng dự phòng cho các trường hợp tiếp theo, nhưng **không tạo đầu ra A7 cuối cùng trong bộ 150 ảnh hiện tại**. Sự khác biệt giữa “có trong thuật toán” và “đã đóng góp vào kết quả đo” được giữ rõ trong phân tích Mục 5. Những phương án giảm chất lượng trên development/validation, như adaptive Canny trung vị và thêm CLAHE ở nhánh cạnh, không được chọn cho A7. Tham số A7 được xem là đóng băng sau bước chọn trên development/validation (`docs/algorithm_improvements_v2.md — Frozen hybrid`; `results/improvement_v2/final_summary.json — protocol`).

### 3.4. Đầu ra sau phát hiện

Tứ giác được kiểm tra, đưa về thứ tự TL–TR–BR–BL và nhân lại tỷ lệ về độ phân giải ảnh gốc. `src/processing/homography.py::target_geometry` lấy kích thước đầu ra từ hai cặp cạnh đối, có giới hạn chiều lớn nhất 2400 px. `estimate_homography_dlt` tính ma trận và `rectify` thực hiện warp. `src/processing/enhancement.py::enhance` xuất ảnh màu, xám, CLAHE, Otsu và nhị phân thích nghi; scanner trả màu, xám và ảnh nhị phân thích nghi làm các đầu ra chính. Nếu không tìm được vùng giấy hoặc homography thất bại, `DocumentScanner.scan` trả mã lỗi tương ứng.

## 4. Experimental Setup and Evaluation Metrics

### 4.1. Nguồn dữ liệu và chú thích

Kho dự án có 150 cặp video AVI và XML dưới `testDataset/` từ SmartDoc 2015 Challenge 1. `data/dataset_inspection.json` ghi 150 cặp hợp lệ, khung 1920×1080 và số frame XML bằng số frame metadata video; lần kiểm tra đó **không** giải mã đếm toàn bộ frame (`readable_frames=null`). XML đánh số frame từ 1, còn OpenCV từ 0; `src/dataset/video_reader.py::read_frame` trừ 1 khi truy xuất. XML nêu tên góc, được `src/dataset/xml_parser.py::parse_annotation` ánh xạ về TL, TR, BR, BL, tránh phụ thuộc thứ tự điểm xuất hiện trong tệp.

`src/dataset/dataset_builder.py::build_dataset` chọn loại `datasheet`, `letter`, `paper`, `patent`, chia video nguồn thành development, validation và test trước khi lấy frame. `data/manifest.csv` có 150 hàng từ **100 video khác nhau**, lần lượt 80/30/40 ảnh theo ba split; kiểm tra manifest cho thấy không có video nào xuất hiện ở hai split. Mỗi ảnh có chú thích bốn góc trong `data/processed/<split>/annotations.json`. Những video cùng một nguồn SmartDoc vẫn có thể chia sẻ đặc tính chụp và nền; chia theo video giảm rò rỉ giữa frame cùng clip nhưng không tạo ra dữ liệu độc lập với bộ nguồn.

### 4.2. Giao thức so sánh

A0–A7 được chạy trên cùng 150 ID ảnh (`src/evaluation/improvement_v2.py::load_samples` và `evaluate_variant`). Development + validation, tổng 110 ảnh, dùng để xem ablation và chọn A7; 40 ảnh test được tách theo video. Tuy nhiên, kết quả vòng nghiên cứu thứ nhất đã quan sát toàn bộ 150 ảnh trước khi chốt A7 (`docs/experimental_results_v2.md — Protocol`). Vì vậy test ở đây **không phải test hoàn toàn chưa được nhìn thấy**; mọi kết luận về khả năng tổng quát hóa phải được giới hạn tương ứng. Các con số hiện có là kết quả lưu từ các lần chạy trước; việc biên soạn báo cáo không chạy lại benchmark hoặc thay đổi cấu hình.

### 4.3. Định nghĩa chỉ số

Với \(N\) ảnh và IoU của ảnh \(i\) là \(u_i\), các chỉ số chính là:

\[
\operatorname{ValidRate}=\frac{\#\{i:\text{detector trả tứ giác hợp lệ}\}}{N},\qquad
\operatorname{SuccessRate}_{0.90}=\frac{\#\{i:u_i\geq 0.90\}}{N}.
\]

\[
u_i=\frac{|P_i\cap G_i|}{|P_i\cup G_i|},\qquad
\operatorname{MeanIoU}=\frac{1}{N}\sum_{i=1}^{N}u_i,
\]

trong đó \(P_i\) là đa giác dự đoán và \(G_i\) là đa giác ground truth. Ảnh không có dự đoán nhận \(u_i=0\). Nếu tứ giác hợp lệ nhưng không trùng trang giấy, ảnh vẫn được tính valid nhưng có thể không đạt success. Các hàm tính thực tế nằm trong `src/evaluation/metrics.py::polygon_iou` và `summarize`.

Với một dự đoán hợp lệ, sai số góc của ảnh là \(e_i=\tfrac14\sum_{k=1}^{4}\lVert p_{ik}-g_{ik}\rVert_2\) tính bằng pixel trên ảnh gốc sau khi cùng sắp thứ tự bốn góc (`src/evaluation/metrics.py::corner_error`). Sai số góc **không xác định** khi detector thất bại; không gán bằng 0. Báo cáo dùng mean/median sai số trên các dự đoán hợp lệ, nhưng khi so sánh hai phương pháp, còn dùng **tập paired** gồm các ảnh mà cả hai đều hợp lệ để tránh sai lệch do tập mẫu khác nhau. Thời gian A0–A7 là thời gian detector trả về trong `DetectionResult.processing_time_ms`, đo bằng `perf_counter`; nó không bao gồm toàn bộ quá trình warp và tăng chất lượng ảnh. Các thước đo này do dự án định nghĩa, không đồng nhất mặc nhiên với chỉ số xếp hạng chính thức của SmartDoc [1].

## 5. Results and Comparative Analysis

### 5.1. Baseline và A7 trên cùng 150 ảnh

| Chỉ số | A0 | A7 |
|---|---:|---:|
| Dự đoán hợp lệ | 89/150 (59,3%) | 150/150 (100%) |
| Thành công ở IoU ≥ 0,90 | 85/150 (56,7%) | 120/150 (80,0%) |
| Mean polygon IoU, gồm thất bại IoU = 0 | 0,562 | 0,887 |
| Mean corner error trên các dự đoán hợp lệ | 35,69 px | 66,58 px |
| Median corner error trên các dự đoán hợp lệ | 3,95 px | 4,42 px |
| Thời gian detector trung bình | 4,53 ms | 9,17 ms |

Nguồn: `results/improvement_v2/final_summary.json — baseline_all, improved_all` và `results/improvement_v2/ablations/a0_per_image.csv`, `a7_per_image.csv`. A7 có thêm 61 dự đoán hợp lệ và 35 ca thành công, tương ứng tăng **23,3 điểm phần trăm** success rate và **0,325** mean IoU. Thời gian detector trung bình tăng khoảng **2,02 lần**. Mean corner error cao ở cả hai cột vì một số đa giác hợp lệ nhưng sai rất xa ground truth; số này **không được so trực tiếp giữa A0 và A7** do hai tập valid khác nhau.

Chỉ xét 40 ảnh test đã lưu, A0 có 27 dự đoán hợp lệ, 24 ca thành công (60,0%), mean IoU 0,604 và thời gian 4,36 ms; A7 có 40 dự đoán hợp lệ, 31 ca thành công (77,5%), mean IoU 0,884 và thời gian 8,03 ms (`final_summary.json — baseline_test, improved_test`). Đây là kết quả phân chia theo video, với giới hạn test từng được quan sát đã nêu ở Mục 4.2.

### 5.2. Ablation A0–A7

| Biến thể | Thay đổi chính | Valid / 110 | Success @ 0,90 | Mean IoU | Thời gian trung bình |
|---|---|---:|---:|---:|---:|
| A0 | Canny cố định + contour | 62 | 55,5% | 0,546 | 4,60 ms |
| A1 | Ngưỡng Canny theo trung vị | 36 | 31,8% | 0,315 | 7,68 ms |
| A2 | CLAHE bổ sung trước Canny | 63 | 39,1% | 0,416 | 8,59 ms |
| A3 | Đóng hình thái mạnh hơn | 81 | 64,5% | 0,664 | 6,39 ms |
| A4 | Ứng viên nhiều epsilon / convex hull | 104 | 70,0% | 0,781 | 16,74 ms |
| A5 | Xếp hạng / phục hồi min-area | 105 | 70,0% | 0,781 | 18,44 ms |
| A6 | Contour xếp hạng + Hough | 110 | 70,9% | 0,801 | 23,17 ms |
| A7 | Cascade baseline → Lab → dự phòng | 110 | 80,9% | 0,888 | 9,59 ms |

Nguồn: `results/improvement_v2/ablations/ablation_summary.csv`, phạm vi `development_validation`. A1 và A2 giảm success trên tập này dù đều có vẻ hợp lý về thiết kế, cho thấy thay đổi tiền xử lý cần được kiểm chứng thay vì mặc định là cải tiến. A3 tăng tỷ lệ tìm được ứng viên; A4 tăng mạnh valid rate nhưng tốn thời gian hơn. A7 đạt mức cao nhất trong các biến thể được thử trên development/validation. Bảng là **so sánh biến thể**, không phải phép cộng độc lập đóng góp của từng module trong lần chạy A7.

![So sánh success rate, mean IoU và thời gian của các biến thể trên development + validation](results/improvement_v2/ablations/ablation_comparison.png)

### 5.3. Phân tích paired về định vị góc và nhánh A7 thực sự được dùng

Đối chiếu hai CSV theo `image_id` cho thấy 89 ảnh mà A0 hợp lệ cũng hợp lệ với A7. Trên **toàn bộ 89 ảnh đó** (gồm 27 ảnh test), chuỗi `predicted_polygon` của hai phương pháp giống nhau; do đó chênh lệch sai số góc A7 − A0 có mean **0 px**, median **0 px**, 89 trường hợp bằng nhau. Kết quả đúng để báo cáo là **A7 mở rộng bao phủ phát hiện nhưng không cải thiện định vị góc trên các trường hợp A0 đã tìm được tứ giác**. Không thể lấy median 3,95 px của 89 ảnh A0 và median 4,42 px của 150 ảnh A7 để kết luận định vị góc tăng hay giảm.

Cột `method` của `a7_per_image.csv` ghi 89 ảnh `baseline_contour` và 61 ảnh `lab_b_contour`. Không có ảnh nào được A7 trả về bằng `ranked_contour` hoặc `hough` trong bộ 150 ảnh này. Như vậy mức tăng A7 đo được ở đây đến từ nhánh Lab sau khi A0 không có ứng viên hợp lệ; các tầng dự phòng khác là năng lực đã triển khai nhưng chưa chứng minh đóng góp cho **kết quả A7 cuối cùng** trên mẫu này. A6 riêng rẽ có bảy đầu ra Hough, cho thấy mã Hough được dùng trong biến thể A6 chứ không phải trong 150 đầu ra A7 hiện tại.

### 5.4. Điều kiện nền và phân tích lỗi

| Nền | Số ảnh | A0 thành công | A7 thành công | Mean IoU A0 | Mean IoU A7 |
|---|---:|---:|---:|---:|---:|
| background01 | 40 | 27 | 40 | 0,664 | 0,983 |
| background02 | 40 | 34 | 36 | 0,828 | 0,891 |
| background03 | 30 | 24 | 24 | 0,788 | 0,812 |
| background04 | 20 | 0 | 20 | 0,000 | 0,978 |
| background05 | 20 | 0 | 0 | 0,046 | 0,707 |

Nguồn: `docs/experimental_results_v2.md — Per-background, all observed images`; các số A7 cũng được đối chiếu với `a7_per_image.csv`. Background04 là nhóm cải thiện nổi bật: tài liệu hơi xanh-trắng trên nền sáng ấm/hồng, nên đường biên theo độ sáng yếu nhưng Lab `b` còn tín hiệu phân biệt (`docs/failure_analysis_v2.md — Observed image conditions`). Background05 có vật che, nhòe và cấu trúc nền; tuy mean IoU tăng, **không ảnh nào đạt IoU 0,90**. `failure_summary.json` chia 65 ca A0 không thành công thành các nhóm chẩn đoán F1/F2/F4/F6/F8; các nhóm đó là suy luận từ kết quả biến thể và không phải nhãn nguyên nhân lỗi được xác nhận thủ công.

### 5.5. Các thực nghiệm bổ trợ và độ bất định

Thực nghiệm homography trên 30 tứ giác tổng hợp có sai số tái chiếu trung bình 2,30×10⁻¹³ px cho DLT chuẩn hóa và 1,65×10⁻⁵ px cho `cv2.getPerspectiveTransform` dùng float32 (`results/experiments/exp03_summary.json`). Điều này xác nhận phép tính nhất quán trên bốn cặp điểm tổng hợp, **không** phải bằng chứng ảnh quét thực tế luôn chính xác. Năm bộ ảnh so sánh tăng chất lượng dùng góc ground truth để cô lập khâu enhancement (`results/experiments/enhancement/exp04_summary.json`). Đánh giá ở đây mang tính quan sát; không báo PSNR/SSIM vì không có ảnh quét chuẩn sạch để làm tham chiếu.

`results/improvement_v2/statistical_evaluation.json` dùng bootstrap theo **100 cụm video nguồn**, 1.000 lần lấy mẫu với seed cố định; khoảng phân vị 95% cho chênh lệch success rate A7 − A0 là **[0,165; 0,316]**, và cho chênh lệch mean IoU là **[0,248; 0,413]**. McNemar trên từng ảnh có 35 ca chỉ A7 thành công và 0 ca chỉ A0 thành công (p hai phía được lưu là 5,82×10⁻¹¹). Vì nhiều ảnh có thể đến từ cùng video, p-value McNemar theo ảnh dựa trên giả định độc lập mạnh hơn dữ liệu cho phép; bootstrap theo cụm phù hợp hơn để mô tả độ bất định **trong mẫu này**. Cả hai không chứng minh hiệu năng trên một bộ chụp độc lập, nhất là khi test đã được quan sát trước.

## 6. Discussion, Limitations and Future Work

### 6.1. Ý kiến của người thực hiện

Kết quả cho thấy một detector cổ điển có thể khá chính xác khi nhận đúng contour, nhưng độ bao phủ giảm mạnh nếu biên giấy không hiện rõ. Bằng chứng chính là A0 có 85/89 đa giác hợp lệ đạt IoU ≥ 0,90, trong khi còn 61 ảnh không có tứ giác hợp lệ (`results/improvement_v2/baseline_audit.json`). Phục hồi bằng màu đem lại lợi ích lớn ở background04. Theo đánh giá của người thực hiện, bài học thiết kế quan trọng không phải thêm thật nhiều tầng xử lý, mà là chọn nguồn bằng chứng bổ sung phù hợp với loại lỗi đã quan sát và giữ baseline ổn định để có thể giải thích mức thay đổi.

### 6.2. Hạn chế của phương pháp và thực nghiệm

Không nên diễn giải A7 là một bước tinh chỉnh góc: 89 cặp góc chung là giống hệt. A7 tăng độ bao phủ với chi phí thời gian khoảng gấp đôi và vẫn nhận một số đa giác sai, đặc biệt trên background05. Lab `b` cũng có nguy cơ phụ thuộc vào phân bố màu cụ thể của SmartDoc. Điều kiện trang giấy cùng sắc độ với nền, nền nhiều vật thể xanh/trắng, bóng màu hoặc thay đổi cân bằng trắng có thể làm phân đoạn sai; những điều kiện này **chưa được kiểm chứng bằng tập ảnh độc lập**. Trong background05, cạnh thật bị vật che có thể không suy ra chính xác từ một khung hình; một tứ giác hình học hợp lệ không bảo đảm trùng vùng tài liệu thật.

Các giới hạn dữ liệu gồm: 150 khung hình được chọn từ một nguồn SmartDoc, chỉ bốn loại tài liệu trong sáu loại hiện có; 150 video AVI/XML gốc nhưng chỉ 100 video đóng góp ảnh đánh giá; ngôn ngữ tài liệu chưa được xác nhận; test split không còn hoàn toàn chưa quan sát; và chưa có bộ dữ liệu ngoài SmartDoc. Chi phí thời gian được đo trong môi trường Windows/Python/OpenCV được ghi ở `docs/experimental_results.md`, nên không chuyển trực tiếp thành tốc độ trên phần cứng khác. Giao diện Streamlit có mã trong `app.py` nhưng README ghi chưa được smoke-test trong môi trường thực nghiệm đã báo. Các tệp test tồn tại trong `tests/`, song báo cáo này không tuyên bố vừa chạy hoặc xác minh kết quả pytest.

### 6.3. Hướng nghiên cứu tiếp theo

Hướng phát triển tiếp theo có thể dùng tính nhất quán theo thời gian giữa các frame video để phục hồi cạnh bị che, kiểm tra màu Lab trên camera/nền khác, hoặc đánh giá với một tập ảnh độc lập có chú thích bốn góc và giữ nguyên A0/A7. Đây là **đề xuất nghiên cứu bổ sung**, không phải điều kiện bắt buộc của yêu cầu giảng viên. Với phạm vi BTL hiện tại, nên khóa A7 và dành ưu tiên cho trình bày, giải thích và kiểm tra tính nhất quán của báo cáo.

## 7. Conclusion, References and Code Availability

### 7.1. Kết luận

Bài tập lớn đã khảo sát các kỹ thuật xử lý ảnh và thị giác máy tính cổ điển liên quan đến quét tài liệu; chọn Canny–contour làm A0 dựa trên thử nghiệm so với ngưỡng hóa; phát triển A7 theo phân tích lỗi; và đánh giá A0–A7 trên cùng 150 ảnh bằng validity, IoU, sai số góc và thời gian. A7 tăng success rate từ **56,7% lên 80,0%** và mean IoU từ **0,562 lên 0,887**, với thời gian detector trung bình tăng từ **4,53 lên 9,17 ms**. Phân tích paired xác định chính xác rằng lợi ích là **khôi phục các ảnh A0 bỏ sót**, còn tọa độ góc trên 89 ảnh chung không thay đổi. Background05, giới hạn màu của Lab và thiếu đánh giá độc lập là các vấn đề còn mở. Báo cáo không đặt ra mục tiêu độ chính xác cố định hoặc yêu cầu triển khai sản phẩm ngoài phạm vi học phần.

### 7.2. Tài liệu tham khảo

[1] [SmartDoc 2015 Challenge 1, *Smartphone Document Capture Competition*](https://smartdoc.univ-lr.fr/smartdoc-2015-challenge-1/), L3i, Université de La Rochelle. Mô tả tác vụ và bộ dữ liệu.

[2] J.-C. Burie *et al.*, “[ICDAR2015 Competition on Smartphone Document Capture and OCR (SmartDoc)](https://marcalr.github.io/pdfs/ICDAR15e.pdf),” *13th International Conference on Document Analysis and Recognition*, 2015, pp. 1161–1165.

[3] J. Canny, “[A Computational Approach to Edge Detection](https://doi.org/10.1109/TPAMI.1986.4767851),” *IEEE Transactions on Pattern Analysis and Machine Intelligence*, vol. PAMI-8, no. 6, pp. 679–698, 1986. DOI: 10.1109/TPAMI.1986.4767851.

[4] N. Otsu, “[A Threshold Selection Method from Gray-Level Histograms](https://doi.org/10.1109/TSMC.1979.4310076),” *IEEE Transactions on Systems, Man, and Cybernetics*, vol. 9, no. 1, pp. 62–66, 1979. DOI: 10.1109/TSMC.1979.4310076.

[5] D. H. Douglas and T. K. Peucker, “[Algorithms for the Reduction of the Number of Points Required to Represent a Digitized Line or its Caricature](https://doi.org/10.3138/FM57-6770-U75U-7727),” *The Canadian Cartographer*, vol. 10, no. 2, pp. 112–122, 1973. DOI: 10.3138/FM57-6770-U75U-7727.

[6] R. Szeliski, [*Computer Vision: Algorithms and Applications*, 2nd ed.](https://doi.org/10.1007/978-3-030-34372-9), Springer, 2022. DOI: 10.1007/978-3-030-34372-9. Các nội dung liên quan nằm ở Chương 3 (xử lý ảnh), Chương 4 (khớp mô hình), Chương 7 (đặc trưng) và Chương 8 (căn chỉnh ảnh).

### 7.3. Mã nguồn và khả năng tái lập

Mã nguồn được cung cấp **trong kho dự án này**, chưa có liên kết kho công khai được xác nhận. `src/dataset/` xử lý XML, video và chia dữ liệu; `src/processing/` triển khai detector, góc, homography và enhancement; `src/evaluation/` định nghĩa chỉ số và benchmark; `scripts/` là các điểm chạy CLI; `app.py` là giao diện Streamlit; `configs/default.yaml` chứa tham số. `requirements.txt` khai báo NumPy, OpenCV, PyYAML, pandas, matplotlib, Streamlit và pytest; không cần phụ thuộc deep learning. Dữ liệu gốc nằm ở `testDataset/`, còn dữ liệu đã trích nằm ở `data/processed/`. Kết quả thí nghiệm có sẵn tại `results/experiments/` và `results/improvement_v2/`.

Các lệnh tái lập được ghi trong `README.md`; ví dụ, từ thư mục gốc dự án sau khi cài các phụ thuộc:

```powershell
py -3.11 scripts/prepare_dataset.py --dataset testDataset --output data/processed --max-images 150 --seed 42
py -3.11 scripts/run_experiments.py --dataset data/processed --experiment improvement_v2
py -3.11 scripts/run_scanner.py --input data/processed/test/images/background01_patent002_f0160.jpg --detector improved --variant A7 --output results/reproduction_scan
py -3.11 -m pytest -q
```

**Lưu ý tái lập:** các lệnh trên là hướng dẫn, **không được chạy trong lúc biên soạn báo cáo**. Chúng ghi hoặc ghi đè dữ liệu/kết quả. Cụ thể, `src/dataset/dataset_builder.py::build_dataset` hiện tạo đường dẫn ảnh trích cố định dưới `data/processed/`, kể cả khi đối số `--output` khác; vì vậy muốn giữ nguyên benchmark A0–A7 đã khóa thì cần tái lập trên **bản sao tách biệt của dự án**. Số liệu trong báo cáo được lấy từ các artifact đã tồn tại và phép đối chiếu CSV, không phải từ một lần chạy lại trong quá trình viết báo cáo. Việc có mã test không thay thế cho bản ghi test-pass; chưa có bản ghi như vậy được kiểm chứng trong lần biên soạn này.
