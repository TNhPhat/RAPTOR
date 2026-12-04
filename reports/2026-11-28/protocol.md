# Đánh giá chuyển bộ dữ liệu và router RAPTOR

## Thiết lập đã khóa

- Cấu hình `v-frozen` tại commit `3f5a8721f1f24f801b8110bc96954b5368534bf6`, SHA-256 của `config/final.yaml` là `732ea7420795c578df4b241daba11e5f4798b28742012011a55af6f84e7b19a6`.
- Dùng `data/manifest.json` SHA-256 `07da816114cc8ebc07f90879f9b64b0640419e4a4556ec0a53791880e8c57c13` để xác minh file gốc và chọn đúng ID. QuALITY v1.0.1 report gồm 337 câu, trong đó 147 câu HARD, với các seed 42, 43, 44. Với LongBench, dùng hai tập test HotpotQA và 2WikiMQA, mỗi tập 200 câu, với seed 42 khai báo trong cấu hình. [LongBench v1 tại revision đã khóa](https://huggingface.co/datasets/zai-org/LongBench/tree/5e628be450b7e67fb7ae6e201bd6d8f7056f7672)
- Giữ SBERT, UMAP/GMM, chunk 100 token, GLM-5.3-Flash và tóm tắt theo prompt đã khóa, cũng như UnifiedQA v2 T5-3B FP32, ngân sách ngữ cảnh 400 token, đầu vào tối đa 512 token, sinh tối đa 64 token và dừng khi node tiếp theo không vừa ngân sách. C truy xuất node lá bằng SBERT. D truy xuất trên tất cả các tầng cây RAPTOR. Xếp hạng theo cosine, hòa thì theo ID node.

## Thích ứng cho LongBench

1. Mỗi dòng là một câu hỏi và một tài liệu. Trường `context` trong LongBench đã gộp các passage. Cây nhận toàn bộ chuỗi này, giữ nguyên thứ tự và dấu phân cách passage.
2. Định dạng UnifiedQA là câu hỏi và ngữ cảnh chữ thường, cách nhau bằng chuỗi `\n` theo định dạng của mô hình. Reader trả văn bản tự do và bỏ bước ánh xạ sang phương án A/B/C/D. [UnifiedQA](https://github.com/allenai/unifiedqa#feeding-data-into-unifiedqa)
3. Dùng F1 trên token đáp án. Chuẩn hóa bằng chữ thường, loại dấu câu ASCII, mạo từ tiếng Anh và gộp khoảng trắng. Đếm token trùng có tính số lần xuất hiện. Một câu lấy F1 cao nhất giữa các đáp án tham chiếu, rồi tính trung bình trên tất cả câu trong từng bộ. [LongBench metrics](https://github.com/THUDM/LongBench/blob/main/LongBench/metrics.py) · [LongBench evaluator](https://github.com/THUDM/LongBench/blob/main/LongBench/eval.py)

## Router

E chọn D khi log-xác suất sinh trung bình của đầu ra C nhỏ hơn `-0.0201635230332613`, các trường hợp còn lại chọn C. Ngưỡng tối đa hóa accuracy trên 927 cặp log QuALITY validation (309 câu × 3 seed). Khi hòa accuracy, ngưỡng có ít lượt chọn D hơn được ưu tiên. Tái tạo từ log validation cho đúng SHA-256 của `router.json`: `a784ea7c25becaef870bbfbbe0850938bb9cba8f1463265ef0824e4b8039dff6`. Trên LongBench, áp dụng nguyên ngưỡng học từ câu hỏi trắc nghiệm cho câu hỏi đáp tự do, nên phân phối độ tin cậy của C có thể khác. Đáp án tham chiếu chỉ dùng khi chấm.

Oracle nhìn đáp án tham chiếu để chọn đầu ra có điểm cao hơn trong hai đầu ra C và D đã lưu của từng câu, cùng seed. Khi hòa, chọn C. Đây là cận trên cho việc chọn giữa hai đầu ra đó theo metric đang báo cáo.

## Vận hành

Dựng cây cục bộ và lưu theo batch 50 cây. Phần tăng tốc xác định ranh giới chunk khớp với hàm gốc trên 18 bài QuALITY đã lưu và một tài liệu từ mỗi bộ LongBench. Numba JIT mặc định cho phân cụm tầng đầu khác trên hai bài QuALITY đã lưu. Lượt chạy giữ `NUMBA_DISABLE_JIT=1` cho thư viện và chỉ biên dịch riêng vòng cập nhật UMAP với thứ tự phép toán, kiểu số và số ngẫu nhiên của bản Python. Kiểm tra cho embedding UMAP khớp từng bit trên hai bài QuALITY, một tài liệu 2WikiMQA có 48 node lá và một tài liệu HotpotQA có 39 node lá. Hai tiến trình độc lập cũng tái tạo đúng nhóm tầng đầu của tài liệu 2WikiMQA đó. Mỗi batch dùng một Kaggle Dataset riêng tư đã đối chiếu byte và có checkpoint JSONL theo câu, đi kèm mã băm cấu hình và router. Các artefact xuất cho runner chứa câu hỏi và biểu diễn cây. File đáp án tham chiếu được đọc cục bộ từ manifest khi chấm.

Ở lần khôi phục sau 13 cây đầu tiên, tăng số luồng CPU của SBERT từ một lên bốn sau khi kiểm tra embedding khớp từng bit trên 32 chunk và một câu hỏi lấy từ mỗi bộ LongBench. Bài kiểm tra mất 21,97 giây với một luồng và 8,65 giây với bốn luồng. Chi tiết được lưu trong [encoder_dispatch.json](encoder_dispatch.json).

Sau khi 2WikiMQA batch 3 gặp lỗi thiếu RAM khi dựng cây, số worker và số luồng SBERT được giảm trong lần khôi phục. Cây đã hoàn tất được đối chiếu mã băm trước khi dùng lại. Các batch sau chọn số worker dựa trên bộ nhớ còn khả dụng của Windows.

Ngày 29/11/2026, gửi 2WikiMQA batch 3 lên Kaggle CPU trong lúc hai job T4 của batch 2 còn chờ. Batch CPU vẫn dùng cùng checkpoint UnifiedQA, tham số FP32, truy xuất, giới hạn token, greedy decoding và ngưỡng router. Thiết bị được ghi trong từng dòng dự đoán mới và `batch_checks.json`. CPU có thời gian thực thi dài hơn để giữ nguyên số câu của batch.
