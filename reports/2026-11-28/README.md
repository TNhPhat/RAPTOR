# Kết quả benchmark RAPTOR

[Giao thức, phiên bản dữ liệu và thay đổi cho LongBench](protocol.md)

## QuALITY v1.0.1

UnifiedQA v2 T5-3B FP32 chạy trên 337 câu từ 18 bài dev với seed 42, 43 và 44. HARD gồm 147 câu. Bảng ghi accuracy (%) dưới dạng trung bình ± độ lệch chuẩn mẫu qua các seed.

| Tập report | Câu/seed | A · Chỉ câu hỏi | B · BM25 | C · SBERT ở lá | D · RAPTOR | E · Router | Oracle C/D |
|---|---:|---:|---:|---:|---:|---:|---:|
| Toàn bộ | 337 | 42.73 ± 0.00 | 57.86 ± 0.00 | 57.86 ± 0.00 | 58.85 ± 2.93 | 60.63 ± 2.69 | 64.99 ± 2.57 |
| HARD | 147 | 36.05 ± 0.00 | 50.34 ± 0.00 | 52.38 ± 0.00 | 53.97 ± 2.58 | 56.69 ± 2.75 | 61.00 ± 2.19 |

E áp dụng [ngưỡng đã khóa](router.json) `-0.0201635230332613`, học từ 927 cặp log validation (309 câu × 3 seed). Oracle chọn câu trả lời có điểm cao hơn giữa C và D theo đáp án tham chiếu. D − C đạt +0,99 điểm phần trăm, với khoảng bootstrap 95% theo bài từ −2,01 đến +4,02 điểm.

- [Chỉ số và khoảng tin cậy](quality/metrics.json), [McNemar theo seed](quality/mcnemar.csv), [kiểm tra 5.055 dòng A–E](quality/test_results.json)
- [Điểm theo từng câu và lựa chọn router](quality/paired_router_scores.jsonl), [tổng hợp oracle](quality/router_results.json)
- [Thống kê cây](quality/trees.csv), [node cha](quality/parents.csv), [tầng được truy xuất](quality/retrieved_layers.csv)
- [Tổng hợp 60 ca lỗi và cải thiện](quality/error_summary.json). Codex gán nhãn, đang chờ người duyệt.

## LongBench v1

HotpotQA và 2WikiMQA dùng đủ 200 câu test theo manifest, seed 42 và reader FP32. [Checkpoint](longbench/progress.json) ghi số câu đã qua kiểm tra, mã băm và phiên bản job Kaggle.

| Bộ dữ liệu | Câu đã xác minh | C · F1 | D · F1 | E · F1 | Oracle · F1 |
|---|---:|---:|---:|---:|---:|
| HotpotQA | 200/200 | 39.12 | 39.50 | 38.50 | 45.44 |
| 2WikiMQA | 200/200 | 43.27 | 38.63 | 41.34 | 47.84 |

F1 tính trên toàn bộ 200 câu của từng bộ và hiển thị trên thang 0–100.

Trên HotpotQA, D − C là +0.38 điểm F1 và E − C là -0.62 điểm F1. E chọn D ở 146/200 câu với ngưỡng chuyển từ QuALITY validation. [Tổng hợp HotpotQA](longbench/hotpotqa_router_results.json) · [Điểm HotpotQA theo câu](longbench/hotpotqa_paired_router_scores.jsonl)

Trên 2WikiMQA, D − C là -4.65 điểm F1 và E − C là -1.93 điểm F1. E chọn D ở 133/200 câu với ngưỡng chuyển từ QuALITY validation. [Tổng hợp 2WikiMQA](longbench/2wikimqa_router_results.json) · [Điểm 2WikiMQA theo câu](longbench/2wikimqa_paired_router_scores.jsonl)

## Kiểm tra lại ngưỡng và điểm

```powershell
$validation = 'runs/quality-three-seeds-2026-11-27/router_cd_all_seeds.jsonl'
$predictions = 'runs/quality-heldout-2026-11-28/predictions.jsonl'
uv run python scripts/freeze_router.py $validation config/final.yaml runs/router-recomputed.json
uv run python scripts/score_router.py --repo . --dataset quality --predictions $predictions --router runs/router-recomputed.json --out runs/router-rescored/quality
```

Chạy từ gốc repo với JSONL dự đoán đã lưu của từng cohort. Đổi `--dataset` sang `hotpotqa` hoặc `2wikimqa` khi có đầy đủ C/D/E của bộ tương ứng. Các bảng công bố dùng ID, số liệu và mã băm. Ngữ cảnh và đầu ra văn bản lưu trong thư mục chạy cục bộ.
