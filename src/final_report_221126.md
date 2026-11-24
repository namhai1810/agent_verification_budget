# Research Update — Qwen3.8 Full-Tree Data and Verification Baselines

**Ngày báo cáo:** 22/11/2026

**Phạm vi:** 297 Qwen3.8 Full-8 training tasks và paper-adapted verification baselines.

**Báo cáo lịch sử:** [Phase 1–CBV-Bench V2 và các thế hệ DARC trước](final_report_241026.md)

> Đây là report update nhẹ. Chỉ bốn figure JPG tổng hợp được render; các artifacts chi tiết được giữ dưới dạng link để Markdown preview nhanh hơn.

## 1. Qwen3.8 Full-8 data inventory — 297 training tasks

Phần này thay thế thống kê `210` task ở Section 34 khi mô tả **quy mô dữ liệu
Qwen3.8 hiện có**. Dataset mới gồm `297` task hợp lệ, mỗi task có đủ tám
branch-consistent trajectories `SSS, VSS, SVS, SSV, VVS, VSV, SVV, VVV`:

| Dataset | Tasks | Full trajectories | Pre-action states |
|---|---:|---:|---:|
| BigCodeBench | 183 | 1,464 | 1,281 |
| HumanEval | 58 | 464 | 406 |
| LiveCodeBench | 56 | 448 | 392 |
| **Tổng** | **297** | **2,376** | **2,079** |

`2,079 = 297 × 7` pre-action states vì một cây nhị phân ba checkpoint có
`1 + 2 + 4 = 7` decision states, còn `2,376 = 297 × 8` là terminal trajectories.
Toàn bộ cohort thuộc training pool; validation, frozen test và prospective tasks
không được đưa vào benchmark này.

### 1.1. Coverage và observed oracle ceiling

| Best observed outcome với Qwen3.8 | Tasks | Tỷ lệ |
|---|---:|---:|
| Đã đúng bằng `SSS` — không cần Teacher | 102 | 34.34% |
| Có thể giải bằng một Verify | 103 | 34.68% |
| Strictly cần nhiều Verify | 11 | 3.70% |
| Không trajectory nào giải được | 81 | 27.27% |
| **Có ít nhất một successful trajectory** | **216** | **72.73%** |

Trên cùng `297` task, Qwen2.5 Teacher oracle giải `162/297 = 54.55%`, còn
Qwen3.8 Teacher giải `216/297 = 72.73%`, tức observed ceiling tăng **54 task / 18.18
điểm phần trăm**. So sánh paired chi tiết cho thấy Qwen3.8 mở thêm `57` task nhưng
cũng mất `3` task mà Qwen2.5 từng giải được. Đây là offline oracle dùng outcomes
của cả tám nhánh, không phải deployable controller accuracy.

Minimum successful sequence, khi `SSS` được xét đúng là phương án chi phí bằng
`0`, phân bố như sau: `SSS=102`, `VSS=36`, `SVS=42`, `SSV=25`, `VVS=7`,
`VSV=4`; `81` task vẫn unsolved. Kết quả này xác nhận phần lớn successful tasks
không cần multi-Verify, nhưng `11` strict multi-Verify cases vẫn tạo signal hợp lệ
cho nghiên cứu non-myopic policy.

### 1.2. Fixed-sequence references trên toàn bộ cache

| Sequence | Correct | Accuracy | Actual Teacher tokens |
|---|---:|---:|---:|
| `SSS` | 102 | 34.34% | 0 |
| `VSS` | 150 | 50.51% | 1,389,355 |
| `SVS` | 158 | 53.20% | 1,360,259 |
| `SSV` | 188 | 63.30% | 1,545,736 |
| `VVS` | 175 | 58.92% | 2,764,742 |
| `VSV` | 188 | 63.30% | 2,953,570 |
| `SVV` | **190** | **63.97%** | 2,864,993 |
| `VVV` | 182 | 61.28% | 4,294,388 |
| Offline oracle | **216** | **72.73%** | 629,573 |

`SVV` có fixed-sequence accuracy cao nhất, nhưng `SSV` chỉ kém `0.67 pp` và tiết
kiệm khoảng `1.32M` tokens. `VVV` vừa đắt hơn vừa kém `SVV`, cho thấy Verify nhiều
không đồng nghĩa tốt hơn. Oracle cost thấp vì nó được phép chọn cheapest successful
trajectory sau khi biết outcomes; con số này chỉ là diagnostic lower bound.

Context-matched local effects cũng cho thấy CP3 an toàn nhất:

| Checkpoint | Helpful | Harmful | No-change | Net Helpful−Harmful |
|---|---:|---:|---:|---:|
| CP1 | 132/1,188 (11.11%) | 75/1,188 (6.31%) | 981/1,188 | +4.80 pp |
| CP2 | 113/1,188 (9.51%) | 36/1,188 (3.03%) | 1,039/1,188 | +6.48 pp |
| CP3 | 175/1,188 (14.73%) | 12/1,188 (1.01%) | 1,001/1,188 | **+13.72 pp** |

Mỗi checkpoint được so bằng paired branch outcomes trong cùng prefix/suffix
context. Các phép so trong cùng task không được coi là independent samples.

---

## 2. DARC so với baselines — matched 297-task OOF benchmark

### 2.1. Protocol so sánh

Benchmark dùng đúng cùng `297` task, `5` task-disjoint outer folds và `3` seeds.
Scaling, model fitting, calibration và threshold selection chỉ dùng outer-training
tasks; accuracy bên dưới là out-of-fold. Tất cả controller dùng cùng task order,
strict global token ledger và cached branch replay. Không có Student/Teacher
inference mới, validation/frozen-test tuning hoặc future-outcome feature.

Các paper-adapted baselines gồm SeVRA-style recoverability LR, LatentGate-style
semantic probe, EvoRoute-style experience Thompson sampling và hai VOI
adaptations. Chúng không được mô tả như exact reproductions. **Oracle được chủ ý
loại khỏi toàn bộ bảng và hình so sánh controller trong Section 2.**

| Model / policy | Thiết kế ngắn gọn | Insight hoặc giả định chính |
|---|---|---|
| **SeVRA-style LR** | Logistic Regression dự đoán khả năng một lỗi còn có thể được downstream agents tự phục hồi; quyết định Verify có thêm token shadow cost. | Không phải lỗi nào ở checkpoint hiện tại cũng đáng sửa: nếu downstream còn tự cứu được thì có thể Skip để tiết kiệm budget. |
| **LatentGate-style probe** | Linear probe trên frozen UniXcoder state embedding; scaling và PCA được fit riêng trong từng training fold. | Semantic representation có thể chứa đủ tín hiệu để mở/đóng verification gate mà không cần một controller neural lớn. |
| **EvoRoute-style TS** | Truy hồi các experience gần trạng thái hiện tại, loại lựa chọn Pareto-kém rồi dùng Thompson sampling cho Verify/Skip. | Những trạng thái tương tự trong quá khứ có thể chỉ ra action hiệu quả, đồng thời sampling duy trì exploration khi bằng chứng chưa chắc chắn. |
| **VOI adaptations** | Ước lượng marginal verification value và so với Teacher cost; gồm cost-normalized và budget-penalized variants. | Chỉ nên Verify khi expected downstream gain đủ lớn so với token cost và áp lực budget hiện tại. |
| **DARC Full-Tree** | Budget-conditioned neural policy tối ưu trực tiếp tổng xác suất của cả tám trajectories với objective `E[correct] − λE[tokens]`; CP3-anchor khởi tạo gần policy `SSV`. | Giá trị của Verify phụ thuộc action history và các quyết định downstream, nên cần tối ưu toàn cây thay vì học từng checkpoint độc lập. |
| **Fixed CP3 / SVV** | Không học từ state: luôn Verify checkpoint đã định trước. | Là strong control để kiểm tra learned controller có thật sự routing theo task hay chỉ học checkpoint preference toàn cục. |

Các hàng trên mô tả **insight được chuyển thể trong implementation hiện tại**, không
khẳng định tái tạo toàn bộ kiến trúc hoặc protocol của công trình gốc.

### 2.2. Accuracy tại full budget

![Full-budget accuracy with task-bootstrap confidence intervals](../results/darc_qwen38_fulltree_297/figures/report_jpg/01_accuracy_full_budget.jpg)

| Policy | Accuracy | 95% task-bootstrap CI | Tokens | Calls |
|---|---:|---:|---:|---:|
| **DARC Full-Tree · CP3 anchor** | **63.52%** | **[58.02, 68.91]** | **1.617M** | **311.3** |
| DARC Full-Tree · no anchor | 63.30% | [57.80, 68.69] | 1.647M | 315.7 |
| Best prior learned — LatentGate | 61.95% | [56.45, 67.34] | 4.012M | 832.7 |
| SeVRA-style LR | 61.28% | [55.78, 66.67] | 3.978M | 832.0 |
| VOI budget-penalized | 61.17% | [55.56, 66.55] | 3.897M | 813.0 |
| Fixed CP3 / `SSV` | 63.30% | [57.58, 68.69] | 1.546M | 297.0 |
| Fixed `SVV` | **63.97%** | [58.25, 69.36] | 2.865M | 594.0 |

DARC CP3-anchor là **learned controller có accuracy cao nhất**: hơn LatentGate
`+1.57 pp`, SeVRA `+2.24 pp` và VOI budget `+2.36 pp`. Confidence intervals còn
rộng và chồng lấn, nên đây là measured OOF lead chứ chưa phải bằng chứng thống kê
rằng DARC chắc chắn vượt mọi learned baseline.

### 2.3. Accuracy–token frontier

![Accuracy-token frontier](../results/darc_qwen38_fulltree_297/figures/report_jpg/02_accuracy_token_frontier.jpg)

| Budget | Best prior learned | DARC Full-Tree | Best fixed reference |
|---:|---:|---:|---:|
| 0% | 34.34% / 0 | 34.34% / 0 | `SSS`: 34.34% / 0 |
| 25% | 49.38% / 0.969M | **54.10% / 1.044M** | CP3: 54.21% / 1.048M |
| 50% | 57.58% / 2.040M | **63.52% / 1.614M** | CP3: 63.30% / 1.546M |
| 75% | 61.28% / 3.101M | **63.52% / 1.617M** | `SVV`: 63.97% / 2.865M |
| 100% | 61.95% / 4.012M | **63.52% / 1.617M** | `SVV`: 63.97% / 2.865M |

DARC đạt vùng bão hòa ngay gần `1.6M` tokens. Từ 50% lên 100% budget, accuracy
không tăng thêm; trong khi learned baselines cũ cần khoảng `3.9–4.0M` tokens mới
đạt `61–62%`. Đây là lợi thế accuracy–cost rõ nhất của mô hình.

### 2.4. Verification cost và token efficiency

![Full-budget token cost and token efficiency](../results/darc_qwen38_fulltree_297/figures/report_jpg/03_cost_efficiency.jpg)

Tại full budget, DARC vừa chính xác hơn vừa dùng ít tokens hơn mọi prior learned
controller được so sánh:

- so với LatentGate: `+1.57 pp`, tiết kiệm `2.40M` tokens (`59.7%`);
- so với SeVRA: `+2.24 pp`, tiết kiệm `2.36M` tokens (`59.4%`);
- so với VOI budget: `+2.36 pp`, tiết kiệm `2.28M` tokens (`58.5%`).

Nếu chuẩn hóa theo gain so với `SSS`, DARC tạo khoảng `18.0 pp` accuracy gain trên
mỗi `1M` Teacher tokens, so với khoảng `6.6–6.9 pp/1M` của learned baselines cũ.
Fixed CP3 vẫn nhỉnh hơn ở `18.7 pp/1M`, còn `SVV` đạt `10.3 pp/1M`.

### 2.5. Chất lượng các Teacher interventions

![Helpful harmful and no-change verification calls](../results/darc_qwen38_fulltree_297/figures/report_jpg/04_intervention_quality.jpg)

| Policy | Helpful | Harmful | No-change | Total calls |
|---|---:|---:|---:|---:|
| **DARC CP3 anchor** | **87.3 (28.1%)** | **3.0 (1.0%)** | **221.0 (71.0%)** | **311.3** |
| LatentGate | 38.3 (4.6%) | 33.7 (4.0%) | 760.7 (91.3%) | 832.7 |
| SeVRA | 33.3 (4.0%) | 34.3 (4.1%) | 764.3 (91.9%) | 832.0 |
| VOI budget | 38.3 (4.7%) | 36.3 (4.5%) | 738.3 (90.8%) | 813.0 |
| Fixed CP3 | 89.0 (30.0%) | 3.0 (1.0%) | 205.0 (69.0%) | 297.0 |
| Fixed `SVV` | 50.0 (8.4%) | 16.0 (2.7%) | 528.0 (88.9%) | 594.0 |

So với prior learned controllers, DARC giảm số calls khoảng `62%`, tăng Helpful
rate từ khoảng `4–5%` lên `28.1%`, và hạ Harmful rate xuống `1.0%`. Vì vậy lợi
thế của DARC không chỉ nằm ở tổng tokens mà còn ở việc tránh nhiều intervention
không tạo thay đổi hoặc gây hại.

### 2.6. Kết luận và giới hạn cần báo cáo trung thực

- **Điểm mạnh:** DARC là learned controller tốt nhất về cả accuracy và tokens trên
  matched 297-task OOF protocol; nó Pareto-dominate toàn bộ learned baselines cũ ở
  full budget.
- **So với fixed CP3:** DARC chỉ hơn `+0.22 pp` và tốn thêm khoảng `71K` tokens.
  Gain này đến từ `2` task ở một seed; paired CI của difference là
  `[0.00, +0.56] pp`.
- **So với fixed SVV:** DARC thấp hơn `0.45 pp`, nhưng tiết kiệm `1.25M` tokens
  (`43.6%`). Paired CI của accuracy difference là `[−3.93, +3.03] pp`.
- **Hành vi policy:** CP3-anchor vẫn Verify CP3 trên toàn bộ tasks và chỉ thêm
  khoảng `14.4` calls sớm. Kết quả hiện tại chứng minh cost efficiency tốt, nhưng
  chưa chứng minh task-adaptive non-myopic routing vượt fixed checkpoint selection.

### 2.7. Artifacts tái lập

- [Paper-adapted baseline report](../results/darc_qwen38_paper_baselines/report/darc_qwen38_paper_baselines.md)
- [Budget summary CSV](../results/darc_qwen38_paper_baselines/tables/budget_summary.csv)
- [DARC Full-Tree 297 report](../results/darc_qwen38_fulltree_297/report/darc_fulltree_report.md)
- [DARC Full-Tree 297 CV summary](../results/darc_qwen38_fulltree_297/tables/cv_summary.csv)
- [Figure 1 — accuracy](../results/darc_qwen38_fulltree_297/figures/report_jpg/01_accuracy_full_budget.jpg)
- [Figure 2 — frontier](../results/darc_qwen38_fulltree_297/figures/report_jpg/02_accuracy_token_frontier.jpg)
- [Figure 3 — cost efficiency](../results/darc_qwen38_fulltree_297/figures/report_jpg/03_cost_efficiency.jpg)
- [Figure 4 — intervention quality](../results/darc_qwen38_fulltree_297/figures/report_jpg/04_intervention_quality.jpg)
- Figure generator: `scripts/plot_darc_297_baseline_figures.py`
