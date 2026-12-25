# Phần II — Qwen3.8 Full-Tree và benchmark controller

**Ngày báo cáo:** 22/11/2026

**Phạm vi:** Benchmark 297 task và so sánh mở rộng DARC với Direct Solve trên 403 task.

**Đọc từ Phần I:** [Báo cáo khởi tạo ngày 24/10/2026](final_report_241026.md) kết thúc ở audit tương tác CP1 trên 210 task. Phần II tiếp tục với dữ liệu mở rộng và benchmark 297 task.

**Kiến trúc, dữ liệu đầu vào và thuật toán:** [DARC Full-Tree với CP3 anchor](main_model.md).

> Bốn hình mới bổ sung cho dashboard và các hình so sánh gốc. Hai hình so sánh mới tập trung vào các baseline học được. Các hình gốc vẫn hiển thị trong mục tương ứng.

## 1. Qwen3.8 Full-8 data inventory — 297 training tasks

Sau khi mở rộng từ cohort 210 task, bộ Qwen3.8 hiện có `297` task hợp lệ, mỗi task có đủ tám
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

![Phân bố 297 task theo benchmark và số Verify tối thiểu để giải được](../results/darc_qwen38_fulltree_297/figures/report_jpg/08_full8_dataset_inventory.jpg)

*Hình II.1. Phân bố task theo benchmark và số Verify tối thiểu trong các nhánh
thành công quan sát được. 114 task sai ở SSS có ít nhất một nhánh Verify thành công.*

![Dashboard dữ liệu chi tiết, oracle theo Teacher và hiệu ứng theo checkpoint](../results/darc_qwen38_paper_baselines/figures/qwen38_297_dataset_overview.jpg)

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
File [task inventory và fold assignment](../results/darc_qwen38_fulltree_297/tables/task_folds.csv)
lưu task ID, benchmark, cohort, nguồn checkpoint và fold. Danh sách chín nguồn
Full-8 nằm trong [cấu hình benchmark](../configs/darc_qwen38_fulltree_297.yaml).

### 1.3. Dataset Full-8 cho phép đo gì?

![Cây Full-8 và hiệu ứng của Verify tại CP1 theo hành động ở CP2 và CP3](../results/darc_qwen38_fulltree_297/figures/report_jpg/07_full8_counterfactual_coverage.jpg)

*Hình II.2. Trái là bảy trạng thái ra quyết định và tám kết quả cuối trên mỗi task.
Phải là hiệu ứng của việc đổi CP1 từ Skip sang Verify khi giữ nguyên hành động
CP2/CP3. Mỗi hàng dùng cùng 297 task. H và D là số trường hợp Helpful và Harmful.*

Thiết kế Level 1 đo được hiệu ứng một lần Verify so với `SSS`. Full-8 còn cho
phép so cùng một hành động dưới **bốn tổ hợp quyết định downstream** và đo chi
phí Teacher của từng đường đi. Trên cohort 297 task, Verify tại CP1 có net gain
**+16.16 pp** khi CP2/CP3 đều Skip, **0.00 pp** khi chỉ CP3 Verify và **−2.69 pp**
khi cả CP2 lẫn CP3 Verify. Hiệu ứng CP1 thay đổi giữa các tổ hợp ở **103/297
task**, trong đó **11 task** có cả trường hợp Helpful lẫn Harmful.

Đóng góp của dữ liệu là lưu các nhánh chung prefix, outcome cuối và token cost
để có thể đo tương tác và replay policy với nhiều hành động Verify trên cùng task.
Đây cũng là dữ liệu đầu vào của mục tiêu Full-Tree, vốn tính kỳ vọng trên cả tám
đường đi. Các tỷ lệ trên mô tả cohort thu thập có phân tầng.

---

## 2. DARC so với baselines — matched 297-task OOF benchmark

### 2.1. Protocol so sánh

Benchmark dùng cùng `297` task, `5` task-disjoint outer folds và `3` seeds.
Các bước fitting, scaling và tuning của baseline sử dụng outer-training tasks.
DARC dùng ngưỡng `0.50` cố định và huấn luyện số epoch theo config. Các điểm bên
dưới là out-of-fold (OOF), theo thứ tự task nhất quán cho mỗi seed, với global
token ledger và cached branch replay.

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

![DARC và năm baseline học được theo accuracy và chi phí Teacher ở full budget](../results/darc_qwen38_fulltree_297/figures/report_jpg/05_darc_vs_learned_full_budget.jpg)

*Hình II.3. DARC Full-Tree với CP3 anchor so với năm paper-adapted learned
baselines tại cùng mức budget danh nghĩa. Bên trái là accuracy và 95% task-bootstrap
CI, bên phải là số Teacher tokens thực tế. DARC đạt 63.52% và dùng 59.7% ít token
hơn LatentGate. Bảng dưới bổ sung fixed controls và biến thể no-anchor.*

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

![Full-budget accuracy with task-bootstrap confidence intervals and fixed controls](../results/darc_qwen38_fulltree_297/figures/report_jpg/01_accuracy_full_budget.jpg)

### 2.3. Accuracy–token frontier

![Chênh lệch accuracy và token của DARC so với baseline học được mạnh nhất theo budget](../results/darc_qwen38_fulltree_297/figures/report_jpg/06_darc_matched_budget_deltas.jpg)

*Hình II.4. Mỗi hàng chọn paper-adapted baseline có mean accuracy cao nhất tại
mức budget đó. Khi đồng accuracy, ưu tiên baseline dùng ít Teacher tokens hơn.
Ở 50% budget, DARC tăng 5.95 pp và giảm 20.9% token. Ở 25% budget, DARC tăng
4.38 pp và dùng thêm 8.0% token. Đây là các chênh lệch quan sát trên OOF.*

| Budget | Best prior learned | DARC Full-Tree · CP3 anchor | Best fixed reference |
|---:|---:|---:|---:|
| 0% | 34.34% / 0 | 34.34% / 0 | `SSS`: 34.34% / 0 |
| 25% | 49.38% / 0.969M | **53.76% / 1.047M** | CP3: 54.21% / 1.048M |
| 50% | 57.58% / 2.040M | **63.52% / 1.614M** | CP3: 63.30% / 1.546M |
| 75% | 61.28% / 3.101M | **63.52% / 1.617M** | `SVV`: 63.97% / 2.865M |
| 100% | 61.95% / 4.012M | **63.52% / 1.617M** | `SVV`: 63.97% / 2.865M |

Tại 25% budget, biến thể no-anchor đạt `54.10% / 1.044M`. Bảng trên theo dõi
một biến thể DARC duy nhất qua các mức budget. CP3 anchor đạt vùng bão hòa
gần `1.6M` tokens. Từ 50% lên 100% budget, accuracy
không tăng thêm; trong khi learned baselines cũ cần khoảng `3.9–4.0M` tokens mới
đạt `61–62%`. Đây là lợi thế accuracy–cost rõ nhất của mô hình.

![Accuracy–token frontier with learned and fixed policies](../results/darc_qwen38_fulltree_297/figures/report_jpg/02_accuracy_token_frontier.jpg)

### 2.4. Verification cost và token efficiency

![Chi phí và hiệu suất token, gồm fixed controls](../results/darc_qwen38_fulltree_297/figures/report_jpg/03_cost_efficiency.jpg)

Tại full budget, DARC vừa chính xác hơn vừa dùng ít tokens hơn mọi prior learned
controller được so sánh:

- so với LatentGate: `+1.57 pp`, tiết kiệm `2.40M` tokens (`59.7%`);
- so với SeVRA: `+2.24 pp`, tiết kiệm `2.36M` tokens (`59.4%`);
- so với VOI budget: `+2.36 pp`, tiết kiệm `2.28M` tokens (`58.5%`).

Nếu chuẩn hóa theo gain so với `SSS`, DARC tạo khoảng `18.0 pp` accuracy gain trên
mỗi `1M` Teacher tokens, so với khoảng `6.6–6.9 pp/1M` của learned baselines cũ.
Fixed CP3 vẫn nhỉnh hơn ở `18.7 pp/1M`, còn `SVV` đạt `10.3 pp/1M`.

### 2.5. Chất lượng các Teacher interventions

![Helpful, Harmful và No-change, gồm fixed controls](../results/darc_qwen38_fulltree_297/figures/report_jpg/04_intervention_quality.jpg)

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
- [Full-8 integrity audit](../results/darc_qwen38_fulltree_297/integrity.json)
- [Dashboard dữ liệu chi tiết và oracle theo Teacher](../results/darc_qwen38_paper_baselines/figures/qwen38_297_dataset_overview.jpg)
- [Accuracy với fixed controls](../results/darc_qwen38_fulltree_297/figures/report_jpg/01_accuracy_full_budget.jpg)
- [Accuracy–token frontier với fixed controls](../results/darc_qwen38_fulltree_297/figures/report_jpg/02_accuracy_token_frontier.jpg)
- [Script tạo JPG](../scripts/plot_darc_297_baseline_figures.py) chạy với `--presentation` để tái tạo các hình mới trong hai báo cáo.

## 3. Direct Solve và DARC trên 403 task

Cohort mở rộng gồm 75 HumanEval, 72 LiveCodeBench và 256 BigCodeBench. DARC dùng 5-fold OOF theo task với CP3 anchor, báo cáo trung bình 3 seed. DARC và SSV ở mốc matched cap dùng cùng trần 1,545,462 Teacher tokens, bằng lượng Teacher thực dùng của Direct Solve. Các cột token ghi mức thực dùng và đã tính reasoning trong Teacher output. Total cộng thêm Student trên đường đi đã chọn.

| Policy | Correct / 403 | Accuracy | Student tokens | Teacher tokens | Total tokens | Tokens per correct |
|---|---:|---:|---:|---:|---:|---:|
| SSS | 156 | 38.71% | 1,044,791 | 0 | 1,044,791 | 6,697 |
| Direct Solve | 240 | 59.55% | 0 | 1,545,462 | 1,545,462 | 6,439 |
| SSV | 251 | 62.28% | 1,044,791 | 2,081,219 | 3,126,010 | 12,454 |
| SVV | 253 | 62.78% | 1,204,438 | 3,880,889 | 5,085,327 | 20,100 |
| VVV | 248 | 61.54% | 1,394,834 | 5,783,222 | 7,178,056 | 28,944 |
| DARC Full-Tree (matched cap) | 223.33 | 55.42% | 1,055,045 | 1,519,172 | 2,574,217 | 11,526 |
| DARC Full-Tree (50% cap) | 240.67 | 59.72% | 1,059,293 | 1,951,290 | 3,010,582 | 12,509 |
| DARC Full-Tree (full cap) | 240.67 | 59.72% | 1,059,777 | 1,955,503 | 3,015,280 | 12,529 |
| SSV (matched cap) | 225.67 | 56.00% | 1,044,791 | 1,517,952 | 2,562,743 | 11,356 |
| Full-8 offline oracle | 289 | 71.71% | 1,112,489 | 753,074 | 1,865,563 | 6,455 |

Ở matched cap, chênh lệch của DARC so với Direct Solve là -4.14 điểm phần trăm và +66.6% tổng tokens. Ở full cap, chênh lệch của DARC so với SSV là -2.56 điểm phần trăm và -3.5% tổng tokens.

Ở cùng trần với SSV, DARC chênh -0.58 điểm phần trăm (CI 95% [-1.65, +0.50]). Đánh giá dùng OOF nội bộ trên 403 task. Tổng tokens chưa gồm chi phí encoder/controller.

**Full-8 Oracle** giải được **289/403 task (71.71%)** bằng cách dùng kết quả benchmark để chọn nhánh đúng rẻ nhất theo Teacher tokens. Trong đó 133 task được cứu so với SSS. Oracle là cận trên quan sát được của tám nhánh workflow. Direct Solve được đánh giá riêng.

![So sánh accuracy và chi phí token trên 403 task](../results/darc_qwen38_direct_solve_503_gpu2/report/matched_403_accuracy_total_tokens.jpg)

[Bảng đầy đủ và khoảng tin cậy paired](../results/darc_qwen38_direct_solve_503_gpu2/report/qwen38_matched_403_token_accounting.md)
