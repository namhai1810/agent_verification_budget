# Phần I — Từ Phase 1 đến audit Qwen3.8 trên 210 task

**Khởi tạo ngày 24/10/2026.** Bản lịch sử này theo dõi các thí nghiệm từ Phase 1 đến hết audit Qwen3.8 trên cohort 210 task.

**Dataset:** HumanEval, LiveCodeBench v6 và BigCodeBench.

**Đọc tiếp:** [Phần II — 22/11/2026, mở rộng Qwen3.8 lên 297 task và benchmark các controller](final_report_221126.md).

**Đường đọc khi trình bày:** [CBV-Bench và mở rộng dữ liệu](#27-cbv-bench-full-scale-và-train-level-2-extension) → [DARC v0.5 và chẩn đoán chi phí](#30-darc-v05--conservative-budget-aware-offline-rl-sau-budget-state-fix) → [tương tác downstream trên 210 task](#34-qwen38-downstream-interaction-audit-trên-210-full-8-tasks) → [benchmark 297 task](final_report_221126.md).

> Báo cáo này được tổng hợp trực tiếp từ các JSONL records và run-specific reports. Các lần lặp `R=3` chỉ được dùng để kiểm tra tính tái lập, không được tính như ba tập task độc lập.

> Preview giữ các dashboard, sơ đồ và hình chẩn đoán đã nhúng. Các hình so sánh bổ sung được đặt cạnh kết quả tương ứng.

![Dashboard kết quả](../results/final_report_241026/previews/01_final_results_dashboard_cfc764a186.jpg)

## 1. Tóm tắt điều hành

Hệ thống so sánh hai nhánh bắt cặp tại ba checkpoint của workflow Planner → Coder → Reviewer:

- **SKIP:** giữ nguyên artifact tại checkpoint.
- **VERIFY:** gọi Teacher để kiểm tra và có thể sửa artifact.
- Hai nhánh tiếp tục với cùng decoding settings và được đánh giá bằng cùng hidden HumanEval tests.
- Hiệu ứng của verification được định nghĩa là `delta = Y_VERIFY - Y_SKIP`.

Kết quả held-out trên 139 tasks paired-complete:

| Chỉ số | Kết quả |
|---|---:|
| Baseline/paired SKIP pass | 113/139 = **81.3%** |
| VERIFY pass | 353/417 = **84.7%** |
| SKIP pass | 339/417 = **81.3%** |
| Helpful interventions | **19/417 = 4.6%** |
| Harmful interventions | **5/417 = 1.2%** |
| Unchanged outcomes | **393/417 = 94.2%** |
| Net gain | **+14/417 = +3.4 percentage points** |
| Teacher artifact changes | **101/417 = 24.2%** |
| Pipeline generation failures | **1/140 = 0.7%** |

Kết luận chính: Teacher verification tạo ra lợi ích dương trên held-out set. Tuy nhiên, lợi ích tập trung ở một số task, 76.2% các artifact được Teacher sửa không làm thay đổi binary outcome, và critic hiện chưa đủ tốt để routing chính xác.

## 2. Cấu hình hệ thống

| Thành phần | Cấu hình |
|---|---|
| Child model | `Qwen/Qwen2.5-Coder-7B-Instruct-AWQ` |
| Child roles | Planner, Coder, Reviewer |
| Child endpoint | vLLM OpenAI-compatible, `127.0.0.1:8011` |
| Teacher model | `Qwen/Qwen2.5-Coder-32B-Instruct-AWQ` |
| Teacher endpoint | vLLM OpenAI-compatible, `127.0.0.1:8012` |
| Critic | `deterministic-local-critic-v1`, heuristic local |
| GPU | Physical GPU 2, RTX 5880 Ada 48 GB |
| Decoding | `temperature=0.0`, `top_p=1.0` |
| Structured output | JSON Schema + Pydantic validation |
| Evaluator isolation | Landlock + seccomp; filesystem/network/process escape denied |
| Dataset selection | Shuffle seed `20261024`; dev offset 0/count 24; held-out offset 24/count 140 |

### Luồng baseline

```text
HumanEval problem
      │
      ▼
Planner ──CP1──► Coder ──CP2──► Reviewer ──CP3──► sandbox evaluation
```

### Luồng paired intervention tại mỗi checkpoint

```text
Restored checkpoint artifact
       ├── SKIP ─────────────────────────► downstream agents ─► evaluate
       └── Teacher verify/correct ───────► downstream agents ─► evaluate

delta = pass(VERIFY) - pass(SKIP)
```

Mỗi pair chỉ can thiệp tại **một** checkpoint. Đây không phải luồng gọi Teacher liên tiếp ở cả CP1, CP2 và CP3 trên cùng trajectory.

## 3. Những cải thiện đã thực hiện

### 3.1 Tách model và cấu hình thực nghiệm

- Tách Child 7B và Teacher 32B thành hai vLLM endpoints.
- Đưa tên model, endpoint, seed, temperature, token limit và prompt version vào YAML config.
- Dùng task selection seed cố định để dev/held-out không trùng nhau.
- Thêm `task_offset` để giữ 24 tasks đầu làm development và 140 tasks còn lại làm held-out.

### 3.2 Nâng Teacher prompt từ v1 lên v2

Prompt v1 dùng policy verification chung. Prompt v2 bổ sung:

- Tự suy ra contract từ đề bài và public examples.
- Xem plan, code và review trước đó là nguồn có thể sai, không phải ground truth.
- Tôn trọng literal task specification, kể cả khi khác bài toán “quen thuộc”.
- Không phát minh requirement hoặc hidden test.
- Nếu artifact đúng, giữ nguyên thay vì rewrite theo style.
- Nếu sai, sửa tối thiểu và có căn cứ.
- Guidance riêng cho CP1/CP2/CP3 và mô tả downstream còn lại sau checkpoint.

Kết quả trên cùng 24-task dev set tăng từ net `0/72` với v1 lên `+1/72` với v2.

### 3.3 Độ bền vận hành

- Append-only JSONL logs cho manifest, baseline, checkpoints, invocations, evaluations, pairs và events.
- Resume theo content-derived run/pair ID, không chạy lại các completed records.
- Progress bar hiển thị calls, baselines, pairs, evaluations, errors, warnings, elapsed và ETA.
- Tự phát hiện mismatch giữa model-declared `changed` và artifact diff; dùng derived diff làm giá trị chính thức.
- Tách log theo `task_offset` để các split không ghi lẫn nhau.
- Kiểm tra API readiness của cả Child và Teacher trước khi chạy.

### 3.4 An toàn evaluation

- Generated code chạy trong Landlock + seccomp sandbox.
- Chặn filesystem, network và process escape.
- Timeout và memory limit được cấu hình cho mỗi evaluation.

## 4. Ma trận thí nghiệm đã chạy

| Giai đoạn | Prompt | Tasks | Repetitions | Pairs | Helpful | Harmful | Net | Ghi chú |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Mock smoke test | v1 | 4 | 1 | 12 | — | — | — | Kiểm tra pipeline, không dùng kết luận model |
| Real pilot đầu, chưa hoàn tất | v1 | 24 dự kiến | 1 | 60 hoàn tất | 0 | 1 | -1 | Phát hiện thiếu resume/progress robustness; loại khỏi comparison chính |
| Dev hoàn chỉnh | v1 | 24 | 1 | 72 | 1 | 1 | **0** | Baseline trước prompt improvement |
| Dev hoàn chỉnh | v2 | 24 | 1 | 72 | 2 | 1 | **+1** | Thêm rescue `HumanEval/26` tại CP1 |
| Stability check | v2 | 24 | 3 | 216 | 6 | 3 | **+3** | Ba repetitions tái tạo đúng 2 helpful/1 harmful; không độc lập |
| Held-out | v2 | 140 attempted / 139 complete | 1 | 417 | 19 | 5 | **+14** | Một generation failure tại `HumanEval/38` |

Run IDs dùng trong phân tích:

- v1 dev: `h1_phase1_qwen25_gpu2-b08c6b8c6d-2af13ca7b2`
- v2 dev R=1: `h1_phase1_qwen25_gpu2-72700d2d7f-f68c87f537`
- v2 dev R=3: `h1_phase1_qwen25_gpu2-79205f0481-f68c87f537`
- v2 held-out: `h1_phase1_qwen25_gpu2-09092ebd5e-d03859f54f`

## 5. Kết quả held-out chi tiết

### 5.1 Hiệu ứng theo checkpoint

| Checkpoint | SKIP | VERIFY | Helpful | Harmful | Net | Delta |
|---|---:|---:|---:|---:|---:|---:|
| CP1 — Plan | 113/139 | 115/139 | 5 | 3 | +2 | **+1.4 pp** |
| CP2 — Code | 113/139 | 118/139 | 6 | 1 | +5 | **+3.6 pp** |
| CP3 — Final review | 113/139 | 120/139 | 8 | 1 | +7 | **+5.0 pp** |

CP3 có effect size quan sát lớn nhất trên held-out set. Điều này đảo ngược ranking của 24-task dev pilot, nơi CP1 đứng đầu. Kết quả cho thấy không nên chọn checkpoint chỉ dựa trên pilot nhỏ.

### 5.2 Khi Teacher thực sự sửa artifact

Trong 101 artifact changes:

| Outcome sau sửa | Count | Tỷ lệ trên changes |
|---|---:|---:|
| Helpful | 19 | **18.8%** |
| Không đổi binary outcome | 77 | **76.2%** |
| Harmful | 5 | **5.0%** |

Teacher có precision dương nhưng còn sửa thừa. Việc thêm một acceptance gate hoặc confidence/calibration layer có tiềm năng giảm 5 harmful cases mà vẫn giữ phần lớn rescue cases.

### 5.3 Critic và routing

| Metric | Dev 24 | Held-out 139 |
|---|---:|---:|
| Risk–delta Pearson correlation | 0.032 | 0.223 |
| Highest-risk policy gain, earliest tie-break | +4.2 pp | +1.4 pp |
| Offline-oracle mean delta | +8.3 pp | +8.6 pp |
| Maximum-risk ties ảnh hưởng lựa chọn | 2/24 | 11/139 |

Critic có tín hiệu dương nhẹ trên held-out nhưng score vẫn quá rời rạc. Audit sau Phase 1 xác định con số legacy `134/139` đã gộp tie ở maximum risk **hoặc** maximum observed Delta; nó không phải số risk-ranking ties. Có 136/139 tasks lặp ít nhất một risk score, nhưng chỉ 11/139 ties tại maximum risk thực sự có thể đổi lựa chọn. `HumanEval/93` helpful và `HumanEval/137` harmful đều từng nhận risk `0.15`, nên critic hiện chưa phân biệt tốt “Teacher sẽ cứu” với “Teacher sẽ phá”.

## 6. Tổng hợp dev + held-out

Để tránh pseudo-replication, phần này chỉ ghép hai run `R=1`: 24 dev tasks và 139 held-out tasks paired-complete. Run `R=3` bị loại khỏi tổng hợp.

| Metric | Combined R=1 |
|---|---:|
| Analyzable tasks | 163 |
| Paired interventions | 489 |
| SKIP pass | 396/489 = **81.0%** |
| VERIFY pass | 411/489 = **84.0%** |
| Helpful / harmful | **21 / 6** |
| Net gain | **+15/489 = +3.1 pp** |

Nếu tính `HumanEval/38` generation failure là failure của toàn pipeline, baseline trên toàn bộ 164 tasks là `132/164 = 80.5%`. Task đó không có đủ checkpoint artifacts nên không thể đưa vào paired effect estimate.

Theo checkpoint trên 163 analyzable tasks:

| Checkpoint | Helpful | Harmful | Net | Delta |
|---|---:|---:|---:|---:|
| CP1 | 6 | 3 | +3 | +1.8 pp |
| CP2 | 7 | 2 | +5 | +3.1 pp |
| CP3 | 8 | 1 | +7 | +4.3 pp |

## 7. Case studies từ artifact logs

![Các can thiệp helpful và harmful](../results/final_report_241026/previews/02_teacher_intervention_case_studies_710ef7b35c.jpg)

### 7.1 Helpful — `HumanEval/26`, CP1

Plan ban đầu hiểu sai “remove duplicates” thành giữ một occurrence của mỗi value. Teacher đổi sang đếm frequency và chỉ giữ các value có `count == 1`. Coder downstream làm theo plan mới và outcome chuyển `FAIL → PASS`.

### 7.2 Helpful — `HumanEval/93`, CP2

Code ban đầu shift vowel nhưng quên đảo case:

```python
result.append(shifted_vowels[char])
```

Teacher sửa thành:

```python
result.append(shifted_vowels[char].swapcase())
```

Outcome chuyển `FAIL → PASS`.

### 7.3 Helpful — `HumanEval/19`, CP3

Final reviewer artifact gọi `num_map.inverse`, trong khi Python dictionary không có API này. Teacher tạo reverse mapping bằng `{v: k for k, v in num_map.items()}` và outcome chuyển `FAIL → PASS`.

### 7.4 Harmful — `HumanEval/137`, CP2

Code SKIP so sánh numeric value sau normalization nhưng trả về input gốc, ví dụ giữ chuỗi `"1,5"`. Teacher cố “preserve original” nhưng biến được gọi là `original_a` thực tế đã bị normalize thành `"1.5"`; output representation bị thay đổi và outcome chuyển `PASS → FAIL`.

Đây là failure mode quan trọng: Teacher xác định đúng loại invariant cần bảo vệ nhưng implementation của chính correction lại vi phạm invariant đó.

## 8. Phân tích thống kê

Trên 417 held-out pairs, có 19 helpful và 5 harmful discordant outcomes. McNemar/sign exact test nếu tạm coi mỗi task–checkpoint là độc lập cho `p ≈ 0.0066`.

Theo từng checkpoint:

| Checkpoint | Helpful | Harmful | Exact p-value |
|---|---:|---:|---:|
| CP1 | 5 | 3 | 0.727 |
| CP2 | 6 | 1 | 0.125 |
| CP3 | 8 | 1 | 0.039 |

Cần thận trọng với các con số này:

- Ba checkpoint của cùng một task có tương quan.
- CP3 `p=0.039` là uncorrected; Bonferroni cho ba checkpoint cho khoảng `0.117`.
- Combined R=1 có 21 helpful/6 harmful, exact paired `p ≈ 0.0059`, nhưng vẫn cần task-cluster bootstrap hoặc cluster-robust inference.
- R=3 dùng `temperature=0.0`; ba repetitions tạo outcome giống nhau hoàn toàn và không tăng effective sample size gấp ba.

Kết luận phù hợp là **có tín hiệu verification benefit đáng kể**, nhưng chưa đủ để tuyên bố checkpoint-optimal policy cuối cùng.

## 9. Lỗi, warnings và tính toàn vẹn dữ liệu

### 9.1 `HumanEval/38` generation failure

Coder bị rơi vào chuỗi escape/newline lặp lại. Cả hai API attempts chạm đúng `max_output_tokens=1600`, tạo JSON prefix chưa đóng và phát sinh:

```text
JSONDecodeError: Unterminated string starting at: line 2 column 11
```

Run vì vậy có:

- 140 tasks attempted.
- 139 completed baselines.
- 417/420 completed pairs.
- 973/980 evaluations.
- 2,087 recorded invocations thay vì 2,100 planned records.

Không được impute paired outcome cho task này. Trong reporting toàn-system có thể tính đây là một pipeline failure; trong causal paired analysis phải ghi là missing/non-analyzable.

### 9.2 Consistency warnings

Held-out run có 40 warnings:

- 29 Reviewer `changed` mismatches.
- 11 Teacher `changed` mismatches.

Pipeline so sánh artifact/code thực tế và dùng `derived_value`, nên các warnings không làm sai helpful/harmful counts. Tuy nhiên, warning rate cho thấy self-reported metadata của model không nên được dùng trực tiếp.

### 9.3 Compute usage

Held-out partial-complete run ghi nhận:

- 417 Teacher invocations.
- 684,881 Teacher tokens.
- Mean Teacher latency khoảng 6.39 giây.
- Khoảng 1.95 triệu total logged tokens trên mọi role.
- Wall time khoảng 1 giờ 22 phút.
- Configured API cost bằng 0 vì model self-hosted; GPU time và điện năng chưa được quy đổi thành USD.

## 10. Kết luận nghiên cứu

Các kết quả hiện tại ủng hộ ba kết luận:

1. **Teacher verification có giá trị downstream thực:** held-out paired pass rate tăng khoảng 3.4 pp, với 19 helpful so với 5 harmful.
2. **Vị trí verification quan trọng:** CP3 tốt nhất trên held-out, dù CP1 tốt nhất trên dev pilot. Checkpoint selection cần đánh giá trên held-out data, không chọn theo 24-task pilot.
3. **Routing là bottleneck tiếp theo:** offline oracle đạt +8.6 pp trong khi highest-risk heuristic với earliest tie-break chỉ đạt +1.4 pp. Cải thiện critic/acceptance gate có khả năng đem lại nhiều giá trị hơn chỉ thay Teacher model ngay lập tức.

## 11. Đề xuất thí nghiệm tiếp theo tại thời điểm kết thúc Phase 1

Ưu tiên theo thứ tự:

1. Thêm task-cluster bootstrap confidence intervals và McNemar exact statistics vào report generator.
2. Thêm acceptance gate để Teacher chỉ được áp dụng correction khi contract evidence đủ mạnh.
3. Cải thiện critic để có score liên tục hơn và giảm ranking ties.
4. Đóng băng prompt v2/pipeline, sau đó A/B Teacher hiện tại với model Teacher mới trên cùng split và seeds.
5. Tách rõ ba metric: rescue rate trên SKIP failures, damage rate trên SKIP passes, và beneficial precision trên Teacher changes.
6. Xử lý structured-output degeneration bằng bounded retry có corrective feedback; báo generation failure như một metric chính thức.

Không nên tune thêm trên 140-task held-out set rồi tiếp tục gọi nó là held-out. Nếu thay critic, prompt hoặc acceptance rule dựa trên kết quả này, cần tạo một test set mới hoặc báo rõ đây đã trở thành development evidence.

## 12. Artifact và log inventory

### Báo cáo và hình

- Dashboard: [`results/final_report_241026/final_results_dashboard.png`](../results/final_report_241026/final_results_dashboard.png)
- Case studies: [`results/final_report_241026/teacher_intervention_case_studies.png`](../results/final_report_241026/teacher_intervention_case_studies.png)
- Experiment summary CSV: [`results/final_report_241026/experiment_summary.csv`](../results/final_report_241026/experiment_summary.csv)
- Script tái tạo hình: [`scripts/build_final_report_241026.py`](../scripts/build_final_report_241026.py)

### Run-specific reports

- Prompt v1 dev: [`results/reports/h1_phase1_qwen25_gpu2-b08c6b8c6d-2af13ca7b2/summary.md`](../results/reports/h1_phase1_qwen25_gpu2-b08c6b8c6d-2af13ca7b2/summary.md)
- Prompt v2 dev R=1: [`results/reports/h1_phase1_qwen25_gpu2-72700d2d7f-f68c87f537/summary.md`](../results/reports/h1_phase1_qwen25_gpu2-72700d2d7f-f68c87f537/summary.md)
- Prompt v2 dev R=3: [`results/reports/h1_phase1_qwen25_gpu2-79205f0481-f68c87f537/summary.md`](../results/reports/h1_phase1_qwen25_gpu2-79205f0481-f68c87f537/summary.md)
- Prompt v2 held-out: [`results/reports/h1_phase1_qwen25_gpu2-09092ebd5e-d03859f54f/summary.md`](../results/reports/h1_phase1_qwen25_gpu2-09092ebd5e-d03859f54f/summary.md)

### Console logs

- 24-task R=1 runs: [`results/logs/phase1_24x1_console.log`](../results/logs/phase1_24x1_console.log)
- 24-task R=3 stability run: [`results/logs/phase1_24x3_console.log`](../results/logs/phase1_24x3_console.log)
- Held-out run: [`results/logs/phase1_offset24_140x1_console.log`](../results/logs/phase1_offset24_140x1_console.log)

### Append-only source records

- `results/manifests.jsonl`
- `results/baseline.jsonl`
- `results/checkpoint_states.jsonl`
- `results/intervention_pairs.jsonl`
- `results/llm_invocations.jsonl`
- `results/evaluations.jsonl`
- `results/events.jsonl`

## 13. Tái tạo visualization

```bash
cd /home/llm/hainn/hainn/agent_verification_budget
conda activate agent_verify
python scripts/build_final_report_241026.py
```

Các hình và CSV sẽ được tạo lại trong `results/final_report_241026/`. Các biểu đồ định lượng được tính từ run-specific `h1_analysis.csv`; ba case-study annotations là snapshot có chủ đích của artifact logs.

---

# Phần bổ sung Phase 2 — Train Downstream Verification Value Predictor

> Phần này ghi lại **những thay đổi đã thực hiện, mục đích của từng thay đổi và intended flow**. Mục tiêu là để khi đọc lại có thể phân biệt rõ thiết kế dự kiến, cách evaluation thực sự hoạt động và kết quả thu được. Phase 2 chỉ dùng dữ liệu Phase 1 đã lưu; không gọi lại Student, Teacher hoặc HumanEval evaluator.

## 14. Vì sao chuyển sang Phase 2

Phase 1 cho thấy hai tín hiệu đồng thời:

1. Teacher có thể cải thiện kết quả cuối, nhưng phần lớn verification không đổi binary outcome.
2. Local heuristic risk không đủ khả năng xác định checkpoint nào có downstream value. Offline Oracle tốt hơn nhiều, nhưng Oracle biết trước outcome nên không thể triển khai.

Vì vậy thay đổi trọng tâm từ câu hỏi **“artifact hiện tại có lỗi không?”** sang:

> **“Nếu gọi Teacher tại checkpoint hiện tại, xác suất final success tăng bao nhiêu so với SKIP?”**

Mục tiêu Phase 2 không phải thay Teacher hoặc sửa workflow Planner–Coder–Reviewer. Mục tiêu là học một routing signal dùng trước verification:

```text
Q_skip   = P(final success | state hiện tại, SKIP)
Q_verify = P(final success | state hiện tại, VERIFY)
Delta_pred = Q_verify - Q_skip
```

## 15. Những thay đổi đã implement và mục đích

| Thay đổi | File chính | Mục đích |
|---|---|---|
| Leakage-safe data extraction | `src/agent_verify/analysis/phase2_data.py` | Chỉ tạo feature quan sát được trước verification; giữ label và task ID ngoài model input |
| Static artifact analysis | `phase2_data.py` | Trích syntax, AST depth, branches, loops, entry point, artifact length và metadata mà không chạy code |
| Two-head value predictor | `src/agent_verify/analysis/phase2_models.py` | Học riêng `Q_skip` và `Q_verify`, sau đó lấy hiệu để dự đoán intervention value |
| Metadata-only Logistic | `phase2_models.py` | Control baseline để đo semantic text có thực sự đóng góp hay không |
| TF-IDF Logistic | `phase2_models.py` | Mô hình chính, ưu tiên bias thấp và regularization vì chỉ có 417 pairs |
| SVD + HistGradientBoosting | `phase2_models.py` | Kiểm tra quan hệ phi tuyến giữa semantic representation và metadata |
| Nested GroupKFold | `phase2_models.py` | Tune hyperparameter/threshold mà không nhìn outer held-out fold |
| Sequential budget controller | `src/agent_verify/analysis/phase2.py` | Ra quyết định CP1→CP2→CP3, tối đa một Teacher call, cho phép SKIP cả ba |
| Paired offline policy evaluation | `phase2.py` | Dùng đúng counterfactual đã lưu tại checkpoint được chọn, không chạy inference lại |
| Task-level paired bootstrap | `phase2.py` | Tính CI mà vẫn giữ ba checkpoints cùng task phụ thuộc lẫn nhau |
| Leakage/controller unit tests | `tests/test_phase2_offline.py` | Bắt lỗi task leakage, post-treatment feature leakage và nhiều hơn một call/task |
| Reproduction environment | `pyproject.toml`, `scripts/train_phase2.py` | Pin `scikit-learn==1.7.2` và cung cấp entry point tái lập |

### Những feature được phép dùng

- HumanEval public task description; không dùng task ID làm feature.
- Checkpoint index, role và số downstream stages còn lại.
- Current artifact và preceding artifacts đã tồn tại tại thời điểm quyết định.
- Local heuristic risk.
- Static code/plan indicators và remaining verification budget.

### Những feature bị cấm

- `Y_skip`, `Y_verify`, observed Delta.
- Teacher-corrected artifact, verdict hoặc explanation.
- Final implementation và future checkpoint artifacts.
- Private HumanEval tests hoặc evaluator output.
- Task ID như một feature dự đoán.

## 16. Intended training flow

[Figure — Phase 2 training flow](../results/final_report_241026/previews/03_phase2_training_flow_5e9dd01962.jpg)

Flow thực tế:

1. Nạp 417 paired records và khớp với 139 baseline task trajectories.
2. Tạo pre-verification features tại từng CP.
3. Outer GroupKFold chia theo `task_id`; cả CP1/CP2/CP3 của một task luôn nằm cùng fold.
4. Trong outer-train, inner 4-fold GroupKFold chọn hyperparameters và `Delta_pred` threshold.
5. Fit hai heads trên toàn outer-train.
6. Predict `Q_skip/Q_verify` cho outer-held-out tasks.
7. Ghép năm fold thành 1,251 OOF rows cho ba models.
8. Simulate controller tuần tự và dùng stored paired outcome tại checkpoint đã chọn.
9. Task-level paired bootstrap 20,000 lần để so sánh policies.

Điểm quan trọng: `final_model.joblib` được fit trên toàn bộ 139 tasks để phục vụ sử dụng sau này, nhưng **không được dùng để tính OOF metrics**. Mọi con số trong bảng Phase 2 đến từ held-out prediction của outer folds.

### Intended online controller

```text
CP1 state
  ├─ Delta_pred > threshold và còn budget? ─► VERIFY ─► stop routing
  └─ không ─► CP2 state
                ├─ Delta_pred > threshold? ─► VERIFY ─► stop routing
                └─ không ─► CP3 state
                              ├─ Delta_pred > threshold? ─► VERIFY
                              └─ không ─► SKIP all
```

Controller không được xem risk/prediction của checkpoint tương lai trước khi quyết định checkpoint hiện tại. Policy `Highest Risk (offline lookahead)` vẫn được giữ trong CSV nhưng được ghi rõ là diagnostic, không phải deployable baseline.

## 17. Quá trình training của ba model

![Phase 2 model training diagnostics](../results/final_report_241026/previews/04_phase2_model_training_diagnostics_ce52b5b490.jpg)

Ba model được chọn vì ba mục đích khác nhau:

| Model | Input | Vai trò trong nghiên cứu |
|---|---|---|
| Metadata-only Logistic | Numeric/static metadata | Đo baseline không có semantic text |
| Ours Logistic | TF-IDF task/artifacts + metadata | Main small-data model; dễ regularize và diễn giải |
| Ours Boosting | TF-IDF→SVD + metadata | Kiểm tra nonlinear interactions với dense representation |

Mỗi model có hai classifiers dùng cùng pre-verification encoder:

- Head SKIP học từ `Y_skip`.
- Head VERIFY học từ `Y_verify`.
- Controller dùng hiệu hai probability heads, không trực tiếp train trên task ID hoặc Oracle choice.

Threshold khác nhau giữa các outer folds vì được tune độc lập trong inner validation. Đây là biểu hiện của sample nhỏ và intervention signal thưa, không nên hiểu threshold của một fold là giá trị universal.

## 18. Kết quả Phase 2

[Figure — Phase 2 policy comparison](../results/final_report_241026/previews/05_policy_comparison_b48c2ca073.jpg)

[Figure — Phase 2 accuracy versus cost](../results/final_report_241026/previews/06_accuracy_vs_cost_1de8119857.jpg)

| Method | Accuracy | Gain vs Never | Teacher calls | Teacher tokens | Helpful / Harmful |
|---|---:|---:|---:|---:|---:|
| Never Verify | 81.29% | +0.00 pp | 0 | 0 | 0 / 0 |
| Local Risk Controller | 82.73% | +1.44 pp | 7 | 11,817 | 2 / 0 |
| Metadata-only Logistic | 82.73% | +1.44 pp | 48 | 79,108 | 2 / 0 |
| **Ours Logistic** | **83.45%** | **+2.16 pp** | **65** | **103,355** | **3 / 0** |
| Ours Boosting | 82.73% | +1.44 pp | 87 | 136,577 | 3 / 1 |
| Always Verify CP3 | **86.33%** | **+5.04 pp** | 139 | 252,062 | 8 / 1 |
| Offline Oracle | 89.93% | +8.63 pp | 12 | 20,529 | 12 / 0 |

Paired comparisons:

- Ours Logistic − Always CP3: **−2.88 pp**, 95% CI **[−6.47, 0.00]**.
- Ours Boosting − Always CP3: **−3.60 pp**, 95% CI **[−8.63, +0.72]**.
- Ours Logistic − Local Risk: **+0.72 pp**, 95% CI **[−1.44, +2.88]**.
- Ours Boosting − Local Risk: **0.00 pp**, 95% CI **[−3.60, +3.60]**.

Ours Logistic giảm 74/139 Teacher calls, tương đương **53.2%**, và giảm khoảng **59.0% Teacher tokens** so với Always CP3. Tuy nhiên, point accuracy thấp hơn 2.88 pp và CI chạm 0; dữ liệu hiện tại chưa đủ để tuyên bố giữ nguyên accuracy.

### Predictor quality

| Predictor | Delta Pearson | Delta Spearman | Helpful AUROC | Helpful AP |
|---|---:|---:|---:|---:|
| Local Risk heuristic | 0.223 | 0.065 | 0.610 | 0.125 |
| Metadata-only Logistic | 0.126 | 0.077 | 0.598 | 0.098 |
| Ours Logistic | 0.142 | 0.102 | 0.592 | 0.083 |
| Ours Boosting | −0.014 | 0.019 | 0.487 | 0.048 |

Kết quả âm tính quan trọng: semantic predictors chưa dự đoán intervention benefit tốt hơn Local Risk theo Pearson hoặc Helpful AP. Logistic có policy accuracy cao hơn Local Risk 0.72 pp chủ yếu nhờ threshold/routing behavior, không phải vì đã học được Delta ranking mạnh.

## 19. Ý nghĩa của thay đổi và intended next step

### Những gì Phase 2 đã xác nhận

- Pipeline train/evaluate chống task leakage hoạt động và tái lập được.
- Có thể giảm mạnh Teacher calls bằng controller tuần tự.
- Phân tách `Q_skip/Q_verify` cho phép biểu diễn đúng câu hỏi decision value.
- OOF policy evaluation cho phép so sánh công bằng với Never/Always/Local Risk trên cùng tasks.

### Những gì Phase 2 chưa đạt được

- Learned predictor chưa vượt Always CP3 về final accuracy.
- Semantic features chưa tốt hơn heuristic risk về benefit ranking.
- Boosting không giúp và có một harmful selected intervention.
- Chỉ 19 helpful và 5 harmful pairs khiến threshold/hyperparameter thay đổi đáng kể giữa folds.
- Tất cả evidence vẫn đến từ một benchmark và một cặp Child/Teacher models.

### Intent khi tiếp tục

Không tự động chuyển sang Phase 3. Bước hợp lý tiếp theo là mở rộng data trước khi tăng model complexity:

1. Thu thập thêm tasks/benchmarks và nhiều repeated interventions thực sự đa dạng.
2. Giữ một external test set chưa từng dùng trong H1/Phase 2.
3. Cân nhắc target trực tiếp theo intervention class hoặc doubly robust/off-policy formulation khi data đủ lớn.
4. Thêm uncertainty/calibration và abstention thay vì chỉ threshold point estimate.
5. Chỉ tiếp tục nếu learned controller thắng baseline mạnh như Always CP3 hoặc tạo Pareto improvement rõ ràng giữa accuracy và cost.

## 20. Phase 2 artifacts và cách tái tạo

- Full Phase 2 report: [`results/phase2/phase2_report.md`](../results/phase2/phase2_report.md)
- OOF predictions: [`results/phase2/out_of_fold_predictions.csv`](../results/phase2/out_of_fold_predictions.csv)
- Predictor metrics: [`results/phase2/predictor_metrics.csv`](../results/phase2/predictor_metrics.csv)
- Policy comparison: [`results/phase2/policy_comparison.csv`](../results/phase2/policy_comparison.csv)
- Fold selections: [`results/phase2/fold_selections.json`](../results/phase2/fold_selections.json)
- Model checkpoints: `results/phase2/model_checkpoints/`
- Training implementation: [`src/agent_verify/analysis/phase2.py`](agent_verify/analysis/phase2.py)
- Feature extraction: [`src/agent_verify/analysis/phase2_data.py`](agent_verify/analysis/phase2_data.py)
- Predictors/nested CV: [`src/agent_verify/analysis/phase2_models.py`](agent_verify/analysis/phase2_models.py)
- Visualization script: [`scripts/build_phase2_report_visuals.py`](../scripts/build_phase2_report_visuals.py)

Tái tạo Phase 2 và hình bổ sung:

```bash
cd /home/llm/hainn/hainn/agent_verification_budget
conda activate agent_verify

python results/phase2/train_predictor.py --output-dir results/phase2
python scripts/build_phase2_report_visuals.py
```

Validation sau thay đổi:

- Toàn bộ **22 unit tests** pass.
- Ruff lint pass.
- 1,251 OOF rows = 3 models × 417 checkpoint pairs.
- Mỗi model–task có đúng ba checkpoints trong cùng outer fold.
- Mỗi controller chọn không quá một verification cho mỗi task.
- Run manifest xác nhận không gọi LLM, Teacher hoặc evaluator trong Phase 2.

## 21. Tối ưu exploratory cho Phase 2

Mục tiêu của vòng này là kiểm tra xem Boosting yếu do family model hay do search space và routing policy còn quá đơn giản. Toàn bộ quá trình chỉ dùng 417 paired records đã có; không gọi lại Child, Teacher hoặc evaluator.

[Figure — Phase 2 optimization comparison](../results/final_report_241026/previews/07_optimization_comparison_3997ce9f2c.jpg)

### Những gì đã thay đổi và mục đích

| Thay đổi | Mục đích |
|---|---|
| Mở rộng Boosting từ 4 lên 45 cấu hình | Kiểm tra SVD dimension, tree capacity và L2 regularization kỹ hơn |
| Dùng ba ngưỡng riêng cho CP1/CP2/CP3 | Phản ánh verification sớm và muộn có downstream value khác nhau |
| Ràng buộc `threshold_CP1 ≥ threshold_CP2 ≥ threshold_CP3` | Chỉ spend budget sớm khi evidence mạnh; cho phép chờ checkpoint sau |
| Chọn config/ngưỡng trong inner 4-fold GroupKFold | Không dùng nhãn của outer-held-out task để ra quyết định |
| Đánh giá bằng 5-fold nested OOF + 20.000 task bootstraps | Giữ ba checkpoints cùng task trong một fold và đo uncertainty đúng đơn vị task |

Flow tối ưu:

```text
Outer train tasks
  └─ 4-fold inner GroupKFold
       ├─ 45 Boosting configurations
       ├─ 286 monotone checkpoint-threshold profiles
       └─ chọn accuracy cao nhất, rồi ưu tiên ít Teacher calls hơn
            └─ refit trên toàn outer-train
                 └─ predict outer-held-out tasks
                      └─ sequential controller: tối đa 1 VERIFY / task
```

### Kết quả

| Method | Accuracy | Gain vs Never | Teacher calls | Helpful / Harmful |
|---|---:|---:|---:|---:|
| Original Ours Logistic | 83.45% | +2.16 pp | 65 | 3 / 0 |
| Original Ours Boosting | 82.73% | +1.44 pp | 87 | 3 / 1 |
| **Optimized Boosting** | **84.89%** | **+3.60 pp** | **105** | **6 / 1** |
| Always Verify CP3 | 86.33% | +5.04 pp | 139 | 8 / 1 |

Optimized Boosting tăng **+2.16 pp** so với Boosting cũ và **+1.44 pp** so với Logistic cũ. So với Always CP3, nó thấp hơn **1.44 pp**, nhưng tiết kiệm **34 Teacher calls** và khoảng **70.429 Teacher tokens**.

Các paired intervals quan trọng:

- Optimized − Original Boosting: **+2.16 pp**, 95% CI **[−2.16, +7.19]**.
- Optimized − Local Risk: **+2.16 pp**, 95% CI **[−1.44, +5.76]**.
- Optimized − Always CP3: **−1.44 pp**, 95% CI **[−4.32, +1.44]**.

OOF predicted-Delta Pearson correlation tăng từ **−0.014** ở Boosting cũ lên **0.180**, nhưng vẫn thấp hơn Local Risk (**0.223**). Vì vậy phần tăng policy accuracy có vẻ đến đáng kể từ checkpoint-aware routing, chưa phải do model đã học một benefit ranking mạnh.

### Diễn giải khoa học

Đây là một **adaptive exploratory optimization trên cùng 139 tasks**, không phải independent validation. Point estimate tốt hơn nhưng mọi confidence interval so sánh với learned baselines đều chứa 0. Cấu hình được chọn cũng thay đổi nhiều giữa năm folds, phù hợp với việc chỉ có 19 helpful và 5 harmful checkpoint pairs.

Kết luận đúng ở thời điểm này:

- Pipeline tối ưu đã cải thiện point accuracy và predictor correlation.
- Chưa đủ bằng chứng thống kê để tuyên bố model tối ưu tốt hơn model cũ.
- Chưa vượt baseline mạnh Always CP3 về accuracy.
- Nên freeze specification hiện tại và test trên tasks/benchmark mới trước khi tune thêm.

### Artifacts và tái tạo

- Optimization report: [`results/phase2_optimization/optimization_report.md`](../results/phase2_optimization/optimization_report.md)
- Policy comparison: [`optimized_policy_comparison.csv`](../results/phase2_optimization/optimized_policy_comparison.csv)
- OOF predictions: [`optimized_oof_predictions.csv`](../results/phase2_optimization/optimized_oof_predictions.csv)
- Fold selections: [`fold_selections.json`](../results/phase2_optimization/fold_selections.json)
- Model checkpoints: `results/phase2_optimization/model_checkpoints/`
- Implementation: [`phase2_optimization.py`](agent_verify/analysis/phase2_optimization.py)
- CLI: [`optimize_phase2_models.py`](../scripts/optimize_phase2_models.py)

```bash
cd /home/llm/hainn/hainn/agent_verification_budget
conda activate agent_verify
python scripts/optimize_phase2_models.py --output-dir results/phase2_optimization
```

Validation sau tối ưu:

- Toàn bộ **23 unit tests** pass và Ruff lint pass.
- 417 OOF checkpoint rows thuộc đúng 139 tasks.
- Controller chọn đúng 105 calls và không task nào bị VERIFY quá một lần.
- Cả năm serialized fold models load thành công.
- Manifest xác nhận không gọi LLM, Teacher hoặc evaluator.

## 22. Phase 3 — LiveCodeBench v6, 100 task đầu sau recovery hoàn chỉnh

Mục tiêu của Phase 3 là kiểm tra Downstream-Aware Verification trên một benchmark mới hơn và khó hơn HumanEval, đồng thời giữ nguyên workflow `Planner → CP1 → Coder → CP2 → Reviewer → CP3`. Run này sử dụng 100 task được khóa trước bằng seed 42: 43 Easy, 52 Medium và 5 Hard; Student là Qwen2.5-Coder-7B-Instruct-AWQ và Teacher là Qwen2.5-Coder-32B-Instruct-AWQ.

> **Trạng thái cuối: COMPLETE.** Baseline đủ **100/100** và intervention pairs đủ **300/300**. Pair `LiveCodeBench/abc400_d`, CP3 từng thiếu vì output Teacher chạm context 4096; sau khi tăng context lên 8192 và resume đúng run ID, pair cuối đã hoàn thành. Các estimate CP1/CP2/CP3 dưới đây là task-complete.

![LiveCodeBench 100-task dashboard](../results/final_report_241026/previews/08_livecodebench_100_dashboard_342f5a0693.jpg)

### 22.1. Độ đầy đủ và recovery audit

| Checkpoint | Hoàn thành | Thiếu | Trạng thái |
|---|---:|---:|---|
| CP1 — Planner | 100/100 | 0 | Complete |
| CP2 — Coder | 100/100 | 0 | Complete |
| CP3 — Reviewer | 100/100 | 0 | Complete |
| **Tổng** | **300/300** | **0** | Có thể dùng cho downstream analysis |

Ở lần chạy đầu, 60 lỗi CP3 chủ yếu do Teacher trả `CodeArtifact` thay vì `ReviewArtifact`; CP2 còn thiếu một response. Sau khi tách response schema theo checkpoint và resume đúng run ID, pipeline phục hồi các pair thiếu mà không chạy lại những pair đã hoàn thành. Pair `abc400_d/CP3` sau đó được lấp bằng context 8192.

Event log vẫn giữ 62 `paired_intervention_failure` và 61 `teacher_verification_failure` lịch sử theo thiết kế append-only. Đây là audit trail của các lần thử cũ, không phải số pair còn thiếu. Trạng thái canonical nằm trong `intervention_pairs.jsonl` và hiện đủ 300 pair.

### 22.2. Baseline LiveCodeBench

| Nhóm | Correct / Total | Accuracy |
|---|---:|---:|
| Overall | 30/100 | **30.00%** |
| Easy | 24/43 | **55.81%** |
| Medium | 6/52 | **11.54%** |
| Hard | 0/5 | **0.00%** |
| AtCoder | 20/55 | 36.36% |
| LeetCode | 10/45 | 22.22% |

Baseline execution gồm 30 PASS, 58 FAIL, 8 RUNTIME_ERROR và 4 TIMEOUT. Khoảng cách Easy–Medium rất lớn, cho thấy distribution shift rõ so với HumanEval.

### 22.3. Verification effect theo checkpoint

| CP | Pairs | SKIP accuracy | VERIFY accuracy | Net gain | 95% task-bootstrap CI | Helpful / Harmful / No change |
|---:|---:|---:|---:|---:|---:|---:|
| CP1 | 100 | 30.00% | 30.00% | **0.00 pp** | [−5.00, +5.00] | 3 / 3 / 94 |
| CP2 | 100 | 30.00% | 37.00% | **+7.00 pp** | [+2.00, +13.00] | 8 / 1 / 91 |
| CP3 | 100 | 30.00% | 36.00% | **+6.00 pp** | [+2.00, +11.00] | 6 / 0 / 94 |

CP1 không tạo lợi ích ròng: ba helpful bị triệt tiêu bởi ba harmful. CP2 là checkpoint tốt nhất trên 100 task đầu, tăng bảy bài đúng và confidence interval không chứa 0. CP3 tăng sáu bài đúng, không có harmful. Toàn bộ net gain CP2/CP3 đến từ Easy; Medium và năm Hard task đầu không có cải thiện ròng.

Trong 300 pair có 17 helpful, 4 harmful và 279 no-change, tương ứng 5.67%, 1.33% và 93.00%. Mean paired Delta là **+4.33 pp**. Đây là trung bình counterfactual trên checkpoint-pairs, không phải accuracy của một policy triển khai.

### 22.4. Local Risk và H1

| CP | Risk support | Pearson risk–Delta | Spearman risk–Delta |
|---:|---|---:|---:|
| CP1 | Tất cả score = 0.20 | Không thể ranking | Không xác định |
| CP2 | 0.15 (45), 0.80 (54), 1.00 (1) | 0.009 | 0.005 |
| CP3 | 0.15 (45), 0.80 (54), 1.00 (1) | −0.027 | −0.028 |

CP1 hoàn toàn không ranking được task; CP2 và CP3 chỉ có ba mức risk và correlation với Delta gần 0. Kết quả tiếp tục ủng hộ động lực của H1: Local Error Risk hiện tại không đủ để biểu diễn Downstream Verification Value. Đây là evidence quan sát, không chứng minh một learned predictor chắc chắn generalize.

### 22.5. Chi phí thực tế

| Role | Calls | Tokens | Cumulative model latency |
|---|---:|---:|---:|
| Planner | 100 | 90,319 | 256.3 s |
| Coder | 300 | 326,208 | 734.6 s |
| Reviewer | 502 | 704,906 | 1,521.0 s |
| Teacher | 362 | 809,258 | 3,987.4 s |
| Local Critic | 300 | 384,680 | 0.1 s |
| **Tổng** | **1,564** | **2,315,371** | **6,499.4 s** |

Call count cao hơn canonical workflow vì bao gồm các lần recovery thất bại được giữ để audit. Giá USD bằng 0 vì hai model được phục vụ local qua vLLM.

### 22.6. Kết luận run 100 task

1. Baseline chỉ đạt 30%, chủ yếu nhờ Easy.
2. CP1 verification không có lợi ích ròng.
3. CP2 đạt +7 pp và CP3 đạt +6 pp; cả hai confidence interval đều không chứa 0.
4. Lợi ích chỉ xuất hiện ở Easy; chưa có evidence lợi ích trên Medium/Hard.
5. Local Risk có resolution thấp và correlation gần 0 với Delta.
6. Run đã đủ 300/300 pair và có thể dùng cho downstream analysis.

Artifacts:

- [`results/livecodebench/h1_analysis.md`](../results/livecodebench/h1_analysis.md)
- [`results/livecodebench/accuracy_by_checkpoint.csv`](../results/livecodebench/accuracy_by_checkpoint.csv)
- [`results/livecodebench/helpful_harmful.csv`](../results/livecodebench/helpful_harmful.csv)
- [`livecodebench_100_dashboard.png`](../results/livecodebench/report/livecodebench_100_dashboard.png)

## 23. Phase 3 — 75 Hard tasks mở rộng

Run Hard extension sử dụng 75 task còn lại của frozen LiveCodeBench v6 selection 175 task. Vì 100 task đầu đã chứa 5 Hard task, 75 task này cùng 5 task trước tạo thành toàn bộ **80 Hard tasks** trong selection. Workflow, model, seed và counterfactual protocol được giữ nguyên để kết quả có thể đối chiếu với run 100 task.

> **Trạng thái: PRELIMINARY / 1 PAIR MISSING.** Baseline đủ **75/75**; intervention pairs đạt **224/225**. CP2 và CP3 đủ 75/75; CP1 có 74/75. Pair thiếu là `LiveCodeBench/arc191_d`, CP1, do response JSON bị cắt với `JSONDecodeError: Unterminated string`. Không chuyển pair này thành `Y=0`.

[Figure — LiveCodeBench Hard-75 dashboard](../results/final_report_241026/previews/09_livecodebench_hard_extension_dashboard_28f7d5e659.jpg)

### 23.1. Recovery evaluator timeout

Lần chạy đầu dừng ở `LiveCodeBench/abc391_f`. Student sinh lời giải ba vòng lặp `O(N³)` cho `N ≤ 200,000`; worker chạm CPU limit nhưng runner cũ gắn nhãn `EVALUATOR_ERROR`. Evaluator đã được sửa để:

- cấp CPU budget cho wrapper theo số test;
- giữ per-test timeout của official evaluator;
- ánh xạ `SIGXCPU`/`SIGKILL` do resource limit thành model outcome `TIMEOUT`;
- chỉ dừng experiment với lỗi hạ tầng thật.

Sau bản vá, chính artifact `abc391_f` được kiểm thử lại và trả `TIMEOUT` sau 9.68 giây. Resume giữ nguyên 38 baseline đã có và hoàn tất 75 baseline. Event `baseline_failure` cũ vẫn tồn tại trong audit log nhưng không còn là missing record.

### 23.2. Baseline Hard-75

| Nhóm | Correct / Total | Accuracy |
|---|---:|---:|
| Hard extension | 3/75 | **4.00%** |
| Toàn bộ Hard trong frozen-175 | 3/80 | **3.75%** |

Baseline Hard-75 gồm 3 PASS, 52 FAIL, 10 RUNTIME_ERROR, 7 TIMEOUT và 3 FORMAT_ERROR. So với 100 task đầu đạt 30%, mức 4% xác nhận difficulty là yếu tố chính và Student 7B đang ở gần floor trên tập này.

### 23.3. Verification effect trên Hard-75

| CP | Pairs | SKIP accuracy | VERIFY accuracy | Net gain | 95% task-bootstrap CI | Helpful / Harmful / No change |
|---:|---:|---:|---:|---:|---:|---:|
| CP1* | 74/75 | 4.05% | 4.05% | **0.00 pp** | [0.00, 0.00] | 0 / 0 / 74 |
| CP2 | 75/75 | 4.00% | 4.00% | **0.00 pp** | [0.00, 0.00] | 0 / 0 / 75 |
| CP3 | 75/75 | 4.00% | 4.00% | **0.00 pp** | [0.00, 0.00] | 0 / 0 / 75 |

Dấu `*` nghĩa là CP1 thiếu `arc191_d`. Trong **224 pair đã hoàn thành**, không có helpful và cũng không có harmful; toàn bộ Delta bằng 0.

Điểm quan trọng là `Delta=0` không có nghĩa Teacher không làm gì. Teacher thay artifact ở:

| CP | Artifact changed | Tỷ lệ | Final correctness flips |
|---:|---:|---:|---:|
| CP1* | 72/74 | 97.30% | 0 |
| CP2 | 65/75 | 86.67% | 0 |
| CP3 | 59/75 | 78.67% | 0 |
| **Tổng** | **196/224** | **87.50%** | **0** |

Teacher can thiệp rất thường xuyên nhưng các sửa đổi không đủ để đưa lời giải qua private tests. Đây là khác biệt giữa **artifact-level correction** và **downstream verification value**. Trên hard cases, bottleneck có thể nằm ở năng lực lập thuật toán/triển khai của cả Student lẫn Teacher, không chỉ ở việc chọn sai checkpoint.

### 23.4. Chi phí Hard-75

| Role | Calls | Tokens | Cumulative model latency |
|---|---:|---:|---:|
| Planner | 76 | 83,319 | 229.6 s |
| Coder | 226 | 309,406 | 841.3 s |
| Reviewer | 376 | 673,854 | 1,736.2 s |
| Teacher | 225 | 521,361 | 2,545.5 s |
| Local Critic | 228 | 341,550 | 0.1 s |
| **Tổng** | **1,131** | **1,929,490** | **5,352.7 s** |

Các call vượt canonical count đến từ recovery của `abc391_f`. Có 129 consistency warnings ở trường `Reviewer.changed`; pipeline dùng code diff thực tế làm nguồn sự thật nên warning không làm mất record. Teacher chiếm 521,361 tokens và gần 47.6% cumulative model latency nhưng tạo 0 correctness flips trên Hard-75.

### 23.5. Tổng quan frozen-175

| Metric | 100 task đầu | Hard-75 extension | Toàn bộ frozen-175 |
|---|---:|---:|---:|
| Baseline correct | 30/100 | 3/75 | **33/175 (18.86%)** |
| Completed pairs | 300/300 | 224/225 | **524/525** |
| Helpful | 17 | 0 | **17** |
| Harmful | 4 | 0 | **4** |
| No change | 279 | 224 | **503** |

| CP | Completed pairs | SKIP accuracy | VERIFY accuracy | Net gain | Helpful / Harmful / No change |
|---:|---:|---:|---:|---:|---:|
| CP1* | 174/175 | 18.97% | 18.97% | **0.00 pp** | 3 / 3 / 168 |
| CP2 | 175/175 | 18.86% | 22.86% | **+4.00 pp** | 8 / 1 / 166 |
| CP3 | 175/175 | 18.86% | 22.29% | **+3.43 pp** | 6 / 0 / 169 |

Việc thêm Hard-75 làm hiệu quả tổng thể bị pha loãng: CP2 giảm từ +7.00 pp xuống +4.00 pp và CP3 giảm từ +6.00 pp xuống +3.43 pp, vì 75 Hard task bổ sung không có correctness flip nào. Không nên diễn giải đây là Teacher “không bao giờ hữu ích”; kết luận đúng là lợi ích quan sát được hiện tập trung ở Easy và không transfer sang Hard distribution.

### 23.6. Kết luận nghiên cứu và bước tiếp theo

1. Student 7B gần floor trên Hard: baseline 4%, nên downstream agents và Teacher thường không đủ sức biến sửa đổi cục bộ thành lời giải đúng.
2. Teacher sửa 87.5% artifact nhưng tạo 0 final correctness flips. Điều này trực tiếp củng cố lý do cần đo downstream value thay vì dùng `changed` hay verdict làm proxy.
3. Hard-75 không cung cấp positive Delta examples cho việc học predictor; nếu trộn không kiểm soát, class imbalance sẽ tăng mạnh.
4. Chưa được gọi frozen-175 là complete dataset vì còn thiếu `arc191_d/CP1`.
5. Bước kỹ thuật gần nhất là phục hồi đúng một pair còn thiếu. Sau đó đóng băng 525/525 pairs, tái tạo report, rồi mới quyết định train lại predictor theo difficulty-aware sampling hoặc đổi Teacher mạnh hơn cho Hard tasks.

Artifacts:

- [`results/livecodebench_hard_extension/h1_analysis.md`](../results/livecodebench_hard_extension/h1_analysis.md)
- [`results/livecodebench_hard_extension/accuracy_by_checkpoint.csv`](../results/livecodebench_hard_extension/accuracy_by_checkpoint.csv)
- [`results/livecodebench_hard_extension/helpful_harmful.csv`](../results/livecodebench_hard_extension/helpful_harmful.csv)
- [`livecodebench_hard_extension_dashboard.png`](../results/livecodebench_hard_extension/report/livecodebench_hard_extension_dashboard.png)
- [`livecodebench_hard_extension_dashboard_checkpoint_metrics.csv`](../results/livecodebench_hard_extension/report/livecodebench_hard_extension_dashboard_checkpoint_metrics.csv)

Rebuild dashboard (không gọi LLM):

```bash
cd /home/llm/hainn/hainn/agent_verification_budget
conda activate agent_verify
python scripts/build_livecodebench_report_visuals.py \
  --results-dir results/livecodebench_hard_extension \
  --output-dir results/livecodebench_hard_extension/report \
  --run-id h1_livecodebench_v6_hard_extension_qwen25_gpu2-d6cd8c8193-28e3450171 \
  --output-name livecodebench_hard_extension_dashboard.png
```

## 24. Phase 2 mở rộng — Gộp HumanEval + LiveCodeBench và tối ưu ML

### 24.1. Mục tiêu thay đổi

Bước này tiếp tục flow Phase 2 nhưng mở rộng training universe từ HumanEval sang dữ liệu hợp nhất HumanEval + LiveCodeBench. Mục tiêu là kiểm tra learned Downstream Verification Value predictor khi benchmark và difficulty đa dạng hơn, đồng thời giữ một frozen outer test độc lập để đánh giá trước/sau tối ưu.

Không chạy lại Student, Teacher hoặc evaluator. Tất cả labels đều lấy từ các Verify/Skip pairs đã thu thập.

### 24.2. Data hợp nhất và xử lý task thiếu

| Data | Tasks | Checkpoint rows | Helpful | Harmful | No change | Baseline accuracy |
|---|---:|---:|---:|---:|---:|---:|
| HumanEval | 139 | 417 | 19 | 5 | 393 | 81.29% |
| LiveCodeBench | 174 | 522 | 17 | 4 | 501 | 18.97% |
| **Combined** | **313** | **939** | **36** | **9** | **894** | **46.65%** |

`LiveCodeBench/arc191_d` bị loại toàn bộ khỏi ML dataset vì chỉ có CP2/CP3 và thiếu CP1. Không giữ hai checkpoint lẻ vì policy sequence cần đủ CP1/CP2/CP3 trên cùng một task; loại nguyên task cũng tránh selection bias và sai lệch cost simulation.

[Figure — Combined Phase-2 data overview](../results/final_report_241026/previews/10_combined_data_overview_89eea43c1d.jpg)

### 24.3. Leakage-safe protocol

- Tổng task hợp lệ: 313; mỗi task đúng ba checkpoint rows.
- Train: 250 tasks / 750 rows.
- Frozen test: 63 tasks / 189 rows.
- Test gồm 28 HumanEval, 9 LiveCodeBench Easy, 10 Medium và 16 Hard.
- Split deterministic theo `task_id`, stratify theo benchmark/difficulty và không dùng outcome.
- CP1/CP2/CP3 của cùng task luôn nằm cùng split và cùng inner fold.
- Train/test overlap bằng 0.
- `task_id`, `Y_skip`, `Y_verify`, `Delta`, Teacher output và future artifacts không phải model features.
- Hyperparameter và threshold chỉ được chọn trong 4-fold `GroupKFold(task_id)` trên train.
- Frozen test chỉ được evaluate sau khi khóa toàn bộ lựa chọn.

Audit được lưu tại `leakage_audit.json`, `fixed_test_tasks.json` và `split_assignments.csv`.

### 24.4. Model và tối ưu

Ba model compact được train trước:

1. Metadata-only Logistic.
2. Semantic Logistic dùng TF-IDF + metadata.
3. Semantic Boosting dùng TF-IDF → SVD + metadata.

Sau đó Optimized Boosting mở rộng từ bốn lên 45 cấu hình, kết hợp 286 monotone checkpoint-threshold profiles với ràng buộc `threshold_CP1 ≥ threshold_CP2 ≥ threshold_CP3`.

Cấu hình được chọn từ train-only inner folds:

- SVD components = 24.
- Max leaf nodes = 3.
- L2 = 1.0.
- Thresholds = `(CP1 0.30, CP2 0.10, CP3 −0.05)`.

### 24.5. Frozen-test result — 63 combined tasks

| Method | Accuracy | Gain vs Never | 95% gain CI | Calls | Teacher tokens | Helpful / Harmful |
|---|---:|---:|---:|---:|---:|---:|
| Never Verify | 39.68% | +0.00 pp | [0.00, 0.00] | 0 | 0 | 0 / 0 |
| Local Risk | 39.68% | +0.00 pp | [0.00, 0.00] | 22 | 49,474 | 0 / 0 |
| Ours Logistic | 42.86% | +3.17 pp | [−3.17, +9.52] | 54 | 100,859 | 3 / 1 |
| Compact Boosting | 42.86% | +3.17 pp | [0.00, +7.94] | 15 | 28,861 | 2 / 0 |
| **Optimized Boosting** | **44.44%** | **+4.76 pp** | **[−1.59, +12.70]** | **62** | **135,504** | **4 / 1** |
| Always Verify CP2 | 44.44% | +4.76 pp | [0.00, +11.11] | 63 | 121,856 | 3 / 0 |
| Always Verify CP3 | 42.86% | +3.17 pp | [−3.17, +9.52] | 63 | 141,723 | 3 / 1 |
| Offline Oracle | 49.21% | +9.52 pp | [+3.17, +17.46] | 6 | 10,082 | 6 / 0 |

[Figure — Combined Phase-2 model optimization](../results/final_report_241026/previews/11_combined_model_optimization_6b3dabb9bf.jpg)

### 24.6. Trước và sau expanded optimization

| Scope | Compact | Optimized | Difference | Paired 95% CI | Calls compact → optimized |
|---|---:|---:|---:|---:|---:|
| Combined (63) | 42.86% | 44.44% | **+1.59 pp** | [−6.35, +9.52] | 15 → 62 |
| HumanEval (28) | 71.43% | 75.00% | **+3.57 pp** | [−10.71, +17.86] | 5 → 28 |
| LiveCodeBench (35) | 20.00% | 20.00% | **0.00 pp** | [−8.57, +8.57] | 10 → 34 |

Optimized Boosting tăng đúng một task trên combined test, nhưng paired CI chứa 0. Nó dùng thêm 47 Teacher calls và 106,643 tokens so với Compact Boosting. Threshold CP3 âm khiến controller gần như luôn verify; do đó point estimate tốt hơn nhưng không cost-efficient.

### 24.7. Distribution shift và predictor quality

| Frozen scope | Never | Logistic | Compact Boosting | Optimized Boosting | Always CP2 | Oracle |
|---|---:|---:|---:|---:|---:|---:|
| HumanEval (28) | 67.86% | 67.86% | 71.43% | **75.00%** | 71.43% | 82.14% |
| LiveCodeBench (35) | 17.14% | **22.86%** | 20.00% | 20.00% | **22.86%** | 22.86% |

Optimization chỉ tạo point gain trên HumanEval subset. Trên LiveCodeBench, Semantic Logistic và Always-CP2 đạt 22.86%, cao hơn hai Boosting variants.

| Predictor | Delta Pearson | Helpful AUROC | Helpful AP | Joint log loss |
|---|---:|---:|---:|---:|
| Local Risk | −0.074 | 0.394 | 0.041 | — |
| Ours Logistic | 0.035 | 0.617 | 0.075 | 0.510 |
| Compact Boosting | **0.110** | 0.568 | **0.134** | 0.479 |
| Optimized Boosting | 0.092 | **0.701** | 0.110 | **0.478** |

Expanded optimization cải thiện Helpful AUROC và log loss rất nhỏ, nhưng Delta correlation và average precision không tăng. Policy gain phần lớn đến từ threshold mạnh tay hơn, chưa phải bằng chứng predictor hiểu downstream value tốt hơn.

### 24.8. Kết luận và quyết định khoa học

1. Data gộp rất mất cân bằng: 894/939 rows có `Delta=0`.
2. Leakage audit đạt yêu cầu; outer test thực sự độc lập với train/tuning.
3. Expanded optimization có point estimate +1.59 pp so với Compact, nhưng CI [−6.35, +9.52] chưa loại trừ không cải thiện.
4. Expanded model gần như Always Verify và không có gain trên LiveCodeBench; không nên chọn nó làm cost-sensitive policy hiện tại.
5. Compact Boosting phù hợp hơn nếu ưu tiên chi phí; Semantic Logistic là learned policy tốt nhất trên LiveCodeBench frozen subset.
6. Không tiếp tục tune trên cùng frozen test sau khi đã xem kết quả. Vòng confirmatory tiếp theo cần một untouched split hoặc benchmark slice mới.
7. Kết quả HumanEval-only optimized cũ 84.89% và HumanEval frozen subset 75.00% không được trừ trực tiếp vì task universe/protocol khác nhau; so sánh hợp lệ là Compact và Optimized trên cùng 63 frozen tasks.

Artifacts:

- [`phase2_report.md`](../results/combined_phase2_optimized/phase2_report.md)
- [`policy_comparison_by_benchmark.csv`](../results/combined_phase2_optimized/policy_comparison_by_benchmark.csv)
- [`predictor_metrics_by_benchmark.csv`](../results/combined_phase2_optimized/predictor_metrics_by_benchmark.csv)
- [`optimization_delta.csv`](../results/combined_phase2_optimized/optimization_delta.csv)
- [`dataset_summary.csv`](../results/combined_phase2_optimized/dataset_summary.csv)
- [`leakage_audit.json`](../results/combined_phase2_optimized/leakage_audit.json)
- [`run_manifest.json`](../results/combined_phase2_optimized/run_manifest.json)
- [`combined_data_overview.png`](../results/combined_phase2_optimized/combined_data_overview.png)
- [`combined_model_optimization.png`](../results/combined_phase2_optimized/combined_model_optimization.png)
- [`scripts/train_combined_phase2.sh`](../scripts/train_combined_phase2.sh)

Reproduction:

```bash
cd /home/llm/hainn/hainn/agent_verification_budget
conda activate agent_verify
bash scripts/train_combined_phase2.sh
```

## 25. LiveCodeBench-only training và so sánh với Combined

### 25.1. Thiết kế thí nghiệm

Để kiểm tra distribution shift quan sát ở mục 24, cùng pipeline được train lại chỉ bằng LiveCodeBench:

- Data hợp lệ: 174 tasks / 522 checkpoint rows.
- Train: 139 tasks / 417 rows.
- Frozen test: 35 tasks / 105 rows.
- 35 test tasks giống hoàn toàn với LiveCodeBench subset trong run Combined.
- Feature, model families, seed, 4-fold `GroupKFold`, 45 Boosting configurations, 286 monotone threshold profiles và 20,000 bootstrap repetitions được giữ nguyên.
- Không gọi Student, Teacher hoặc evaluator.

### 25.2. Cách đọc Model, Combined train và LCB-only train

Trong mục này, **Model** không phải Student Qwen2.5-Coder-7B hay Teacher Qwen2.5-Coder-32B. Đây là model ML nhỏ đứng ở tầng controller, nhận trạng thái trước verification và dự đoán:

```text
Q_skip   = P(final answer đúng | không verify checkpoint hiện tại)
Q_verify = P(final answer đúng | verify checkpoint hiện tại)
Predicted Delta = Q_verify - Q_skip
```

Ba dòng model có ý nghĩa:

- **Semantic Logistic:** Logistic Regression dùng TF-IDF của đề bài/artifact kết hợp metadata.
- **Compact Boosting:** Gradient Boosting cấu hình nhỏ, ưu tiên accuracy–cost trade-off.
- **Optimized Boosting:** Gradient Boosting với search space và checkpoint-specific thresholds lớn hơn.

Hai cột training mode chỉ khác nhau ở nguồn training data:

| Training mode | Dữ liệu train | Dữ liệu đánh giá |
|---|---|---|
| Combined train | 111 HumanEval + 139 LiveCodeBench = 250 tasks | 35 frozen LCB tasks |
| LCB-only train | 139 LiveCodeBench tasks | Cùng 35 frozen LCB tasks |

Hai phía dùng cùng model families, features, seed, tuning protocol và test set. Vì vậy phép so sánh trả lời câu hỏi: thêm HumanEval vào training có giúp policy quyết định checkpoint tốt hơn trên LiveCodeBench hay không.

Accuracy trong bảng bên dưới là **final coding accuracy sau khi controller chọn Verify/Skip**, không phải classification accuracy nội bộ của model ML. Ví dụ Compact Boosting 20.00% so với 22.86% nghĩa là Combined giải đúng 7/35 task, còn LCB-only giải đúng 8/35 task.

### 25.3. Cấu hình được chọn từ train-only

| Model | Cấu hình | Threshold |
|---|---|---:|
| Semantic Logistic | C=10, TF-IDF 4,000, no class weight | 0.05 |
| Compact Boosting | leaves=7, L2=1, SVD=24 | 0.30 |
| Optimized Boosting | leaves=15, L2=10, SVD=48 | CP1=0.30, CP2=0.05, CP3=−0.05 |

### 25.4. So sánh trên cùng frozen test

| Model | Combined train | LCB-only train | LCB-only − Combined | Paired 95% CI | Calls Combined → LCB-only | Tokens Combined → LCB-only |
|---|---:|---:|---:|---:|---:|---:|
| Semantic Logistic | **22.86%** | 20.00% | **−2.86 pp** | [−8.57, 0.00] | 27 → 15 | 57,322 → 29,178 |
| Compact Boosting | 20.00% | **22.86%** | **+2.86 pp** | [0.00, +8.57] | 10 → 6 | 20,022 → 11,681 |
| Optimized Boosting | 20.00% | **22.86%** | **+2.86 pp** | [0.00, +8.57] | 34 → 35 | 84,785 → 86,890 |

Các reference trên cùng 35 task: Never Verify = 17.14%, Always-CP2 = 22.86% với 35 calls và Offline Oracle = 22.86% với 2 calls.

[Figure — LiveCodeBench-only vs Combined](../results/final_report_241026/previews/12_livecodebench_training_mode_comparison_923efba554.jpg)

### 25.5. Vì sao Compact Boosting tăng một task

LiveCodeBench-only Compact Boosting chọn đúng cả hai helpful interventions:

- `LiveCodeBench/3708` tại CP2, observed Delta +1.
- `LiveCodeBench/3811` tại CP2, observed Delta +1.

Combined Compact Boosting cũng bắt được `3708`, nhưng tại `3811` nó verify CP1 trước, nơi Delta bằng 0, nên đã tiêu single-verification budget trước khi tới helpful CP2. Đây là minh họa cụ thể rằng ranking và checkpoint-specific threshold ảnh hưởng trực tiếp đến sequential policy.

### 25.6. Predictor quality

| Model | Helpful AUROC Combined → LCB-only | Helpful AP Combined → LCB-only |
|---|---:|---:|
| Semantic Logistic | 0.772 → **0.917** | 0.058 → **0.146** |
| Compact Boosting | **0.951** → 0.947 | **0.341** → 0.208 |
| Optimized Boosting | 0.859 → **0.888** | **0.283** → 0.113 |

Metric ranking và policy accuracy không tăng đồng thời. LCB-only Compact có AUROC/AP thấp hơn nhẹ nhưng tạo quyết định tuần tự tốt hơn trên `3811`.

### 25.7. Kết luận

1. **LCB-only Compact Boosting là lựa chọn point-estimate tốt nhất hiện tại:** accuracy 22.86%, bằng Always-CP2 và Oracle, nhưng chỉ dùng 6 Teacher calls.
2. Expanded Optimized Boosting cũng đạt 22.86% nhưng verify cả 35 tasks; vì vậy không có lợi ích cost-sensitive so với Compact.
3. Semantic Logistic train Combined vẫn tốt hơn bản LCB-only về accuracy, dù tốn nhiều call hơn.
4. Chênh lệch Compact chỉ là đúng một task và paired CI vẫn chứa 0. Frozen test chỉ có hai helpful interventions, nên chưa thể kết luận LCB-only chắc chắn vượt Combined.
5. Không tune tiếp trên 35 frozen tasks sau khi đã xem kết quả. Xác nhận tiếp theo cần một untouched LiveCodeBench split hoặc data mới.

Artifacts:

- [`training_mode_comparison.csv`](../results/livecodebench_only_phase2_optimized/training_mode_comparison.csv)
- [`livecodebench_training_mode_comparison.png`](../results/livecodebench_only_phase2_optimized/livecodebench_training_mode_comparison.png)
- [`policy_comparison_by_benchmark.csv`](../results/livecodebench_only_phase2_optimized/policy_comparison_by_benchmark.csv)
- [`predictor_metrics_by_benchmark.csv`](../results/livecodebench_only_phase2_optimized/predictor_metrics_by_benchmark.csv)
- [`leakage_audit.json`](../results/livecodebench_only_phase2_optimized/leakage_audit.json)
- [`scripts/train_livecodebench_only_phase2.sh`](../scripts/train_livecodebench_only_phase2.sh)

Reproduction:

```bash
cd /home/llm/hainn/hainn/agent_verification_budget
conda activate agent_verify
bash scripts/train_livecodebench_only_phase2.sh
```

## 26. CBV-Bench V2 — Level 2 multi-verification

> **Lưu ý:** Mục 26 lưu lại snapshot trung gian ngày 27/10/2026 để bảo toàn lịch sử
> thực nghiệm. Trạng thái và số liệu cuối sau khi mở rộng BigCodeBench nằm ở **mục 27**.

### 26.1. Mục tiêu và protocol

CBV-Bench V2 mở rộng counterfactual collection từ single intervention sang toàn bộ tám
chuỗi Verify/Skip tại ba checkpoint:

```text
SSS  VSS  SVS  SSV  VVS  VSV  SVV  VVV
```

Trong đó **S** là Skip Teacher và **V** là Verify bằng Teacher. Bốn chuỗi đầu là Level 1;
bốn chuỗi cuối bổ sung multi-verification. Các nhánh dùng shared-prefix cache để tránh
chạy lại phần workflow giống nhau.

Phân tích ngày 27/10/2026 chỉ đọc dữ liệu đã thu thập, không gọi Student/Teacher và
không train model. Để so sánh tám chuỗi công bằng, metric chỉ dùng task có đủ toàn bộ
tám trajectory.

### 26.2. Trạng thái collection

| Dataset | Complete Level 2 | Dự kiến | Trạng thái |
|---|---:|---:|---|
| HumanEval | **163/163** | 163 | Hoàn chỉnh, validation và export thành công |
| LiveCodeBench | **171/175** | 175 | Partial; bốn task lỗi collection |
| BigCodeBench Level 1 | **0/1000** | 1000 | Chưa bắt đầu do pipeline dừng tại LiveCodeBench |
| BigCodeBench Level 2 | **0/250** | 250 | Chưa bắt đầu do pipeline dừng tại LiveCodeBench |

LiveCodeBench đã lưu 1,380 trajectories: 171 task có đủ tám nhánh, ba task chỉ có đủ
Level 1 và một task chưa có trajectory hợp lệ. Vì vậy mọi bảng Level 2 bên dưới dùng
matched subset 171 task; không trộn các sequence có cỡ mẫu khác nhau.

[Figure — CBV-Bench Level 2 dashboard](../results/final_report_241026/previews/13_cbv_level2_dashboard_f01b7bc710.jpg)

### 26.3. Accuracy theo fixed sequence

| Dataset | Sequence | Accuracy | Delta so với SSS | Helpful | Harmful | Mean Teacher tokens/task |
|---|---|---:|---:|---:|---:|---:|
| HumanEval | SSS | 80.98% | +0.00 pp | 0 | 0 | 0 |
| HumanEval | VSS | 82.82% | +1.84 pp | 6 | 3 | 1,540 |
| HumanEval | SVS | 84.05% | +3.07 pp | 7 | 2 | 1,567 |
| HumanEval | SSV | 85.28% | +4.29 pp | 8 | 1 | 1,809 |
| HumanEval | VVS | 84.66% | +3.68 pp | 10 | 4 | 2,853 |
| HumanEval | VSV | 85.89% | +4.91 pp | 11 | 3 | 3,142 |
| HumanEval | SVV | 86.50% | +5.52 pp | 12 | 3 | 3,173 |
| HumanEval | **VVV** | **87.73%** | **+6.75 pp** | 13 | 2 | 4,461 |
| LiveCodeBench | SSS | 19.30% | +0.00 pp | 0 | 0 | 0 |
| LiveCodeBench | VSS | 19.30% | +0.00 pp | 3 | 3 | 1,951 |
| LiveCodeBench | SVS | 23.39% | +4.09 pp | 8 | 1 | 2,158 |
| LiveCodeBench | SSV | 22.81% | +3.51 pp | 6 | 0 | 2,525 |
| LiveCodeBench | VVS | 24.56% | +5.26 pp | 11 | 2 | 3,985 |
| LiveCodeBench | VSV | 22.22% | +2.92 pp | 7 | 2 | 4,467 |
| LiveCodeBench | **SVV** | **26.32%** | **+7.02 pp** | 12 | 0 | 4,647 |
| LiveCodeBench | VVV | 25.15% | +5.85 pp | 12 | 2 | 6,501 |

HumanEval đạt fixed-sequence accuracy cao nhất khi verify cả ba checkpoint. Trên
LiveCodeBench, **SVV** tốt hơn **VVV** dù dùng ít token hơn: việc thêm CP1 verification
không tạo gain trung bình và có thể làm kết quả xấu đi.

[Figure — CBV-Bench accuracy heatmap](../results/final_report_241026/previews/14_accuracy_heatmap_ca5f671831.jpg)

### 26.4. Conditional checkpoint effects

Mỗi conditional contrast chỉ thay đổi một checkpoint và giữ nguyên hai action còn lại.
Mỗi task đóng góp bốn paired histories cho từng checkpoint.

| Dataset | Checkpoint | Paired edges | Helpful | Harmful | No change | Net effect |
|---|---:|---:|---:|---:|---:|---:|
| HumanEval | CP1 Planner | 652 | 18 | 11 | 623 | +1.07 pp |
| HumanEval | CP2 Coder | 652 | 20 | 7 | 625 | +1.99 pp |
| HumanEval | CP3 Reviewer | 652 | 26 | 5 | 621 | **+3.22 pp** |
| LiveCodeBench | CP1 Planner | 684 | 10 | 11 | 663 | **−0.15 pp** |
| LiveCodeBench | CP2 Coder | 684 | 28 | 1 | 655 | **+3.95 pp** |
| LiveCodeBench | CP3 Reviewer | 684 | 18 | 1 | 665 | +2.49 pp |

Kết quả cho thấy giá trị checkpoint phụ thuộc dataset. CP3 mạnh nhất trên HumanEval,
trong khi CP2 mạnh nhất trên LiveCodeBench. CP1 trên LiveCodeBench có net effect âm
nhẹ. Đây là bằng chứng thực nghiệm cho động cơ downstream-aware routing: số lần verify
không đủ để quyết định, vị trí và history của verification cũng quan trọng.

### 26.5. Multi-verification và oracle headroom

| Dataset | Best fixed | Accuracy | Offline any-branch oracle | Multi tốt hơn / bằng / kém best Level 1 |
|---|---|---:|---:|---:|
| HumanEval | VVV | 87.73% | 90.18% | 1 / 161 / 1 |
| LiveCodeBench | SVV | 26.32% | 27.49% | 4 / 166 / 1 |

Multi-verification tạo thêm một số rescue cases nhưng phần lớn task có kết quả bằng
best single-intervention branch. Oracle chỉ là upper bound hậu nghiệm, không phải policy
có thể triển khai và không chứng minh rằng controller có thể dự đoán đúng nhánh tốt nhất.

### 26.6. Collection cost

| Dataset | Unique Teacher calls đã collect | Unique Teacher tokens |
|---|---:|---:|
| HumanEval complete | 1,141 | 1,800,443 |
| LiveCodeBench partial | 1,211 | 2,806,349 |

Các cột token theo sequence ở mục 26.3 là chi phí triển khai trung bình của trajectory.
Bảng trên là chi phí collection theo unique shared-prefix edges; hai đại lượng không được
cộng hoặc so sánh trực tiếp như cùng một metric.

### 26.7. LiveCodeBench failure audit

Bốn lỗi đều là model response không parse được thành JSON và đều có **retryable=true**:

- LiveCodeBench/3754: unterminated string.
- LiveCodeBench/abc395_e: thiếu delimiter.
- LiveCodeBench/arc191_d: unterminated string.
- LiveCodeBench/3777: unterminated string.

Cache tương thích vẫn được giữ. Tuy nhiên, missingness có thể liên quan đến generation
khó, nên kết quả 171-task chỉ là available-data analysis và chưa được trình bày như
LiveCodeBench benchmark hoàn chỉnh.

### 26.8. Kết luận tạm thời

1. Level 2 xác nhận verification có lợi trên cả HumanEval và LiveCodeBench.
2. VVV tốt nhất trên HumanEval nhưng không cost-efficient nhất trên LiveCodeBench.
3. CP2/CP3 tạo phần lớn gain trên LiveCodeBench; CP1 có conditional net effect gần 0.
4. Harmful edges vẫn tồn tại, vì vậy Always Verify không phải chiến lược tối ưu chung.
5. Multi-verification chỉ vượt best Level 1 trên 1 HumanEval task và 4 LiveCodeBench tasks.
6. Cần phục hồi bốn LiveCodeBench task trước khi chốt số cuối và trước khi bắt đầu
   BigCodeBench trong overnight pipeline.

Artifacts:

- [CBV Level 2 available-data report](../results/cbv_bench_analysis_26102026/CBV_Level2_available_data_report.md)
- [Sequence metrics](../results/cbv_bench_analysis_26102026/sequence_metrics.csv)
- [Checkpoint effects](../results/cbv_bench_analysis_26102026/checkpoint_effects.csv)
- [Task outcomes](../results/cbv_bench_analysis_26102026/task_outcomes.csv)
- [Case studies](../results/cbv_bench_analysis_26102026/case_studies.csv)
- [Machine-readable summary](../results/cbv_bench_analysis_26102026/summary.json)
- [Analysis script](../scripts/analyze_cbv_level2_available.py)

Reproduction (offline analysis only):

```bash
cd /home/llm/hainn/hainn/agent_verification_budget
conda activate agent_verify
python scripts/analyze_cbv_level2_available.py \
  --humaneval-dir results/cbv_bench_v2_26102026 \
  --livecodebench-dir results/cbv_bench_v2_livecodebench_26102026 \
  --output-dir results/cbv_bench_analysis_26102026
```

## 27. CBV-Bench full-scale và train Level-2 extension

Mục này **thay thế các con số pilot ở mục 26** khi sử dụng kết quả nghiên cứu về sau.
Các mục 27.1–27.8 lưu snapshot full-scale ngày 28/10/2026 để giữ provenance cho các
phân tích đã chạy. **Mục 27.9 là inventory hiện hành** sau khi bổ sung 150 BigCodeBench
train tasks Level 2 ngày 12/11/2026. Collection có audit trail và provenance; mọi phân
tích chỉ đọc artifacts đã lưu, không train lại model. Các bảng outcome mới trong 27.9
chỉ dùng train trajectories; validation và frozen-test outcomes không được mở.

### 27.1. Snapshot full-scale trước train extension (28/10/2026)

![CBV-Bench coverage theo level](../results/final_report_241026/previews/15_dataset_level_coverage_d6c78e653a.jpg)

*Hình 27.1 — Inventory của toàn bộ dữ liệu paired hiện có. Bốn cột `SSS/VSS/SVS/SSV` là Level 1; bốn cột `VVS/VSV/SVV/VVV` là các nhánh multi-verification bổ sung để một task đạt Level 2.*

| Dataset | Level 1 target | Level 1 complete (4 nhánh) | Level 2 target | Level 2 complete (8 nhánh) | Trạng thái |
|---|---:|---:|---:|---:|---|
| HumanEval | 163 | **163** | 163 | **163** | Full L1 + L2 |
| LiveCodeBench | 175 | **174** | 175 | **171** | 3 task chỉ đủ L1; 1 task chưa đủ L1 |
| BigCodeBench | 1,096 | **1,096** | 250 | **250** | Full L1; Natural L2 subset full |
| **Tổng coverage** | **1,434** | **1,433** | **588** | **584** | L1 99.93%; L2 99.32% theo target |

Như vậy, inventory dùng được hiện tại gồm:

- **1,433 task groups Level 1**, mỗi task có `SSS` và ba single-intervention
  counterfactuals `VSS/SVS/SSV`;
- **584 task groups Level 2**, mỗi task có đủ cả tám histories để nghiên cứu
  multi-verification và sequential decisions;
- Level 2 **bao hàm** Level 1 trên cùng task, không phải một tập sample độc lập;
- 250 BigCodeBench Natural L2 là subset của pool 1,096 BigCodeBench L1. Khi tính số
  unique tasks hoặc chia split tuyệt đối không cộng lặp 250 task này.

![CBV-Bench full-scale dashboard](../results/final_report_241026/previews/16_cbv_bench_dashboard_a049248124.jpg)

*Hình 27.2 — Dashboard tổng hợp coverage theo level, số trajectory, accuracy gain, checkpoint effect, helpful/harmful intervention và chi phí Teacher. Accuracy chỉ dùng các task-rollout paired-complete.*

| Collection | Validation | Complete task-rollouts | Trajectories | Teacher calls | Teacher tokens | Split |
|---|---:|---:|---:|---:|---:|---|
| HumanEval L2 | **Valid** | 163/163 | 1,304/1,304 | 1,141 | 1,800,443 | Exploratory |
| LiveCodeBench L2 | **Partial, audited** | 171/175 | 1,380/1,400 | 1,211 | 2,806,349 | Exploratory |
| BigCodeBench L1 full | **Valid** | 1,096/1,096 | 4,384/4,384 | 3,288 | 5,367,143 | 797 / 150 / 149 |
| BigCodeBench Natural L2 full | **Valid** | 250/250 | 2,000/2,000 | 1,750 | 3,085,512 | 181 / 31 / 38 |
| **Tổng** | 3 full-valid, 1 partial | **1,680/1,684** | **9,068/9,088** | **7,390** | **13,059,447** | — |

Các con số collection cần phân biệt rõ:

- Có **1,434 unique selected task IDs** và **1,433 task IDs dùng được ở Level 1**.
  Khi yêu cầu đủ tám sequence, Level 2 dùng matched subset 584 task groups.
- Có **1,684 task-rollouts** vì cùng một BigCodeBench task có thể xuất hiện dưới hai
  điều kiện collection L1 và L2.
- Đã thu được **9,068/9,088 trajectories = 99.78%** kế hoạch. Thiếu 20 trajectories
  đều thuộc bốn LiveCodeBench tasks đã audit, không phải lỗi của BigCodeBench mới.
- BigCodeBench full đóng góp **1,096 task L1** và **250 task L2**, thay thế hoàn toàn
  pilot cũ 200/25. Đây hiện là nguồn evidence lớn nhất của benchmark.

### 27.2. Accuracy và chi phí theo verification sequence

Quy ước sequence theo thứ tự `CP1 Planner → CP2 Coder → CP3 Reviewer`; `S` là Skip và
`V` là Verify. `SSS` là baseline không gọi Teacher.

| Collection | Paired n | SSS baseline | Best single verify | Best observed sequence | Mean tokens của best observed |
|---|---:|---:|---:|---:|---:|
| HumanEval L2 | 163 | 80.98% | **SSV 85.28%** (+4.29 pp) | **VVV 87.73%** (+6.75 pp) | 4,461 |
| LiveCodeBench L2 | 171 | 19.30% | **SVS 23.39%** (+4.09 pp) | **SVV 26.32%** (+7.02 pp) | 4,647 |
| BigCodeBench L1 full | 1,096 | 31.48% | **SSV 36.13%** (+4.65 pp) | **SSV 36.13%** (+4.65 pp) | 1,968 |
| BigCodeBench Natural L2 | 250 | 31.60% | **SVS 36.00%** (+4.40 pp) | **VVV 40.40%** (+8.80 pp) | 4,900 |

[Figure — Accuracy theo sequence](../results/final_report_241026/previews/17_accuracy_by_sequence_79982254c8.jpg)

*Hình 27.3 — Accuracy paired của từng chuỗi. Không có một sequence duy nhất tối ưu trên mọi dataset: HumanEval và BigCodeBench L2 thích VVV, LiveCodeBench thích SVV, còn BigCodeBench L1 chỉ cần SSV.*

[Figure — Accuracy–Teacher-token trade-off](../results/final_report_241026/previews/18_accuracy_cost_frontier_6fb5c60ed1.jpg)

*Hình 27.4 — Các operating points accuracy–cost quan sát được. Đường này thể hiện toàn bộ điểm thực nghiệm; khi dùng trong paper cần lọc các điểm bị dominated để tạo strict Pareto frontier.*

Insight từ hai biểu đồ:

1. **Verification có giá trị nhưng giá trị không đồng nhất.** Best single verification
   tăng từ **+4.09 đến +4.65 pp** trên cả bốn collection, nhưng checkpoint tốt nhất
   thay đổi theo dataset.
2. **Nhiều Teacher calls không đảm bảo accuracy tăng đơn điệu.** Trên LiveCodeBench,
   `SVV = 26.32%` tốt hơn `VVV = 25.15%`, đồng thời tiết kiệm khoảng **1,854 tokens/task**.
   CP1 verification trong history này vừa tốn thêm budget vừa làm giảm kết quả.
3. **BigCodeBench L2 cho thấy trade-off rõ.** `SVS` đạt 36.0% với khoảng 1,551 tokens,
   còn `VVV` đạt 40.4% với khoảng 4,900 tokens. Phần tăng thêm 4.4 pp cần khoảng
   **3,348 token/task** nữa; controller phải quyết định task nào đáng trả chi phí này.
4. **BigCodeBench L1 là bằng chứng ổn định hơn pilot.** Trên 1,096 task, CP3 tăng
   +4.65 pp; vì vậy kết luận verification có ích không còn phụ thuộc mẫu pilot nhỏ.

### 27.3. Teacher giúp và gây hại ở đâu?

| Collection | CP1 Planner | CP2 Coder | CP3 Reviewer | Checkpoint single tốt nhất |
|---|---:|---:|---:|---|
| HumanEval L2 | +1.84 pp · 6H/3D | +3.07 pp · 7H/2D | **+4.29 pp · 8H/1D** | CP3 |
| LiveCodeBench L2 | +0.00 pp · 3H/3D | **+4.09 pp · 8H/1D** | +3.51 pp · 6H/0D | CP2 |
| BigCodeBench L1 | +1.73 pp · 33H/14D | +4.01 pp · 61H/17D | **+4.65 pp · 59H/8D** | CP3 |
| BigCodeBench Natural L2 | +2.40 pp · 11H/5D | **+4.40 pp · 16H/5D** | +2.80 pp · 10H/3D | CP2 |

`H/D` lần lượt là số intervention **Helpful/Harmful** so với `SSS`; các task còn lại
không đổi binary correctness. Ba quan sát quan trọng:

- CP1 luôn là single checkpoint yếu nhất hoặc đồng hạng yếu nhất; trên LiveCodeBench
  lợi ích ròng bằng 0.
- CP2/CP3 mang phần lớn giá trị nhưng thứ tự đảo giữa dataset. Vì vậy hard-code
  “luôn verify CP2” hoặc “luôn verify CP3” sẽ không tổng quát.
- Harmful intervention xuất hiện ở tất cả collection. Teacher lớn hơn không phải
  oracle và `Always Verify` không phải policy an toàn mặc định.

### 27.4. Statistical validation trước khi freeze dataset

Phần này là **pre-freeze benchmark characterization**: mục tiêu là audit độ bất định,
missingness, difficulty và cấu trúc counterfactual trước khi chốt split. Nó không được
dùng để tune model hoặc chọn hyperparameter. Confirmatory evaluation của controller
vẫn phải chạy đúng một lần trên frozen test set sau khi split đã khóa.

Protocol thống kê:

- 10,000 task-clustered bootstrap resamples, seed `20261029`;
- bootstrap unit là `task_id`, không phải trajectory;
- two-sided exact McNemar test cho paired binary accuracy;
- Wilson 95% interval cho Helpful/Harmful, rescue và damage rates;
- kết quả dưới đây là exploratory, chưa correction cho multiple comparisons.

![CBV-Bench statistical validation](../results/final_report_241026/previews/19_statistical_validation_2dbb286ad7.jpg)

*Hình 27.5 — Bên trái: Level 1 gain và task-clustered bootstrap 95% CI. Bên phải: diverging count làm nổi bật số task hiếm mà best multi tốt hơn hoặc kém best single; số task bằng nhau được ghi riêng để không che mất tín hiệu nhỏ.*

#### 27.4.1. Paired gain, confidence interval và McNemar test

| Dataset L1 | CP | Gain | Bootstrap 95% CI | Exact McNemar p | Diễn giải exploratory |
|---|---|---:|---:|---:|---|
| HumanEval, n=163 | CP1 | +1.84 pp | [−1.84, +5.52] | 0.5078 | Chưa tách khỏi 0 |
| HumanEval, n=163 | CP2 | +3.07 pp | [−0.61, +6.75] | 0.1797 | Chưa tách khỏi 0 |
| HumanEval, n=163 | **CP3** | **+4.29 pp** | **[+1.23, +7.98]** | **0.0391** | Evidence dương danh nghĩa |
| LiveCodeBench, n=174 | CP1 | +0.00 pp | [−2.87, +2.87] | 1.0000 | Không có net gain |
| LiveCodeBench, n=174 | **CP2** | **+4.02 pp** | **[+1.15, +7.47]** | **0.0391** | Evidence dương danh nghĩa |
| LiveCodeBench, n=174 | **CP3** | **+3.45 pp** | **[+1.15, +6.32]** | **0.0313** | Evidence dương danh nghĩa |
| BigCodeBench, n=1,096 | CP1 | +1.73 pp | [+0.46, +2.92] | 0.0079 | Gain nhỏ nhưng ổn định |
| BigCodeBench, n=1,096 | **CP2** | **+4.01 pp** | **[+2.46, +5.57]** | **5.66×10⁻⁷** | Evidence dương mạnh |
| BigCodeBench, n=1,096 | **CP3** | **+4.65 pp** | **[+3.28, +6.11]** | **1.02×10⁻¹⁰** | Evidence dương mạnh nhất |

Insight chính: BigCodeBench full làm hẹp CI và xác nhận gain không chỉ là dao động của
pilot nhỏ. Ngược lại, trên HumanEval chỉ CP3 có CI dương hoàn toàn; không nên viết rằng
mọi checkpoint đều cải thiện có ý nghĩa. Các p-value là nominal exploratory values,
không phải kết luận confirmatory sau multiple-testing correction.

#### 27.4.2. Baseline correctness: rescue và damage

| Dataset | Checkpoint đáng chú ý | Baseline sai được cứu | Baseline đúng bị phá | Ý nghĩa |
|---|---|---:|---:|---|
| HumanEval | CP3 | 8/31 = **25.81%** | 1/132 = **0.76%** | Teacher có rescue rate cao khi baseline sai |
| LiveCodeBench | CP2 | 8/141 = **5.67%** | 1/33 = **3.03%** | Gain dương nhưng rescue còn hiếm |
| LiveCodeBench | CP3 | 6/141 = **4.26%** | 0/33 = **0.00%** | Ít rescue hơn CP2 nhưng an toàn hơn trên mẫu này |
| BigCodeBench | CP2 | 61/751 = **8.12%** | 17/345 = **4.93%** | Rescue lớn nhất nhưng damage cũng cao |
| BigCodeBench | CP3 | 59/751 = **7.86%** | 8/345 = **2.32%** | Net gain cao hơn nhờ damage thấp hơn |

Điều này giải thích vì sao chỉ dự đoán “task khó” là chưa đủ. Controller cần đồng thời
ước lượng hai xác suất: Teacher có cứu được artifact sai hay không, và Teacher có làm
hỏng artifact vốn đã đúng hay không.

#### 27.4.3. Difficulty analysis

LiveCodeBench là dataset duy nhất hiện có difficulty labels thật; HumanEval và
BigCodeBench đang lưu `difficulty=unknown`, nên không tự tạo nhãn giả.

| LiveCodeBench L1 | Tasks | SSS | Best single | Gain |
|---|---:|---:|---:|---:|
| Easy | 43 | 55.81% | SVS/CP2: **72.09%** | **+16.28 pp** |
| Medium | 52 | 11.54% | SVS hoặc SSV: 11.54% | +0.00 pp |
| Hard | 79 | 3.80% | Mọi single sequence: 3.80% | +0.00 pp |

Gain Level 1 trên LiveCodeBench tập trung gần như toàn bộ ở Easy. Trên Hard, Teacher
verification tại một checkpoint không cứu thêm task nào. Đây có thể là **solvability
ceiling**: lỗi của Student quá sâu để một local intervention khắc phục, chứ không đơn
thuần vì controller chọn sai checkpoint.

#### 27.4.4. Interaction và strict Pareto frontier

Trong các conditional interaction contrasts, zero interaction chiếm khoảng 96% ở cả
ba Level 2 collections. Positive và negative interactions đều tồn tại với quy mô tương
đương; history của verification có ảnh hưởng thật nhưng thưa.

[Figure — Strict accuracy–cost Pareto frontier](../results/final_report_241026/previews/20_strict_pareto_frontier_ce4fae93e4.jpg)

*Hình 27.6 — Chỉ nối các operating point nondominated. Điểm xám dùng nhiều token hơn nhưng không đạt accuracy cao hơn một điểm khác.*

| Collection | Strict Pareto sequences | Dominated sequences |
|---|---|---|
| HumanEval L2 | SSS, VSS, SVS, SSV, VSV, SVV, VVV | VVS |
| LiveCodeBench L2 | SSS, SVS, VVS, SVV | VSS, SSV, VSV, VVV |
| BigCodeBench L1 | SSS, VSS, SVS, SSV | Không có |
| BigCodeBench Natural L2 | SSS, VSS, SVS, VVS, VVV | SSV, VSV, SVV |

Ví dụ quan trọng nhất là LiveCodeBench: `VVV` bị `SVV` dominate vì vừa tốn nhiều token
hơn vừa có accuracy thấp hơn. Strict Pareto frontier vì vậy phù hợp hơn đường nối toàn
bộ observed points khi trình bày accuracy–cost trong paper.

### 27.5. Multi-verification có đáng chi phí không?

| Collection L2 | Comparable tasks | Multi tốt hơn best single | Kém hơn | Bằng nhau |
|---|---:|---:|---:|---:|
| HumanEval | 163 | 1 | 1 | 161 |
| LiveCodeBench | 171 | 4 | 1 | 166 |
| BigCodeBench Natural | 250 | 6 | 2 | 242 |
| **Tổng** | **584** | **11 (1.88%)** | **4 (0.68%)** | **569 (97.43%)** |

Đây là insight trung tâm cho **Downstream-Aware Budgeted Verification**: trong 97.43%
task, nhánh multi tốt nhất không vượt nhánh single tốt nhất ở outcome cuối; chỉ 1.88%
task nhận thêm lợi ích. Tuy nhiên, ta không biết trước 11 task đó là task nào. Bài toán
nghiên cứu vì vậy không phải “verify càng nhiều càng tốt”, mà là học **giá trị biên của
lần verify tiếp theo** so với opportunity cost của token budget.

Kết quả cũng không có nghĩa single verification luôn đủ: fixed `VVV` vẫn đạt accuracy
cao nhất trên HumanEval và BigCodeBench L2. Nó cho thấy lợi ích multi tập trung thưa,
tạo đúng setting cho learned value/cost model, sequential controller, contextual bandit
và offline RL thay vì fixed sequence.

### 27.6. Dataset hiện phù hợp cho nghiên cứu nào?

Dataset hiện đủ mạnh để nghiên cứu:

- dự đoán `Verification Gain` và Teacher cost tại từng checkpoint;
- single-checkpoint routing và budget-conditioned checkpoint selection;
- learned sequential controller với tối đa một hoặc nhiều intervention;
- accuracy–cost optimization, contextual bandit và offline RL ban đầu;
- helpful/harmful intervention classification và calibration;
- cross-dataset generalization giữa HumanEval, LiveCodeBench và BigCodeBench.

Khi train/evaluate phải giữ các nguyên tắc sau:

1. **Group split theo `task_id`** để mọi sequence của một task nằm cùng split.
2. BigCodeBench L2 là subset của L1; không coi hai bản ghi cùng task là độc lập.
3. Chỉ dùng group counterfactual hoàn chỉnh tương ứng với objective; không tự gán
   missing trajectory thành fail.
4. HumanEval và LiveCodeBench hiện là exploratory; cần freeze split trước vòng tuning
   tiếp theo. BigCodeBench đã có train/validation/test split cố định.
5. Bootstrap và confidence interval phải cluster theo task, không theo trajectory.

### 27.7. Giới hạn và mức độ claim khoa học

- LiveCodeBench còn thiếu bốn task do structured-output parse failure; metric L2 chỉ
  báo cáo trên 171 task paired-complete và không được gọi là 175/175 full-valid.
- Hiện mới có một model pair `Qwen2.5-Coder-7B → Qwen2.5-Coder-32B`, decoding gần
  deterministic. Dataset đủ cho benchmark/policy development hiện tại nhưng chưa đủ
  để claim cross-model generalization.
- Báo cáo descriptive này chưa kèm task-clustered 95% bootstrap confidence intervals.
- Best observed sequence và multi-vs-best-single dùng outcome hậu nghiệm, là analysis
  upper bound chứ không phải deployable policy.
- 9,068 trajectories có tương quan mạnh trong cùng task. Effective sample size phải
  tính theo task/group, không được coi mỗi trajectory là một sample độc lập.

### 27.8. Kết luận nghiên cứu sau full-scale collection

CBV-Bench hiện có **quy mô và cấu trúc counterfactual đủ tốt cho giai đoạn phát triển
budget-aware verification policy**. Full BigCodeBench xác nhận ba điều mà pilot chỉ mới
gợi ý: verification tạo gain dương, checkpoint tối ưu phụ thuộc distribution, và Teacher
có thể gây hại. Level 2 bổ sung insight quan trọng hơn: multi-verification có headroom
nhưng lợi ích tập trung ở rất ít task, trong khi chi phí token tăng mạnh.

Vì vậy contribution phù hợp nhất của benchmark không chỉ là “thêm dữ liệu code”, mà là
cung cấp **paired counterfactual trajectories + measured Teacher cost + multi-checkpoint
histories** để đánh giá chính xác policy phân bổ verification budget. Claim mạnh hơn về
generalization nên được dành cho vòng cross-model/repeated-rollout tiếp theo.

### 27.9. Inventory hiện hành sau BigCodeBench train Level-2 extension (12/11/2026)

Extension mới chọn outcome-blind 150 BigCodeBench tasks thuộc **train split**, đã có
Level 1 hoàn chỉnh nhưng chưa có Level 2. Nó sinh đủ bốn nhánh multi-Verify còn thiếu,
reuse bốn nhánh Level 1 tương thích và không thay đổi validation/test. Vì đây là nâng
cấp các task cũ, tổng số unique task IDs vẫn là 1,434; không được cộng 150 lần nữa vào
task count.

![CBV-Bench inventory sau train Level-2 extension](../results/final_report_241026/previews/21_cbv_data_inventory_after_extension_782705ad17.jpg)

*Hình 27.7 — Inventory hiện hành. Panel (a) so sánh selected/L1/L2 theo dataset;
panel (b) chỉ ra toàn bộ +150 nằm trong BigCodeBench train; panel (c) giữ nguyên
validation và frozen test; panel (d) tóm tắt quy mô và incremental collection cost.*

#### 27.9.1. Tổng hợp toàn bộ dữ liệu hiện có

| Dataset | Unique tasks | L1 complete | L2 trước extension | L2 thêm mới | L2 hiện tại | Complete L2 trajectories |
|---|---:|---:|---:|---:|---:|---:|
| HumanEval | 163 | **163** | 163 | +0 | **163** | 1,304 |
| LiveCodeBench | 175 | **174** | 171 | +0 | **171** | 1,368 |
| BigCodeBench | 1,096 | **1,096** | 250 | **+150** | **400** | 3,200 |
| **Tổng unique** | **1,434** | **1,433** | **584** | **+150** | **734** | **5,872** |

Kết quả quan trọng nhất của extension:

- Level-2 complete tăng từ **584 lên 734 task groups** (+25.7%).
- Train Level-2 tăng từ **381 lên 531 tasks** (+39.4%), tương ứng **4,248 complete
  trajectories** để học policy multi-history.
- BigCodeBench Level-2 tăng từ **250 lên 400 tasks** (+60.0%); riêng train split tăng
  từ 181 lên 331 tasks (+82.9%).
- Level 1 gần như phủ toàn bộ benchmark: **1,433/1,434 tasks**. Level 2 là structured
  subset có đủ tám trajectories, không phải một tập task độc lập.

Phân bố theo frozen split:

| Split | Unique tasks | L1 complete | L2 cũ | L2 thêm | L2 hiện tại | L2 coverage |
|---|---:|---:|---:|---:|---:|---:|
| Train | 1,000 | 1,000 | 381 | **+150** | **531** | 53.1% |
| Validation | 217 | 217 | 98 | +0 | **98** | 45.2% |
| Frozen test | 217 | 216 | 105 | +0 | **105** | 48.4% |
| **Tổng** | **1,434** | **1,433** | **584** | **+150** | **734** | **51.2%** |

Storage hiện chứa **10,268 raw trajectory rows** và **8,668 deduplicated
`(dataset, task_id, sequence)` rows**. Chênh lệch xuất hiện vì một số BigCodeBench task
có cả collection condition Level 1 và Level 2. Khi train hoặc thống kê cross-level phải
deduplicate theo task-sequence, không được coi các bản sao storage là sample độc lập.

#### 27.9.2. Extension accounting và integrity

| Thành phần | Số lượng |
|---|---:|
| BigCodeBench train tasks được nâng lên L2 | **150** |
| Complete extension records | **1,200 = 150 × 8** |
| Level-1 records được reuse | **600 = 150 × 4** |
| Net-new multi-Verify records | **600 = 150 × 4** |
| Incremental Teacher usage | **600 calls / 1,118,929 tokens** |
| Full-tree Teacher accounting, gồm imported L1 | **1,050 calls / 1,851,818 tokens** |

Post-run integrity xác nhận **150/150 tasks** và **1,200/1,200 trajectories** hoàn
chỉnh. Recovery chỉ hoàn tất evaluator records bị thiếu, không gọi lại Student/Teacher;
các immutable cache entries và provenance được giữ nguyên.

#### 27.9.3. Training signal sau khi gộp dữ liệu cũ và mới

[Figure — CBV-Bench train supervision sau extension](../results/final_report_241026/previews/22_cbv_train_signal_after_extension_034d7f1332.jpg)

*Hình 27.8 — Chỉ dùng 531 train tasks có đủ tám nhánh. Panel (a) là final accuracy
của từng observed sequence; panel (b) cho thấy mất cân bằng Helpful/Harmful/No-change;
panel (c) cho thấy net conditional effect phụ thuộc cả dataset lẫn checkpoint.*

Accuracy trên **531 train Level-2 task groups**:

| Sequence | SSS | VSS | SVS | SSV | VVS | VSV | SVV | VVV |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Passed tasks | 205 | 210 | 227 | 226 | 230 | 229 | 240 | **242** |
| Accuracy | 38.61% | 39.55% | 42.75% | 42.56% | 43.31% | 43.13% | 45.20% | **45.57%** |
| Gain so với SSS | — | +0.94 pp | +4.14 pp | +3.95 pp | +4.71 pp | +4.52 pp | +6.59 pp | **+6.97 pp** |

`VVV` tốt nhất khi aggregate train, nhưng **không phải fixed policy tốt nhất trên mọi
dataset**: HumanEval có `SVV = VVV = 84.69%`, LiveCodeBench tốt nhất ở `SVV = 24.51%`
trong khi `VVV = 22.55%`, còn BigCodeBench tốt nhất ở `VVV = 41.09%`. Đây là evidence
trực tiếp rằng checkpoint/history value phụ thuộc distribution và không nên hard-code
một sequence toàn cục.

Single-Verify labels từ baseline `SSS`:

| Checkpoint | Helpful | Harmful | No-change | Net gain | No-change rate |
|---|---:|---:|---:|---:|---:|
| CP1 Planner | 17 | 12 | 502 | +0.94 pp | 94.54% |
| CP2 Coder | **29** | 7 | 495 | **+4.14 pp** | 93.22% |
| CP3 Reviewer | 26 | **5** | 500 | +3.95 pp | 94.16% |
| **Tổng checkpoint rows** | **72** | **24** | **1,497** | — | **93.97%** |

Ba checkpoint của cùng task có tương quan và không được coi là 1,593 task độc lập.
Bảng này mô tả supervision rows: Helpful chỉ chiếm 4.52%, Harmful 1.51%, còn No-change
chiếm 93.97%. Dữ liệu đã sạch và paired-complete nhưng learning problem vẫn khó vì
positive intervention value rất thưa.

Khi tính marginal effect trên **mọi shared-prefix history**, checkpoint tốt nhất cũng
đổi theo dataset:

| Dataset | CP1 net | CP2 net | CP3 net | Insight |
|---|---:|---:|---:|---|
| HumanEval | +0.3 pp | +2.3 pp | **+4.8 pp** | CP3 có giá trị cao nhất |
| LiveCodeBench | **−1.5 pp** | **+3.9 pp** | +1.5 pp | CP1 gây hại ròng; CP2 tốt nhất |
| BigCodeBench | +1.4 pp | **+3.3 pp** | +3.0 pp | CP2/CP3 gần nhau |

#### 27.9.4. Insight nghiên cứu và cách sử dụng đúng

1. **Dataset đủ lớn hơn rõ rệt cho multi-history learning.** 531 train tasks và 4,248
   complete trajectories cung cấp thêm 150 counterfactual trees mà không làm bẩn
   validation/test boundary.
2. **Bottleneck không còn đơn thuần là số row.** Tín hiệu Helpful/Harmful vẫn rất
   thưa; controller cần class-aware learning, calibration và task-level evaluation,
   không chỉ tăng model size.
3. **CP2/CP3 là vùng giá trị chính nhưng không có checkpoint thắng tuyệt đối.** CP2
   có aggregate single gain cao nhất; CP3 mạnh nhất trên HumanEval; CP1 âm trên
   LiveCodeBench conditional histories. Điều này ủng hộ downstream-aware routing.
4. **Multi-Verify có aggregate headroom nhưng không đồng nghĩa luôn verify.** `VVV`
   tăng +6.97 pp trên train aggregate, song nhiều call là No-change và trên
   LiveCodeBench nó kém `SVV`. Accuracy phải luôn báo cáo cùng actual Teacher tokens.
5. **Không dùng các con số train làm confirmatory result.** Chúng phù hợp cho data
   audit, training và hypothesis generation. Model selection chỉ dùng grouped train/CV
   và validation; frozen test vẫn dành cho đánh giá khóa cuối cùng.

Artifacts tái lập:

- [Inventory Markdown](../results/cbv_train_l2_extension_12112026/combined_summary/CBV_data_inventory.md)
- [Machine-readable combined summary](../results/cbv_train_l2_extension_12112026/combined_summary/combined_data_summary.json)
- [Dataset/split inventory](../results/cbv_train_l2_extension_12112026/combined_summary/tasks_by_dataset_split.csv)
- [Train sequence outcomes](../results/cbv_train_l2_extension_12112026/combined_summary/train_level2_sequence_outcomes.csv)
- [Train single-Verify labels](../results/cbv_train_l2_extension_12112026/combined_summary/train_single_verify_labels.csv)
- [Train conditional-effect labels](../results/cbv_train_l2_extension_12112026/combined_summary/train_conditional_effect_labels.csv)
- [Figure generator](../scripts/plot_cbv_data_inventory_extension.py)

### 27.10. Multi-Verification Synergy Audit trên 531 train tasks

Audit mới phân tích **toàn bộ 531 train tasks × 8 trajectories = 4,248 trajectories**,
gồm 381 task cũ và 150 BigCodeBench extension. Phân tích chỉ đọc train artifacts;
không truy cập validation/frozen-test outcomes, không train model và không gọi lại
Student/Teacher.

![Expanded Multi-Verification Synergy Audit](../results/final_report_241026/previews/23_synergy_audit_summary_c9e15b6889.jpg)

*Hình 27.9 — Panel (a) phân rã task theo mức verification thực sự cần; panel (b)
cho thấy 94.77% marginal interventions không đổi final correctness; panel (c) đặt
accuracy cạnh actual Teacher-token cost và làm nổi bật operating point `SVV`.*

| Task-level outcome | Tasks | Tỷ lệ |
|---|---:|---:|
| Đã đúng bằng `SSS` | 205 | 38.61% |
| Baseline sai nhưng một Single-Verify giải được | 50 | 9.42% |
| **Thực sự cần Multi-Verify** | **10** | **1.88%** |
| Không sequence quan sát nào giải được | 266 | 50.09% |

Có **12 strict-synergy tasks**, nhưng chỉ 10 task thực sự bắt buộc Multi-Verify. Hai
task còn lại có một multi sequence mang strict subset synergy nhưng vẫn có single
sequence khác giải đúng. Vì vậy `strict synergy` là thuộc tính sequence-specific;
`requires multiple verify` mới là kết luận task-level mạnh hơn.

Trên 6,372 shared-prefix paired comparisons, Verify là **Helpful 240 lần (3.77%)**,
**Harmful 93 lần (1.46%)** và **No-change 6,039 lần (94.77%)**. CP2 có aggregate net
effect tốt nhất (+3.25 pp với khoảng 1,628 token/call), nhưng checkpoint tốt nhất vẫn
thay đổi theo dataset: HumanEval thiên về CP3, LiveCodeBench thiên về CP2 và CP1 có
net effect âm trên LiveCodeBench.

| Fixed sequence | Accuracy | Mean Teacher tokens/task | Nhận xét |
|---|---:|---:|---|
| `SSS` | 38.61% | 0 | Không verification |
| `SVS` | 42.75% | 1,672 | Single-Verify hiệu quả nhất |
| `SVV` | **45.20%** | **3,675** | Điểm accuracy–cost mạnh |
| `VVV` | **45.57%** | 5,141 | Accuracy cao nhất nhưng đắt nhất |

`SVV` chỉ kém `VVV` **0.38 pp** nhưng tiết kiệm trung bình **1,466 tokens/task
(28.5%)**. Extension 150 tasks bổ sung 2 task thực sự cần Multi-Verify và 3
strict-synergy tasks, nâng tổng tương ứng từ 8 lên 10 và từ 9 lên 12. Extension không
làm synergy rate cao hơn; đóng góp chính là tăng sample support và củng cố kết luận
rằng Multi-Verify hữu ích nhưng hiếm.

Kết luận cho controller design: mặc định nên ưu tiên **Skip hoặc chọn đúng một
checkpoint**, chỉ mở Multi-Verify khi model có evidence mạnh về conditional gain.
Continuation learning khó không phải vì thiếu branch, mà vì signal interaction rất
thưa và No-change chiếm gần 95%.

- [Synergy audit report đầy đủ](../results/darc_v052_synergy_audit/report/darc_v052_multi_verification_synergy_audit.md)
- [Task-level outcome patterns](../results/darc_v052_synergy_audit/tables/task_outcome_patterns.csv)
- [Strict synergy cases](../results/darc_v052_synergy_audit/tables/strict_synergy_cases.csv)
- [Cohort comparison](../results/darc_v052_synergy_audit/tables/cohort_comparison.csv)
- [Figure generator](../scripts/plot_darc_v052_synergy_summary.py)


## 28. DARC v0.2 — Risk/Cost-Aware Controller và frozen-test evaluation

Phần này ghi lại thay đổi từ **DARC v0.1 sang DARC v0.2** và kết quả đánh giá ngày
30/10/2026. Toàn bộ thí nghiệm dùng counterfactual CBV v0.1 đã cache; không gọi lại
Student, Teacher hoặc sinh outcome mới. Model/loss/policy được chọn bằng
**task-grouped out-of-fold predictions trên train**. Frozen test chỉ được nạp sau khi
đã khóa cấu hình; tuy nhiên do partition này từng được xem trong các phân tích DARC/C3
trước đó, kết quả test dưới đây là **exploratory**, không phải untouched confirmatory
evidence.

### 28.1. Thành phần mô hình được giữ nguyên

DARC v0.2 không thay semantic backbone bằng một mạng lớn hơn. Các phần sau được giữ
nguyên để cô lập ảnh hưởng của loss và decision policy:

- frozen semantic encoder `microsoft/unixcoder-base`;
- văn bản dài được chia tối đa 5 chunks, `max_length=512`, stride 480, sau đó cache
  embedding để không encode lại trong mỗi ablation;
- downstream semantic attention với hidden dimension 128, 4 attention heads và
  dropout 0.15;
- ensemble hai neural heads, mỗi member lấy 90% task groups;
- ba value classes: **Harmful / No-change / Helpful**;
- hai cost outputs: expected Teacher tokens và upper-quantile Teacher tokens.

Đầu vào online chỉ chứa task, artifact hiện tại, history đã quan sát, checkpoint và
downstream-role description. Future artifact, actual future cost, `Y_skip`, `Y_verify`
và oracle checkpoint không được dùng làm inference feature.

### 28.2. Những thay đổi chính từ DARC v0.1

| Thành phần | DARC v0.1 | DARC v0.2 | Mục đích |
|---|---|---|---|
| Main value loss | Nhiều biến thể, ranking có thể ảnh hưởng selection | Focal CE hoặc Balanced CE; ranking chỉ là ablation | Tập trung vào Helpful/Harmful hiếm và tách riêng tác dụng ranking |
| Probability calibration | Calibration tổng quát | Global + checkpoint-specific Platt scaling với rare-event shrinkage | Giảm sai lệch xác suất theo CP1/CP2/CP3 |
| Verify rule | Gần với `predicted advantage > 0` | Risk/cost-aware utility | Tránh gọi Teacher khi harmful risk, uncertainty hoặc cost quá cao |
| Wait modeling | Không có so sánh nhẹ Verify-vs-Wait như v0.2 | Train-only shrunk continuation prior | Cho phép chờ checkpoint sau mà không dùng fitted-Q target nhiễu |
| Checkpoint control | Dễ nghiêng mạnh về CP1 | Margin riêng `[0.06, 0.02, 0.00]` | Yêu cầu evidence mạnh hơn ở checkpoint sớm |
| Budget guarantee | Dựa chủ yếu vào predicted cost | Reserve cứng 8,192 tokens trước mỗi call | Không vượt hard Teacher-token budget |

Decision utility tại checkpoint hiện tại:

\[
U_{verify}=P(H)-w_hP(D)-\beta\sigma_A-\lambda C_{pressure}-m_{cp}
\]

\[
U_{wait}=w_{cont}\,V_{future}(dataset,cp)\,
\frac{B_{remaining}}{B_{total}}
\]

Trong đó `H` là Helpful, `D` là Harmful, `sigma_A` là ensemble uncertainty,
`C_pressure` là predicted cost so với allowance hiện tại, và `V_future` chỉ là prior
thấp chiều học từ train OOF. Controller Verify khi call khả thi theo hard reservation
và `U_verify > U_wait`. Đây **không phải fitted-Q** và không nhìn future state tại
inference.

### 28.3. Loss ablation và cấu hình được chọn

| Candidate | Loss | Ranking | Được phép chọn làm main | Train-OOF Helpful AUPRC | Train-OOF Harmful AUPRC | Train-OOF gain r |
|---|---|---:|---:|---:|---:|---:|
| **Focal** | Focal CE, `gamma=2.0` | Không | **Có — được chọn** | **0.065** | 0.021 | **0.032** |
| Balanced | Class-balanced CE, `beta=0.999` | Không | Có | 0.052 | 0.021 | −0.001 |
| Balanced + Ranking | Balanced CE + paired ranking, weight 0.25 | Có | Không, ablation-only | 0.058 | 0.021 | 0.021 |

Ranking loss được giữ để đo contribution nhưng bị loại khỏi main-model selection theo
protocol đã khóa. Cấu hình policy cuối của Focal là:

- harmful weight `2.0`;
- uncertainty penalty `1.0`;
- continuation weight `0.5`;
- checkpoint margins CP1/CP2/CP3 = `0.06/0.02/0.00`;
- expected-cost mode;
- `cost_lambda=0.0`: cost term đã được implement và search nhưng OOF selection không
  xác nhận lợi ích của penalty dương. Hard budget reservation vẫn luôn được áp dụng.

#### 28.3.1. Training dynamics và mức độ hội tụ

Training history thực tế được lưu bên trong từng checkpoint `.pt`. Hình dưới được dựng
lại trực tiếp từ các history này, không train lại model.

[Figure — DARC v0.2 training diagnostics](../results/final_report_241026/previews/24_darc_v02_training_diagnostics_5b6075452f.jpg)

*Hình 28.1 — DARC v0.2 training diagnostics. Panel (a) là mean ± member range của
final-refit objective cho Focal; panel (b) tách các loss contribution; panel (c) là
median best epoch của hai ensemble members trong từng grouped-CV fold. Hai panel đầu
chỉ đo in-sample optimization vì final refit dùng toàn bộ train; chúng không được gọi
là held-out validation curves.*

| Candidate | Grouped-CV median best epochs theo fold | Final refit epochs | Diễn giải |
|---|---:|---:|---|
| **Focal CE** | **61 / 83 / 111** | **100** | Selected; một fold đạt best gần cap 120 |
| Balanced CE | 54 / 39 / 40 | 42 | Dừng sớm và ổn định hơn giữa các fold |
| Balanced CE + Ranking | 42 / 35 / 38 | 38 | Ranking ablation hội tụ sớm hơn nhưng predictor kém hơn Focal |

Kết luận đúng về convergence là **mixed**, không phải “chưa train xong” cũng không phải
“đã hội tụ hoàn toàn”:

1. Final Focal refit đã chạy đủ **100 epochs** được chọn từ train grouped-CV; objective
   trung bình giảm từ khoảng **0.260 xuống 0.008**, không có dấu hiệu numerical
   divergence.
2. Hai CV folds chọn epoch 61 và 83, nhưng fold thứ ba chọn epoch **111/120**. Khoảng
   còn lại nhỏ hơn patience 16, nên evidence chưa đủ để nói mọi fold đã plateau hoàn
   toàn trước cap.
3. Final refit cố ý tắt early stopping và chạy fixed epoch count đã chọn từ CV. Việc
   dùng final-refit monitoring loss để chọn lại epoch sẽ làm sai protocol và có nguy
   cơ leakage.
4. Vì vậy model hiện tại là **trained-to-protocol và dùng được để evaluation**, nhưng
   một ablation tương lai có thể tăng cap lên 160–180 chỉ trong train grouped-CV để
   kiểm tra fold 3; tuyệt đối không chọn epoch bằng frozen test.

### 28.4. Bảng độ chính xác trên validation

| Policy | Accuracy (95% CI) | Gain vs Never | Calls | Teacher tokens | Helpful/Harmful | CP1/CP2/CP3 |
|---|---:|---:|---:|---:|---:|---:|
| Joint MLP + Threshold | **42.40%** [35.94, 48.85] | +3.69 pp | 162 | 250,542 | 9/1 | 107/42/13 |
| DARC v0.1 Full | 41.94% [35.48, 48.39] | +3.23 pp | 181 | 285,324 | 8/1 | 99/71/11 |
| Always CP2 | 41.94% [35.48, 48.39] | +3.23 pp | 207 | 340,647 | 10/3 | 0/207/0 |
| **DARC v0.2 Full** | **41.47%** [35.02, 47.93] | **+2.76 pp** | **140** | **276,021** | **6/0** | **0/3/137** |
| C3 Myopic | 41.47% [35.02, 47.93] | +2.76 pp | 142 | 220,720 | 6/0 | 66/56/20 |
| Never Verify | 38.71% [32.26, 45.16] | 0.00 pp | 0 | 0 | 0/0 | 0/0/0 |

Validation cho thấy v0.2 loại bỏ CP1 bias và harmful selections trong sample này,
nhưng chưa vượt Joint MLP, C3 hoặc v0.1 về accuracy–cost. Đồng thời, bias chuyển gần
như hoàn toàn sang CP3 (`137/140` calls).

[Figure — DARC v0.2 validation accuracy summary](../results/final_report_241026/previews/25_darc_v02_validation_accuracy_summary_f916a8bc20.jpg)

*Hình 28.2 — Full-budget validation accuracy với task-bootstrap 95% CI. DARC v0.2 được
đánh dấu bằng ngôi sao đỏ; đường đứt là Never Verify. Hình này thể hiện uncertainty
của model selection, không phải superiority claim.*

### 28.5. Bảng độ chính xác trên frozen test

Frozen test gồm 216 tasks và dùng protocol `A-single-strict`, tối đa một Teacher call
cho mỗi task. Không policy nào vượt hard token budget.

| Policy | Accuracy (95% CI) | Gain vs Never | Calls | Teacher tokens | Helpful/Harmful | Wasted | CP1/CP2/CP3 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Always CP2 | **36.57%** [30.09, 43.06] | +3.70 pp | 205 | 339,777 | 11/3 | 191 | 0/205/0 |
| Joint MLP + Threshold | 36.11% [29.63, 42.59] | +3.24 pp | 172 | 265,311 | 11/4 | 157 | 111/52/9 |
| **DARC v0.2 Full** | **35.65%** [29.17, 42.13] | **+2.78 pp** | **127** | **254,784** | **6/0** | **121** | **0/2/125** |
| C3 Myopic | 35.19% [29.16, 41.67] | +2.31 pp | 131 | 206,454 | 6/1 | 124 | 49/59/23 |
| DARC v0.1 Full | 33.80% [27.31, 40.28] | +0.93 pp | 184 | 291,765 | 6/4 | 174 | 102/65/17 |
| Never Verify | 32.87% [26.85, 39.35] | 0.00 pp | 0 | 0 | 0/0 | 0 | 0/0/0 |

DARC v0.2 cải thiện **+1.85 pp** so với v0.1, giảm Teacher calls từ 184 xuống 127,
giảm tokens từ 291,765 xuống 254,784 và giảm harmful interventions từ 4 xuống 0.
Hai phiên bản cùng chọn được 6 Helpful cases, nên phần tăng accuracy của v0.2 chủ yếu
đến từ **tránh bốn lần verification gây hại**, không phải phát hiện thêm Helpful.

[Figure — DARC v0.2 strengths scorecard](../results/final_report_241026/previews/26_darc_v02_strengths_scorecard_42b83ea80d.jpg)

*Hình 28.3 — Paper-style strengths scorecard trên các active policies. DARC v0.2 dẫn
đầu ba chỉ số verification-efficiency: 0 harmful interventions, ít Teacher calls nhất
(127), và net benefit cao nhất trên 100 calls. Net benefit được định nghĩa rõ là
`100 × (Helpful − Harmful) / Teacher calls`; đây là efficiency metric, không thay thế
final accuracy. Banner phía dưới giữ kết quả downstream chính: 35.65% accuracy và
+2.78 pp so với Never Verify.*

![DARC v0.2 frozen-test paper summary](../results/final_report_241026/previews/27_darc_v02_frozen_test_paper_summary_5bfb88d4db.jpg)

*Hình 28.4 — Paper-style frozen-test summary. Panel (a) báo cáo accuracy và 95% CI;
panel (b) chỉ dùng full-budget point để tránh rối, đồng thời làm nổi bật thay đổi
v0.1 → v0.2: +1.85 pp accuracy, −12.7% Teacher tokens và 4 → 0 harmful calls. Joint
MLP và Always CP2 vẫn có point accuracy cao hơn, nên hình không hàm ý v0.2 là model
có raw accuracy tốt nhất.*

### 28.6. Diễn giải và giới hạn

1. **Risk control đã cải thiện:** frozen test không có harmful call và không có budget
   overshoot. Đây là cải thiện vận hành rõ so với v0.1.
2. **Value learning vẫn yếu:** Helpful AUPRC = 0.052, Harmful AUPRC = 0.020 và
   predicted-vs-actual gain Pearson `r = -0.005` trên frozen test. Model chưa xếp hạng
   tốt task nào đáng verify.
3. **Phần lớn calls chưa tạo giá trị:** 121/127 calls của v0.2 là No-change, tương
   đương 95.3%; model còn bỏ lỡ 6 Helpful cases.
4. **CP1 bias chưa được giải quyết hoàn toàn theo nghĩa routing:** margin riêng đã loại
   CP1, nhưng controller lại gần như trở thành “đợi CP3”. Cần cải thiện discrimination
   giữa các task/checkpoint thay vì tiếp tục tăng margin thủ công.
5. **Không có superiority claim:** confidence intervals giữa các learned policy chồng
   lấp mạnh. Frozen test đã từng được inspect, vì vậy không được tune tiếp trên cùng
   partition rồi dùng lại để tuyên bố confirmatory improvement.


### 28.7. Data Audit và Observed-Branch Oracle Upper Bound

Phân tích này được chạy hoàn toàn offline trên frozen CBV v0.1; không gọi lại
Student/Teacher và không retrain DARC. Oracle được phép đọc `Y_skip`, `Y_verify` và
actual Teacher cost, nên chỉ là **post-hoc upper bound** để đo headroom của dữ liệu,
không phải policy có thể deploy hoặc target được phép dùng để tune model.

#### 28.7.1. Nhãn có sạch không và có bị mất cân bằng không?

Audit kiểm tra **4,299 paired states thuộc 1,433 task groups**:

- `Delta = Y_verify - Y_skip` đúng ở 4,299/4,299 records;
- value label đúng ở 4,299/4,299 records;
- không có task thiếu CP1/CP2/CP3, baseline disagreement hoặc train/validation/test
  overlap;
- mọi outcome đều binary và mọi Teacher cost đều không âm.

Vì vậy vấn đề hiện tại không phải label bị tính sai. Vấn đề là **rare-event class
imbalance**: No-change chiếm 93.1%–96.3% tùy split/checkpoint.

[Figure — DARC label distribution audit](../results/final_report_241026/previews/28_01_label_distribution_71268f4a94.jpg)

*Hình 28.5 — Phân bố Helpful/Harmful/No-change tại CP1, CP2, CP3 trên train,
validation và frozen test. Train có 1,000 task, validation 217 task và test 216 task;
mỗi task cung cấp đúng một paired state cho mỗi checkpoint.*

| Split | CP1 H/D/N | CP2 H/D/N | CP3 H/D/N |
|---|---:|---:|---:|
| Train | 27 / 15 / 958 | 54 / 14 / 932 | 55 / 9 / 936 |
| Validation | 7 / 1 / 209 | 10 / 3 / 204 | 8 / 0 / 209 |
| Frozen test | 8 / 4 / 204 | 12 / 3 / 201 | 10 / 0 / 206 |

`H/D/N` lần lượt là Helpful, Harmful và No-change. Nhiều sample không tự động tạo
nhiều supervision có ích: train có 3,000 states nhưng chỉ 136 Helpful và 38 Harmful
states. Đây là lý do value learning khó dù dataset đã được thu thập và kiểm tra sạch.

#### 28.7.2. Actual downstream gain và opportunity thực sự

Trên frozen test, mean actual `Delta` là **+1.85 pp tại CP1**, **+4.17 pp tại CP2**
và **+4.63 pp tại CP3**. Tuy nhiên đây là trung bình hậu nghiệm; nó không có nghĩa
mọi task nên đợi CP3.

[Figure — DARC actual gain audit](../results/final_report_241026/previews/29_02_actual_gain_audit_a968ad8933.jpg)

*Hình 28.6 — Panel (a) tách Helpful/Harmful rate và net actual gain theo checkpoint;
panel (b) cho thấy distribution shift theo dataset; panel (c) phân rã 216 test tasks
thành đã đúng, có thể được cứu bởi ít nhất một observed branch, và không có observed
single-VERIFY branch nào cứu được.*

Trong 216 test tasks:

- **71 task (32.9%)** đã đúng khi Never Verify;
- chỉ **19 task (8.8%)** có ít nhất một nhánh VERIFY biến sai thành đúng;
- **126 task (58.3%)** vẫn sai ở mọi observed single-VERIFY branch.

Như vậy data có opportunity thật nhưng khá thưa. Upper bound của protocol hiện tại
không thể vượt `71 + 19 = 90` task đúng nếu chỉ dùng các nhánh đã quan sát và tối đa
một intervention/task.

#### 28.7.3. Oracle trong cùng Teacher-token budget

Với outcome binary, mỗi Helpful intervention đều tăng đúng một task correct. Oracle
chọn checkpoint Helpful rẻ nhất cho từng task, sau đó chọn các task theo actual token
cost tăng dần. Đây là nghiệm exact của bài toán budgeted replay này vì mỗi task có
cùng utility `+1` và chỉ được VERIFY tối đa một lần.

[Figure — DARC observed-branch Oracle](../results/final_report_241026/previews/30_03_oracle_upper_bound_75acf42c7b.jpg)

*Hình 28.7 — Panel (a) so sánh DARC v0.2 với post-hoc Oracle tại cùng actual Teacher
token spend; panel (b) phân rã accuracy. Oracle nhìn actual outcome/cost nên đường tím
là upper bound phân tích, không phải deployable result.*

| DARC budget | DARC actual tokens | DARC accuracy | Oracle cùng actual spend | Selection gap |
|---:|---:|---:|---:|---:|
| 0% | 0 | 32.87% | 32.87% | 0.00 pp |
| 25% | 80,145 | 33.80% | **41.67%** | 7.87 pp |
| 50% | 166,165 | 33.80% | **41.67%** | 7.87 pp |
| 75% | 253,017 | 35.65% | **41.67%** | 6.02 pp |
| 100% | 254,784 | **35.65%** | **41.67%** | **6.02 pp** |

Oracle đạt ceiling **90/216 = 41.67%** chỉ với **19 calls và 29,883 actual Teacher
tokens**. Checkpoint rẻ nhất trong 19 Helpful tasks phân bố CP1/CP2/CP3 = **7/10/2**,
trong khi DARC full chọn **0/2/125**. Do đó CP3 có unconditional mean gain cao nhất
nhưng không phải cost-aware optimum cho phần lớn task có thể cứu.

#### 28.7.4. DARC chọn sai hay dữ liệu không có cơ hội?

**Cả hai cùng tồn tại, nhưng lỗi selection là vấn đề trực tiếp lớn hơn.**

Trong 19 rescuable tasks, DARC:

- chọn đúng Helpful checkpoint cho **6 task**;
- gọi Teacher nhưng chọn sai checkpoint ở **7 task** có Helpful alternative;
- không gọi Teacher ở **6 task** còn lại;
- tổng cộng gọi 127 lần nhưng **121/127 (95.3%)** là No-change.

DARC chỉ thu được **6/19 = 31.6% available task-level gain**. Vì Oracle còn tăng
được từ 35.65% lên 41.67% ngay tại cùng actual spend, không thể kết luận data không
cung cấp đủ cơ hội. Đồng thời 19/216 là positive base rate thấp, nên model đang phải
xếp hạng rare Helpful states giữa rất nhiều No-change states.

Ưu tiên tiếp theo nên là:

1. cải thiện Helpful ranking/AUPRC thay vì tăng số Teacher calls;
2. học so sánh checkpoint trong cùng task để tránh “đợi CP3 cho gần như mọi task”;
3. đánh giá cost-aware top-k/ranking loss trên train grouped-CV nhưng không tune lại
   trên frozen test đã inspect;
4. báo cáo cả `gain capture = selected Helpful / rescuable tasks` và wasted-call rate,
   không chỉ final accuracy.

Artifacts tái lập:

- [Data Audit + Oracle report](../results/darc_v02_29102026/data_audit_oracle/report/darc_data_audit_oracle.md)
- [Label distribution table](../results/darc_v02_29102026/data_audit_oracle/tables/label_distribution.csv)
- [Gain by dataset/checkpoint](../results/darc_v02_29102026/data_audit_oracle/tables/gain_by_dataset_checkpoint.csv)
- [Per-task Oracle choices](../results/darc_v02_29102026/data_audit_oracle/tables/test_task_oracle.csv)
- [Oracle vs DARC table](../results/darc_v02_29102026/data_audit_oracle/tables/oracle_vs_darc.csv)
- [Reproducible analysis script](../scripts/analyze_darc_data_oracle.py)

## 29. DARC v0.3 — Hierarchical Outcome và Risk-Calibrated Verification

DARC v0.3 được phát triển hoàn toàn trên train/grouped-OOF và **217 validation
tasks**. Pipeline không load 216 frozen-test tasks, không gọi lại Student/Teacher và
không sinh lại counterfactual outcomes. Mục tiêu của vòng này là kiểm tra ba đề xuất:
hierarchical outcome head, imbalance-aware loss và policy kết hợp gain/risk/cost.

> **Kết luận validation:** giữ **flat 3-class head + Focal CE + ensemble 3 model +
> risk/cost-aware policy** làm development candidate. Hierarchical outcome head bị
> loại vì không tạo trade-off accuracy–cost tốt hơn. Đây chưa phải confirmatory
> frozen-test result và chưa đủ để claim superiority.

### 29.1. Thay đổi kiến trúc và decision flow

Các thành phần Frozen UniXcoder, chunked embedding cache, State Fusion, downstream
attention và hai cost heads được giữ nguyên. Ensemble tăng từ hai lên ba members.
Các hierarchical ablations factorize outcome như sau:

```text
P(Change)   = sigmoid(change_logit)
P(Helpful)  = P(Change) × P(Helpful | Change)
P(Harmful)  = P(Change) × (1 - P(Helpful | Change))
P(NoChange) = 1 - P(Change)
```

Direction loss chỉ được tính trên Helpful/Harmful states; No-change không bị gán một
direction target giả. Controller mới dùng thông tin có tại checkpoint hiện tại:

```text
risk_gain     = P(Helpful) - w_h P(Harmful) - beta × ensemble_uncertainty
value_density = risk_gain / (predicted_cost / reference_cost)^alpha
verify_utility = value_density - lambda × budget_pressure - checkpoint_margin
```

Mỗi task vẫn tối đa một Teacher call. Online admission dùng predicted cost và hard
8,192-token reservation; actual future cost/outcome chỉ dùng để chấm offline replay,
không được dùng để ra quyết định.

### 29.2. Loss/head ablation

| Candidate | Outcome head | Loss | OOF Helpful AUPRC | OOF Harmful AUPRC | OOF gain r |
|---|---|---|---:|---:|---:|
| **Loss-only flat focal** | Flat H/N/D | Focal CE | **0.059** | **0.049** | 0.037 |
| Hierarchical natural | Change → direction | Natural BCE | 0.056 | 0.017 | **0.041** |
| Hierarchical balanced | Change → direction | Balanced BCE | 0.049 | 0.029 | 0.007 |
| Hierarchical focal | Change → direction | Focal BCE | 0.057 | 0.044 | 0.021 |

Train-OOF ban đầu chọn `hierarchical_focal`, nhưng predeclared validation gate yêu
cầu đồng thời: accuracy không thấp hơn v0.2, actual Teacher tokens thấp hơn v0.2 và
không tăng Harmful calls. Chỉ `loss_only_flat_focal` qua cả ba điều kiện nên được
khóa làm DARC v0.3 development candidate trước mọi frozen-test evaluation tương lai.

[Figure — DARC v0.3 predictive ablations](../results/final_report_241026/previews/31_darc_v03_predictive_ablation_4bac80c1e6.jpg)

Natural hierarchical đạt validation Helpful AUPRC cao nhất `0.077`, nhưng không tạo
downstream policy tốt nhất. Ngược lại flat focal chỉ đạt `0.051` Helpful AUPRC nhưng
chọn được policy tốt hơn. Vì positive event rất thưa, một metric predictive đơn lẻ
không thay thế được end-to-end matched-budget evaluation.

### 29.3. Training dynamics

[Figure — DARC v0.3 training diagnostics](../results/final_report_241026/previews/32_darc_v03_training_diagnostics_1f659b31de.jpg)

Đường là median của ba ensemble members; vùng mờ là member-wise range. Final refit
dùng số epoch đã chọn từ grouped train-OOF và không early-stop trên validation. Các
loss giữa flat focal và hierarchical BCE có thang đo khác nhau nên chỉ đọc xu hướng
hội tụ trong từng curve, không so sánh trực tiếp độ cao giữa các variants. Candidate
được chọn chạy 99 epochs; objective/NLL tiếp tục giảm đến cuối, vì vậy kết quả hiện
tại không chứng minh rằng mọi head đã đạt cùng mức tối ưu hóa.

### 29.4. Validation accuracy–cost result

| Policy | Accuracy (95% CI) | Calls | Actual tokens | Helpful | Harmful | No-change | CP1/CP2/CP3 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **DARC v0.3 flat focal** | **42.86% [35.94, 49.31]** | 139 | **244,872** | 9 | **0** | 130 | 0/58/81 |
| DARC v0.3 hierarchical focal | 42.86% [35.94, 49.31] | 161 | 293,220 | 9 | 0 | 152 | 0/65/96 |
| DARC v0.2 Full | 41.47% [34.56, 47.93] | 140 | 276,446 | 6 | 0 | 134 | 0/2/138 |
| Joint MLP + Threshold | 42.40% [35.94, 48.85] | 162 | 250,542 | 9 | 1 | 152 | 107/42/13 |
| Always CP3 | 41.47% [34.56, 47.93] | 172 | 340,664 | 6 | 0 | 166 | 0/0/172 |
| Never Verify | 38.71% [32.26, 45.16] | 0 | 0 | 0 | 0 | 0 | 0/0/0 |

![DARC v0.3 validation accuracy-cost](../results/final_report_241026/previews/33_darc_v03_accuracy_cost_4d17a9d26c.jpg)

[Figure — DARC v0.3 decision efficiency](../results/final_report_241026/previews/34_darc_v03_decision_efficiency_e89de1f1ba.jpg)

So với v0.2, candidate mới tăng **+1.39 pp** validation accuracy và giảm **31,574
tokens (11.4%)**, đồng thời tăng Helpful selections từ 6 lên 9 và vẫn giữ Harmful =
0. So với Joint MLP, accuracy cao hơn 0.46 pp, dùng ít hơn 5,670 tokens và bỏ harmful
call duy nhất. Tuy nhiên các 95% CI chồng lấp mạnh; đây là evidence phát triển chứ
không phải bằng chứng statistically significant về superiority.

Routing bớt lệch CP3: v0.2 chọn CP1/CP2/CP3 = `0/2/138`, còn v0.3 chọn
`0/58/81`. Dù vậy **130/139 calls (93.5%) vẫn No-change**, nên vấn đề chính vẫn là
rare-event discrimination chứ không phải thiếu số Teacher calls.

Controller overhead cũng được tách rõ: cold semantic encoding đã ghi nhận khoảng
22.5 giây cho 651 states (34.6 ms/state), còn warm-cache load khoảng 0.035 giây và
ba neural heads khoảng 0.020 giây. Các con số compute này được báo cáo riêng, không
được quy đổi hoặc che bên trong Teacher-token budget.

### 29.5. Đề xuất nào được ủng hộ?

1. **Imbalance-aware focal loss: được ủng hộ ở mức validation.** Flat focal là biến
   thể duy nhất qua accuracy/cost/risk gate.
2. **Hierarchical outcome head: bị bác bỏ trong v0.3.** Nó có thể đạt cùng 42.86%
   nhưng cần thêm 48,348 tokens so với flat focal; balanced/natural còn giảm accuracy.
3. **Risk/cost-aware decision: có tín hiệu tích cực.** Nó giảm CP3 bias, không chọn
   harmful intervention và đạt trade-off tốt hơn v0.2 trên validation.
4. **Predictive value learning vẫn yếu.** Validation Helpful AUPRC chỉ 0.048–0.077,
   gain Pearson chỉ 0.016–0.027; improvement downstream chưa đồng nghĩa model đã học
   được counterfactual value mạnh và ổn định.
5. **Frozen test vẫn bị khóa.** Không được tiếp tục tune trên validation sau khi đã
   chốt candidate rồi gọi đó là confirmatory. Bước kế tiếp hợp lệ là đăng ký trước
   evaluation protocol và chỉ chạy frozen test một lần, hoặc tạo external holdout mới.

Artifacts:

- [DARC v0.3 validation report](../results/darc_v03_30102026/report/darc_v03_validation_report.md)
- [Selection manifest](../results/darc_v03_30102026/selection_manifest.json)
- [Validation policy table](../results/darc_v03_30102026/tables/validation_policy_results.csv)
- [Failure metrics](../results/darc_v03_30102026/tables/validation_failure_metrics.csv)
- [Selected model](../results/darc_v03_30102026/models/darc_v03_selected.pt)

### 29.6. Locked frozen-test evaluation

Sau khi candidate và policy đã được khóa, evaluator riêng chỉ load
`darc_v03_selected.pt`, calibrator, continuation prior và policy trong selection
manifest. Không có training, calibration hay policy tuning trên test. Tuy nhiên frozen
test này đã từng được inspect ở các phase trước, nên đây là **exploratory
generalization audit**, không phải untouched confirmatory evaluation.

| Policy | Validation accuracy | Frozen-test accuracy (95% CI) | Test gain | Test calls | Test tokens | Test H/D/N | Test CP1/CP2/CP3 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **DARC v0.3 flat focal** | **42.86%** | 35.65% [29.63, 42.13] | +2.78 pp | 135 | **243,161** | 6/0/129 | 0/42/93 |
| DARC v0.2 Full | 41.47% | 35.65% [29.17, 42.13] | +2.78 pp | 127 | 254,784 | 6/0/121 | 0/2/125 |
| Joint MLP + Threshold | 42.40% | 36.11% [30.09, 42.59] | +3.24 pp | 172 | 265,311 | 11/4/157 | 111/52/9 |
| Always CP3 | 41.47% | **37.50% [31.02, 43.98]** | **+4.63 pp** | 166 | 338,849 | 10/0/156 | 0/0/166 |
| Never Verify | 38.71% | 32.87% [26.85, 39.35] | 0.00 pp | 0 | 0 | 0/0/0 | 0/0/0 |

[Figure — DARC v0.3 validation and frozen-test generalization](../results/final_report_241026/previews/35_darc_v03_validation_test_summary_7254aa6242.jpg)

Validation-to-test accuracy của v0.3 giảm **7.21 pp**, từ 42.86% xuống 35.65%.
Helpful AUPRC gần như không đổi (`0.051 → 0.052`), nhưng gain correlation giảm
`0.023 → 0.011`; model vẫn chưa ranking intervention value tốt.

#### Paired full-budget comparison

| Comparator | v0.3 difference (95% paired CI) | v0.3 wins/losses/ties | Exact McNemar p | Token difference |
|---|---:|---:|---:|---:|
| DARC v0.2 | +0.00 pp [−1.85, +1.85] | 2/2/212 | 1.000 | **−11,623** |
| Joint MLP | −0.46 pp [−4.17, +2.78] | 7/8/201 | 1.000 | **−22,150** |
| Always CP3 | −1.85 pp [−3.70, −0.46] | 0/4/212 | 0.125 | **−95,688** |
| Never Verify | **+2.78 pp [+0.93, +5.09]** | 6/0/210 | 0.031 | +243,161 |

Điểm chính là v0.3 **không tăng test accuracy so với v0.2**, nhưng giữ cùng 35.65%
với ít hơn 11,623 Teacher tokens, tương đương giảm **4.6%**. So với Never Verify,
v0.3 cứu sáu task và không phá task nào; exact paired `p=0.031`. Vì test đã từng
được quan sát, p-value này chỉ mô tả evidence, không biến kết quả thành confirmatory.

Always CP3 có raw test accuracy cao nhất nhưng tốn thêm 95,688 tokens. Tại cap đúng
bằng 243,161 tokens của v0.3, các discrete operating points không vượt cap là:

| Policy | Best observed accuracy dưới cap | Tokens | Ghi chú |
|---|---:|---:|---|
| **DARC v0.3** | **35.65%** | 243,161 | Full locked policy |
| Joint MLP | 35.19% | 166,419 | 50% grid point |
| DARC v0.2 | 34.72% | 167,024 | 50% grid point |
| Always CP3 | 34.72% | 166,061 | 50% grid point |

Không nên diễn giải bảng này thành continuous Pareto superiority: budget grid khá
thưa và các baseline còn bỏ trống khoảng 76k tokens ở điểm hợp lệ gần nhất. Frontier
cho thấy Joint/CP3 đạt 36.11% khi chi khoảng 252k tokens, chỉ cao hơn cap v0.3 khoảng
9k tokens.

[Figure — DARC v0.3 frozen-test frontier](../results/final_report_241026/previews/36_darc_v03_frozen_test_frontier_334b66d1b9.jpg)

#### Kết luận sau frozen test

1. **Risk safety generalize:** v0.3 vẫn có 0 Harmful calls.
2. **Efficiency cải thiện vừa phải:** cùng accuracy với v0.2 nhưng giảm 4.6% tokens.
3. **Validation accuracy gain không generalize:** v0.3 không vượt v0.2, Joint hoặc
   Always CP3 về raw test accuracy.
4. **Checkpoint diversification chưa tạo thêm Helpful:** chuyển từ gần toàn CP3 sang
   CP2/CP3 = 42/93 nhưng vẫn chỉ chọn 6 Helpful cases như v0.2.
5. **Wasted calls vẫn rất cao:** 129/135 = 95.6% selections là No-change; v0.3 chỉ
   capture 6/19 rescuable frozen-test tasks.
6. Mọi thay đổi tiếp theo sau khi đọc kết quả này cần external/newly frozen holdout
   nếu muốn đưa ra paper-level confirmatory claim.

Frozen-test artifacts:

- [Validation + frozen-test report](../results/darc_v03_30102026/test_evaluation/report/darc_v03_validation_frozen_test_report.md)
- [Evaluation manifest](../results/darc_v03_30102026/test_evaluation/evaluation_manifest.json)
- [Paired policy comparison](../results/darc_v03_30102026/test_evaluation/tables/paired_policy_comparison.csv)
- [Budget-matched comparison](../results/darc_v03_30102026/test_evaluation/tables/budget_matched_comparison.csv)
- [Locked test runner](../scripts/run_darc_v03_locked_test.sh)

## 30. DARC v0.5 — Conservative Budget-Aware Offline RL sau budget-state fix

DARC v0.5 mở rộng DARC v0.4 từ một predictor giá trị tức thời thành controller
offline-RL hữu hạn ba checkpoint. Thí nghiệm này chỉ dùng **381 train tasks** và
**98 validation tasks** có đủ tám nhánh Level-2; frozen test không được load,
Student/Teacher không được gọi lại và mọi outcome/cost đều đến từ CBV replay đã lưu.

> **Kết luận validation:** `myopic_targets@i0` là development candidate. Nó đạt
> cùng **52.04% accuracy** với C3 Myopic/Continuation nhưng chỉ dùng **186,867
> Teacher tokens**, ít hơn khoảng **46–48%**. Đây là bằng chứng về efficiency trên
> validation, chưa phải bằng chứng DARC có raw accuracy hoặc test generalization
> tốt hơn C3.

### 30.1. Model flow và thay đổi budget semantics

![DARC v0.5 model and budget flow](../results/final_report_241026/previews/37_darc_v05_budget_semantics_flow_8c2674be1e.jpg)

*Hình 30.1 — DARC v0.5 chỉ encode state quan sát được. Per-task allowance đi vào
budget-conditioned value model và dynamic token price; strict action gate dùng
global remaining budget. Actual future cost/outcome chỉ xuất hiện sau action hoặc
trong offline target, không phải inference feature.*

Ba đại lượng trước đây dễ bị nhập nhằng nay được tách rõ:

| Đại lượng | Vai trò | Có quyết định hard feasibility? |
|---|---|---:|
| `global_remaining_budget` | Ledger actual Teacher tokens chung cho toàn replay | **Có** |
| `per_task_allowance` | Allocation/shadow price và budget-conditioning feature | Không |
| `hard_call_token_cap = 8192` | Reserve bảo thủ cho một Teacher call | Có, nhưng chỉ so với global ledger |

Bug cũ so trực tiếp các training allowances `[0, 1228, 2456, 3684, 4912]` với
reserve `8192`, khiến mọi Verify target bị mask. Sau sửa, allowance dương luôn có
forced-Verify supervision; allowance 0 vẫn mask Verify đúng chủ đích. Online replay
chỉ admit Verify nếu global ledger còn reserve và predicted call cost fit; actual cost
được charge sau khi action đã cố định, nên không dùng future realized cost để chọn.

### 30.2. Input và representation

Mỗi observable shared-prefix state tạo một training example. Train có
`381 × 7 = 2,667` states; validation có `98 × 7 = 686` states, tương ứng prefix
`START, S, V, SS, SV, VS, VV`.

| Input block | Nội dung | Cách encode |
|---|---|---|
| Semantic task state | Problem/task, current artifact, preceding artifacts/history | Frozen UniXcoder, chunk cache |
| Workflow context | Current checkpoint/role và downstream agent roles/dependencies | Segment projection + downstream multi-head attention |
| Metadata | Dataset/checkpoint và observable structural features | Standardized numeric vector |
| Action prefix | Tối đa hai action trước: padding/Skip/Verify = `0/1/2` | Learned action embedding |
| Budget condition | Allowance fraction, log-normalized allowance, clipped relative allowance | 3-D budget projection |

`global_remaining_budget` không được trộn vào semantic network như một proxy cho
future outcome. Nó được controller đọc ở strict feasibility gate. Model cũng không
nhận future artifact, actual future Teacher cost, final correctness hay oracle-best
descendant làm input.

### 30.3. Output heads, target và loss

Shared trunk có bốn output heads:

| Output | Kích thước | Ý nghĩa |
|---|---:|---|
| `Q_success(S), Q_success(V)` | 2 | Xác suất final correctness nếu chọn action rồi theo continuation policy |
| `Q_cost(S), Q_cost(V)` | 2 | Cumulative downstream Teacher tokens của trajectory tương ứng |
| `P(Harmful, No-change, Helpful)` | 3 | Risk/effect class của Verify so với Skip |
| `immediate_verify_cost` | 1 | Predicted token cost của Teacher call hiện tại |

Ensemble tạo thêm:

```text
advantage             = Q_success(V) - Q_success(S)
advantage_uncertainty = std_member(advantage)
additional_cost       = max(Q_cost(V) - Q_cost(S), 0)
```

Training objective kết hợp masked BCE cho `Q_success`, Smooth-L1 cho cumulative và
immediate log-cost, cùng class-balanced focal CE cho effect class. Gradient được
clip; checkpoint chọn bằng validation Q-success/Q-cost loss. Cross-fitting theo task
ngăn target task đi vào continuation model dùng để tạo target cho chính nó.

Q-target không lấy `max` trên các future descendants. Với từng state và allowance,
pipeline force Skip hoặc Verify, sau đó đi đúng một observable continuation policy:

```text
policy-aware target: forced action → learned/fixed continuation → recorded terminal outcome
myopic target:       forced action → Skip mọi checkpoint còn lại → recorded terminal outcome
```

Candidate được chọn là **myopic iteration 0**. Iteration 1/continuation không cải
thiện accuracy–cost trade-off, cho thấy bootstrapped future value hiện vẫn thêm nhiễu
hơn giá trị.

### 30.4. Verify-target coverage sau sửa lỗi

| Split | Positive-budget rows | Verify-supervised | Coverage |
|---|---:|---:|---:|
| Train, mỗi variant/seed/iteration | 10,668 | 10,668 | **100%** |
| Validation, mỗi variant/seed/iteration | 2,744 | 2,744 | **100%** |
| Allowance = 0 | — | 0 | Mask đúng chủ đích |

Pipeline nay fail-fast trước epoch đầu nếu bất kỳ allowance dương nào có toàn bộ
Verify targets bị mask. Mọi validation replay đều có `max_budget_overshoot = 0`.

### 30.5. Accuracy–cost result

![DARC v0.5 và C3 cùng accuracy trên 98 validation task với mức dùng Teacher tokens khác nhau](../results/final_report_241026/previews/darc_v05_vs_c3_matched_accuracy.jpg)

*Hình 30.2. DARC v0.5 Myopic i0, C3 Continuation và C3 Myopic cùng đạt 52.04%
ở full budget. DARC dùng ít hơn lần lượt 45.9% và 47.7% Teacher tokens.*

![Hình gốc — validation frontier và so sánh chi phí](../results/final_report_241026/previews/38_darc_v05_efficiency_summary_e366183f2e.jpg)

*Hình gốc của mục 30.5. Panel trái theo dõi accuracy–cost trên các mức budget,
panel phải so sánh chi phí tại full budget.*

| Policy | Accuracy (95% task bootstrap CI) | Actual tokens | Calls | Helpful / Harmful / No-change |
|---|---:|---:|---:|---:|
| **DARC v0.5 Myopic i0** | **52.04% [41.84, 62.24]** | **186,867** | **116.3** | 5.3 / 0.3 / 110.7 |
| DARC v0.4 Myopic | 51.70% [41.84, 61.56] | 203,929 | 121.0 | 4.7 / 0.0 / 116.3 |
| C3 MultiHistory Continuation | **52.04% [41.84, 62.24]** | 345,349 | 206.0 | 6.0 / 1.0 / 199.0 |
| C3 MultiHistory Myopic | **52.04% [41.84, 62.24]** | 357,291 | 211.0 | 5.0 / 0.0 / 206.0 |
| Always VVV | 51.70% [41.84, 61.56] | 473,895 | 267.7 | 5.3 / 0.7 / 261.7 |
| Never Verify | 46.94% [36.73, 57.14] | 0 | 0 | 0 / 0 / 0 |

Matched budget cho thấy DARC đạt plateau sớm hơn:

| Budget grid | DARC v0.5 Myopic i0 | C3 Myopic | C3 Continuation |
|---:|---:|---:|---:|
| 25% | **51.36% / 108K** | 48.64% / 113K | 48.64% / 113K |
| 50% | **52.04% / 169K** | 50.68% / 234K | 51.02% / 233K |
| 75% | **52.04% / 181K** | 52.04% / 353K | 52.04% / 345K |
| 100% | **52.04% / 187K** | 52.04% / 357K | 52.04% / 345K |

Tại full budget, DARC giảm `170,424` tokens so với C3 Myopic (**47.7%**) và
`158,482` tokens so với C3 Continuation (**45.9%**) trong khi task-level outcomes
giống hệt C3 trên cả 98 validation tasks. Do đó paired accuracy difference là
`0.00 pp`, không phải accuracy win.

So với DARC v0.4 Myopic, v0.5 tăng `+0.34 pp` và giảm `17,062` tokens, nhưng chỉ có
`1 win / 0 loss / 97 ties`, paired permutation `p = 1.0`; không có statistical
evidence rằng raw accuracy đã tăng.

### 30.6. Training dynamics, insight và giới hạn

[Figure — DARC v0.5 training curves](../results/final_report_241026/previews/39_training_loss_9de18dc20a.jpg)

Các insight chính:

1. **Budget-state fix có hiệu lực:** Verify targets không còn biến mất và strict
   actual-token budget không bị overshoot.
2. **Contribution mạnh nhất hiện tại là efficiency:** cùng validation accuracy với
   C3 nhưng giảm gần một nửa Teacher tokens/calls.
3. **Myopic vẫn thắng continuation:** policy iteration 1 không tạo thêm accuracy;
   learned future value hiện chưa đủ ổn định để biện minh cho bootstrapping sâu hơn.
4. **No-change vẫn thống trị:** `110.7/116.3 ≈ 95.2%` DARC calls không đổi final
   correctness. Helpful precision khoảng 4.6%, tốt hơn C3 nhưng vẫn thấp.
5. **Seed stability còn yếu:** ba seeds dùng khoảng `109K`, `209K`, `243K` tokens
   nhưng đều đạt 52.04%. Policy tìm được cùng outcome với call volume rất khác nhau.
6. **CI còn rộng:** validation chỉ có 98 tasks và model/policy selection cùng dùng
   validation. Không được gọi đây là confirmatory superiority hoặc test result.

Hướng tiếp theo hợp lý là giữ candidate `myopic_targets@i0`, cải thiện seed-stable
Helpful ranking và giảm No-change calls trước khi mở frozen/external test. Không nên
tăng số policy iterations chỉ vì model đã có continuation head.

### 30.7. Single-Verify-constrained replay

Audit mới replay lại đúng policy DARC v0.5 Myopic iteration 0 trên cùng 98 validation
tasks và ba seeds. Sau Verify đầu tiên, mọi Verify proposal tiếp theo bị force thành
Skip; environment vẫn đi theo đúng branch artifact mới. Không retrain và không dùng
frozen test.

[Figure — Single-Verify accuracy–token frontier](../results/final_report_241026/previews/40_accuracy_token_frontier_48624c8195.jpg)

| Budget cap | DARC unrestricted | DARC Single-Verify | Token giảm | Accuracy delta |
|---:|---:|---:|---:|---:|
| 120K | **51.36% / 107.7K** | 50.34% / **77.7K** | 27.8% | -1.02 pp |
| 240K | **52.04% / 168.8K** | 50.34% / **83.7K** | 50.4% | -1.70 pp |
| 361K | **52.04% / 180.9K** | 50.34% / **84.9K** | 53.1% | -1.70 pp |
| 481K | **52.04% / 186.9K** | 50.34% / **88.1K** | 52.9% | -1.70 pp |

Single-Verify loại được khoảng một nửa Teacher tokens/calls nhưng chưa giữ nguyên
accuracy. Paired CI của chênh lệch accuracy vẫn chạm 0, vì vậy chưa có statistical
evidence rõ rằng constraint làm giảm accuracy; quan sát thực tế tương ứng chỉ 1–2
task tùy seed. Hai loss cases là `HumanEval/142` và `LiveCodeBench/3736`: policy
Verify quá sớm tại CP1 (`VVV → VSS`), trong khi `SVS`, hoặc `SSV`, đã đủ giải đúng.
Do đó failure không chứng minh cần Multi-Verify; nó cho thấy cần học **chọn đúng một
checkpoint/Verify Now vs Wait**, thay vì chỉ áp hard cap sau Verify đầu tiên.

Tại 240K, DARC unrestricted đạt 52.04% với 168.8K tokens; C3 chỉ đạt 50.68% với
234.1K. Tại high budget, C3 cần khoảng 353–357K tokens để đạt cùng 52.04%, nên vẫn
bị DARC unrestricted Pareto-dominated. Single-Verify là operating point rất tiết
kiệm nhưng chấp nhận khoảng 1.70 pp accuracy loss.

- [Single-Verify audit report](../results/darc_v05_offline_rl/single_verify_audit/report/darc_v05_single_verify_audit.md)
- [Matched paired comparisons](../results/darc_v05_offline_rl/single_verify_audit/tables/paired_policy_comparisons.csv)
- [Loss-case analysis](../results/darc_v05_offline_rl/single_verify_audit/tables/loss_case_analysis.csv)

Artifacts tái lập:

- [DARC v0.5 validation report](../results/darc_v05_offline_rl_budgetfix_31102026/report/darc_v05_offline_rl_report.md)
- [Target coverage audit](../results/darc_v05_offline_rl_budgetfix_31102026/tables/target_coverage.csv)
- [Aggregate results](../results/darc_v05_offline_rl_budgetfix_31102026/tables/aggregate_results.csv)
- [Paired comparisons](../results/darc_v05_offline_rl_budgetfix_31102026/tables/paired_comparisons.csv)
- [Selection manifest](../results/darc_v05_offline_rl_budgetfix_31102026/selection_manifest.json)
- [Figure generator](../scripts/plot_darc_v05_budgetfix_report.py)

### 30.8. Scaling Myopic iteration 0 từ 381 lên 531 Level-2 train tasks

Thí nghiệm scaling giữ nguyên kiến trúc DARC v0.5, initialization từ v0.4,
`myopic_targets@iteration_0`, optimizer, policy grid, ba seed và strict global-token
replay. Thay đổi duy nhất là bổ sung 150 BigCodeBench Level-2 train tasks vào 381
task ban đầu. Validation vẫn là đúng 98 task cũ; reference budget vẫn là 4,912
tokens/task. Audit xác nhận train/validation overlap bằng 0, metadata model–prompt–workflow
tương thích và frozen test không được load.

![DARC v0.5 381-vs-531 matched-budget frontier](../results/final_report_241026/previews/41_accuracy_cost_pareto_b95460c219.jpg)

*Hình 30.3 — Accuracy–actual-token frontier trên cùng 98 validation tasks. DARC-531
không tạo điểm Pareto mới; frontier tốt nhất vẫn thuộc DARC-381.*

| Budget | DARC-381 Myopic i0 | DARC-531 Myopic i0 | C3 Myopic | Nhận xét về DARC-531 |
|---:|---:|---:|---:|---|
| 0% | 46.94% / 0 | 46.94% / 0 | 46.94% / 0 | Never-Verify baseline |
| 25% | **51.36% / 107.7K** | 50.34% / 112.4K | 48.64% / 113.0K | Kém DARC-381 `-1.02 pp`; hơn C3 `+1.70 pp` |
| 50% | **52.04% / 168.8K** | 51.36% / 202.6K | 50.68% / 234.1K | Kém DARC-381 `-0.68 pp`; vẫn tiết kiệm hơn C3 |
| 75% | **52.04% / 180.9K** | 52.04% / 229.1K | 52.04% / 353.4K | Cùng accuracy, DARC-381 rẻ nhất |
| 100% | **52.04% / 186.9K** | 52.04% / 239.8K | 52.04% / 357.3K | DARC-531 rẻ hơn C3 nhưng đắt hơn DARC-381 |

Full-budget behavior trung bình trên ba seed:

| Policy | Accuracy (95% task CI) | Tokens | Calls | Helpful / Harmful / No-change |
|---|---:|---:|---:|---:|
| **DARC-381 Myopic i0** | **52.04% [41.84, 62.24]** | **186,867** | **116.3** | 5.3 / 0.3 / 110.7 |
| DARC-531 Myopic i0 | **52.04% [41.84, 62.24]** | 239,808 | 147.0 | 5.7 / 0.7 / 140.7 |
| C3 MultiHistory Myopic | **52.04% [41.84, 62.24]** | 357,291 | 211.0 | 5.0 / 0.0 / 206.0 |

#### Observed evidence

1. **Không có accuracy gain từ 150 task mới.** Tại full budget, DARC-531 và
   DARC-381 giải đúng cùng task-level outcomes: `0 win / 0 loss / 98 ties`, accuracy
   delta `0.00 pp` và `p = 1.0`.
2. **Hiệu quả token giảm so với DARC-381.** DARC-531 dùng thêm `52,941` tokens
   (`+28.3%`) và `30.7` calls (`+26.4%`) để đạt cùng accuracy. Mọi positive-budget
   point của DARC-531 đều bị DARC-381 Pareto-dominate.
3. **DARC-531 vẫn hiệu quả hơn C3 tại high budget.** Tại 100%, nó tiết kiệm
   `117,483` tokens (`32.9%`) và 64 calls (`30.3%`) so với C3, với cùng accuracy.
4. **Verify tăng chủ yếu là No-change.** `140.7/147.0 = 95.7%` calls không đổi final
   correctness; helpful precision chỉ khoảng `3.85%`. Đây là nguyên nhân trực tiếp
   khiến token tăng nhưng accuracy không tăng.
5. **Strict accounting hoạt động đúng.** Tất cả run có budget overshoot bằng 0;
   positive-budget Verify-target coverage đạt 100% trên train và validation.

#### Diễn giải và quyết định

Kết quả **không ủng hộ giả thuyết rằng chỉ tăng số task train sẽ tự động cải thiện
controller hiện tại**. Bằng chứng cho thấy DARC-531 trở nên permissive hơn trong việc
gọi Teacher nhưng chưa ranking Helpful tốt hơn. Tuy nhiên chưa thể kết luận 150 task
mới làm giảm chất lượng dữ liệu: extension chỉ thêm BigCodeBench trong khi validation
là mixed-domain, và cùng 98 validation tasks cũng được dùng để chọn policy margin.

Vì vậy candidate deployment/development hiện vẫn nên là **DARC-381 Myopic i0**.
531-task checkpoint nên được giữ làm scaling ablation. Bước tiếp theo nên phân tích
calibration/domain weighting và false-positive No-change trên 150 task mới, thay vì
tiếp tục tăng data hoặc số policy iterations một cách cơ học.

Artifacts:

- [Scaling report](../results/darc_v05_531_scaling/report/darc_v05_531_scaling_report.md)
- [Aggregate results](../results/darc_v05_531_scaling/tables/aggregate_results.csv)
- [Paired comparisons](../results/darc_v05_531_scaling/tables/paired_comparisons.csv)
- [Pareto table](../results/darc_v05_531_scaling/tables/pareto_points.csv)
- [Run manifest](../results/darc_v05_531_scaling/run_manifest.json)

### 30.9. DARC v0.5 Bottleneck Diagnostic — accuracy ceiling và token waste

Diagnostic này được thực hiện trên **381 Level-2 train tasks** và **98 validation
tasks** của DARC v0.5 Myopic iteration 0. Phần learnability chỉ dùng training và
task-grouped train-OOF; validation chỉ dùng để chẩn đoán sau khi model/policy đã cố
định. Frozen test không được load, Student/Teacher không được gọi lại và checkpoint
DARC không bị sửa đổi.

`OOF` (*Out-of-Fold*) nghĩa là mỗi training task được dự đoán bởi fold-model chưa
từng train trên task đó. Fold được chia theo task, do đó các state/checkpoint của
cùng một task không thể đồng thời xuất hiện ở train và OOF evaluation. `AUPRC`
(*Area Under the Precision–Recall Curve*) đo khả năng xếp hạng lớp Helpful hiếm;
random baseline xấp xỉ Helpful prevalence, không phải 0.5 như AUROC.

#### 30.9.1. Oracle minimum cost tại cùng final accuracy

Trên 98 validation tasks, `SSS` giải đúng `46/98 = 46.94%`. Trong tám observed
Level-2 trajectories, chỉ có thêm năm task có thể được cứu; do đó observed-branch
accuracy ceiling là `51/98 = 52.04%`. Cả ba seed DARC đều đạt ceiling này, nhưng
chi phí khác nhau rất lớn.

[Figure — Oracle minimum cost at matched accuracy](../results/final_report_241026/previews/42_01_oracle_minimum_cost_0c03a82308.jpg)

*Hình 30.4 — Chi phí DARC và diagnostic oracle tại cùng 51/98 task đúng. Oracle
được phép nhìn outcome đã quan sát nên chỉ là lower bound phân tích, không phải
policy có thể triển khai.*

| Seed | Final accuracy | DARC tokens | Oracle minimum | Avoidable tokens | DARC/oracle |
|---:|---:|---:|---:|---:|---:|
| 20261031 | 52.04% | 209,452 | 8,068 | 201,384 | 26.0x |
| 20261101 | 52.04% | **108,532** | 8,068 | 100,464 | **13.5x** |
| 20261117 | 52.04% | 242,617 | 8,068 | 234,549 | 30.1x |

Kết quả này tách hai vấn đề: DARC đã tìm đủ năm rescue để đạt observed ceiling,
nhưng chưa biết **không gọi Teacher** trên phần lớn state vô ích. Khoảng cách chính
hiện tại là token allocation/selection precision, không phải raw validation
accuracy.

#### 30.9.2. Helpful learnability và seed instability

Train có `117/2,667 = 4.39%` Helpful states; validation chỉ có
`15/686 = 2.19%`. Vì vậy accuracy phân loại thông thường dễ gây hiểu nhầm: model
đoán toàn bộ No-change vẫn đạt hơn 95%. AUPRC được dùng làm metric chính cho lớp
Helpful.

[Figure — Helpful learnability](../results/final_report_241026/previews/43_02_helpful_learnability_1611566e48.jpg)

*Hình 30.5 — Helpful AUPRC của Logistic Regression, LightGBM và DARC. Đường/giá
trị prevalence là mức random-ranking tham chiếu; validation không được dùng để
chọn seed hoặc threshold.*

| Predictor | Train-OOF AUPRC | Train-OOF AUROC | Validation AUPRC | Validation AUROC |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.075 | 0.626 | 0.056 | 0.613 |
| LightGBM | 0.065 | 0.585 | 0.041 | 0.624 |
| DARC seed 20261031 | 0.052 | 0.591 | 0.084 | 0.651 |
| **DARC seed 20261101** | **0.330** | **0.898** | **0.192** | **0.690** |
| DARC seed 20261117 | 0.122 | 0.750 | 0.044 | 0.476 |

Seed `20261101` cho thấy feature hiện tại có Helpful signal rõ ràng: train-OOF
AUPRC `0.330` so với prevalence `0.044`, và validation AUPRC `0.192` so với
prevalence `0.022`. Tuy nhiên chênh lệch rất lớn giữa ba seed chứng minh training và
calibration chưa ổn định. Không được chọn seed `20261101` bằng validation; kết quả
này chỉ định hướng nghiên cứu về seed-stable ensemble/calibration.

#### 30.9.3. Local effect, Q-ranking và policy waste

| Checkpoint | Helpful | Harmful | No-change | Mean Teacher tokens |
|---:|---:|---:|---:|---:|
| CP1 | 3.15% | 2.36% | 94.49% | 1,572 |
| **CP2** | **5.38%** | 1.18% | 93.44% | 1,674 |
| CP3 | 4.20% | **1.12%** | 94.69% | **2,041** |

CP2 có aggregate trade-off tốt nhất: Helpful rate cao nhất, Harmful thấp và rẻ hơn
CP3. Tuy nhiên hiệu quả checkpoint phụ thuộc dataset: BigCodeBench mạnh nhất ở CP2,
HumanEval ở CP3, còn LiveCodeBench nghiêng về CP2. Điều này ủng hộ checkpoint- và
dataset-aware calibration thay vì một global threshold duy nhất.

[Figure — DARC policy waste](../results/final_report_241026/previews/44_04_policy_waste_9e30a19dad.jpg)

*Hình 30.6 — Thành phần Helpful/Harmful/No-change của các Verify calls và actual
tokens lãng phí bởi No-change tại full budget.*

| Seed | Verify calls | Helpful | Harmful | No-change | Wasted tokens |
|---:|---:|---:|---:|---:|---:|
| 20261031 | 135 | 5 | 0 | 130 | 201,189 |
| 20261101 | 66 | 5 | 0 | 61 | 100,841 |
| 20261117 | 148 | 6 | 1 | 141 | 230,875 |

Từ `92.4%` đến `96.3%` Verify calls là No-change. Q-advantage ranking cũng phụ
thuộc seed: train-OOF AUPRC lần lượt là `0.088`, `0.377`, `0.098`; gain Spearman
chỉ `0.125`, `0.291`, `0.170`. AUROC tương đối tốt không tự động chuyển thành
token efficiency vì policy cần precision rất cao ở phần top-ranked nhỏ.

Lưu ý rằng Helpful/Harmful ở đây là **local branch-consistent counterfactual
effect** tại một state. Final policy win/loss là outcome sau toàn bộ trajectory;
một local Harmful có thể được downstream agent sửa lại, và một local Helpful không
nhất thiết tạo thêm final task correctness. Hai khái niệm được export thành bảng
riêng để tránh suy diễn sai.

#### 30.9.4. Single-Verify, Multi-Verify và giới hạn myopic target

[Figure — Single versus multi Verify necessity](../results/final_report_241026/previews/45_06_single_multi_necessity_09288a6b9a.jpg)

*Hình 30.7 — Số task đã đúng bằng SSS, giải được bằng một Verify, thực sự cần nhiều
Verify, hoặc chưa được giải bởi bất kỳ observed trajectory nào.*

| Split | SSS solved | Additional single-Verify | Requires multi-Verify | Unresolved |
|---|---:|---:|---:|---:|
| Train, 381 tasks | 153 | 37 | 8 | 183 |
| Validation, 98 tasks | 46 | 5 | **0** | 47 |

Train có chín strict-synergy patterns và tám task thực sự cần nhiều Verify.
Validation có một strict-synergy pattern nhưng không có task nào bắt buộc phải dùng
multi-Verify để đạt observed maximum, vì task đó vẫn có một successful
single-Verify trajectory khác. Ngoài ra, không có multi-required train task nào mà
mọi Verify step trên cheapest successful path đều mang myopic target không dương.
Vì vậy dữ liệu này chưa ủng hộ kết luận rằng myopic supervision hoàn toàn không thể
nhìn thấy các multi-Verify opportunities.

#### 30.9.5. Kết luận bottleneck và quyết định tiếp theo

1. **Accuracy ceiling:** DARC đã đạt observed validation ceiling `52.04%`; tối ưu
   policy trên cùng trajectories không thể tạo thêm task đúng vượt ceiling này.
2. **Primary bottleneck:** Helpful ranking/calibration và token allocation. DARC
   dùng `13.5x–30.1x` oracle minimum cost để đạt cùng outcome.
3. **Seed instability:** ba seed giải cùng số task nhưng dùng `108K–243K` tokens.
4. **Multi-Verify chưa phải ưu tiên:** validation gain hiện có đều đạt được bằng
   single Verify; vấn đề quan trọng hơn là chọn đúng checkpoint và biết khi nào
   nên Wait.
5. **Mục tiêu development tiếp theo:** giữ accuracy `52.04%` nhưng giảm token về
   vùng `8K–20K`, dùng train-OOF Precision@K/Recall@K, conservative top-K allocation,
   checkpoint/dataset calibration và seed-stable ensemble. Chỉ sau đó mới tăng
   accuracy ceiling bằng dữ liệu hoặc Student/Teacher mạnh hơn.

Artifacts:

- [Bottleneck diagnostic report](../results/darc_bottleneck_diagnostic/report/darc_bottleneck_diagnostic.md)
- [Oracle matched-accuracy table](../results/darc_bottleneck_diagnostic/tables/oracle_matched_accuracy.csv)
- [Helpful learnability table](../results/darc_bottleneck_diagnostic/tables/helpful_learnability.csv)
- [Policy failure summary](../results/darc_bottleneck_diagnostic/tables/policy_failure_summary.csv)
- [Q-advantage quality](../results/darc_bottleneck_diagnostic/tables/q_advantage_quality.csv)
- [Single/Multi task analysis](../results/darc_bottleneck_diagnostic/tables/single_multi_task_analysis.csv)
- [Diagnostic manifest](../results/darc_bottleneck_diagnostic/diagnostic_manifest.json)

## 31. Qwen3.8 Teacher-only và Artifact-Free Thinking Pilot

Các pilot này dùng cùng **30 Level-2 training tasks khó** mà cả tám trajectory CBV
đều thất bại. Mỗi task chỉ có một Teacher call; hidden evaluator không được đưa vào
prompt. Hai input protocol được so sánh:

- **Problem-Only:** chỉ public problem; Teacher tự giải từ đầu.
- **Variant B / Artifact-Free Repair:** public problem + cached VVV final code +
  public execution feedback; không có Planner/Coder/Reviewer artifacts.

| Protocol | Không thinking | Thinking | Valid thinking responses | Truncated | Ghi chú |
|---|---:|---:|---:|---:|---|
| Problem-Only | 7/30 (23.33%) | **10/30 (33.33%)** | 11/30 | 19/30 | `+3` task; paired `p=0.4531` |
| Variant B | 5/30 (16.67%) | **7/30 (23.33%)** sau salvage | 10/30 | 20/30 | `+2` task; paired `p=0.625` |

### 31.1. Kết quả và diễn giải

1. **Problem-Only thinking** cứu 10 task: HumanEval `7/10`, LiveCodeBench `1/10`,
   BigCodeBench `2/10`. Trong 11 response hoàn chỉnh, 10 response pass evaluator,
   nhưng 19 response còn lại hết token trước final JSON. Tổng latency khoảng 122
   phút và log ghi nhận 157,686 reasoning tokens.
2. **Variant B thinking ban đầu được report 0/30**, nhưng đây là lỗi protocol:
   20 response bị truncate và 10 response có code hoàn chỉnh nhưng thiếu metadata
   `strategy`/`explanation`, nên không response nào đến được evaluator.
3. **Offline schema salvage** không gọi lại Teacher: giữ nguyên `code_lines`, chạy
   `ast.parse()` rồi chấm 10 response hoàn chỉnh. Cả 10 qua syntax gate và 7 pass
   hidden evaluator: HumanEval `5/5`, LiveCodeBench `2/2`, BigCodeBench `0/3`.
   Vì vậy kết quả ITT đúng của diagnostic salvage là `7/30`, không phải `0/30`.
4. Thinking cho tín hiệu semantic tích cực trên response hoàn chỉnh, nhưng chưa thể
   khẳng định superiority: mẫu nhỏ, paired tests chưa significant, response validity
   thấp và latency/token cost rất lớn. Bottleneck hiện tại là **reasoning không được
   giới hạn và không dành chắc chắn token cho final JSON**, không chỉ là model quality.
5. Headline token trong report thinking chưa cộng đầy đủ chi phí của các response bị
   truncate; phải báo riêng reasoning tokens và latency, không diễn giải mức tăng token
   headline như total serving cost thực tế.

Artifacts:

- [Problem-Only thinking report](../results/darc_qwen38_problem_only_thinking_30/report/darc_execution_repair_pilot.md)
- [Variant B thinking raw report](../results/darc_qwen38_variant_b_thinking_30/report/darc_execution_repair_pilot.md)
- [Variant B offline-salvage report](../results/darc_qwen38_variant_b_thinking_30_salvage/report/variant_b_thinking_salvage.md)
- [Variant B salvaged task results](../results/darc_qwen38_variant_b_thinking_30_salvage/tables/task_results.csv)

### 31.2. Thinking-token cap 3,500

Hai protocol được chạy lại với native vLLM `thinking_token_budget=3500`, giữ
`max_output_tokens=7000`, sampling settings, model, 30 task và evaluator không đổi.
Metadata `strategy`/`explanation` được coi là optional; `code_lines` vẫn bắt buộc,
phải parse được bằng `ast.parse()` trước evaluator. Cap được enforce thực tế: cả
hai run có reasoning tối đa `3,499` tokens và không call nào vượt `3,500`.

Các con số token dưới đây được tính lại từ **attempt ledger**, bao gồm failed và
truncated calls; do đó thay thế headline token thiếu của các report cũ.

| Protocol | Accuracy | Valid | Truncated | Actual tokens | Reasoning tokens | Latency |
|---|---:|---:|---:|---:|---:|---:|
| Problem-Only, non-thinking | 7/30 (23.33%) | 29/30 | 1 | 31,817 | 0 | 11.3 min |
| Problem-Only, thinking không cap | 10/30 (33.33%) | 11/30 | 19 | 178,471 | 157,686 | 122.0 min |
| **Problem-Only, cap 3,500** | **17/30 (56.67%)** | **26/30** | **4** | **133,630** | **90,321** | **91.4 min** |
| Variant B, non-thinking | 5/30 (16.67%) | 27/30 | 3 | 49,807 | 0 | 19.5 min |
| Variant B, thinking không cap, sau salvage | 7/30 (23.33%) | 10/30 | 20 | 199,599 | 172,591 | 127.8 min |
| **Variant B, cap 3,500** | **14/30 (46.67%)** | **26/30** | **4** | **143,918** | **93,864** | **91.7 min** |

Kết quả capped theo dataset:

| Dataset | Problem-Only cap | Variant B cap |
|---|---:|---:|
| HumanEval | **8/10** | 7/10 |
| LiveCodeBench | 6/10 | **7/10** |
| BigCodeBench | **3/10** | 0/10 |
| **Combined** | **17/30** | 14/30 |

#### Evidence chính

1. **Cap giải quyết đúng failure mode.** Problem-Only giảm truncation `19 → 4`,
   giảm actual tokens `25.1%`, reasoning tokens `42.7%` và tăng accuracy
   `10/30 → 17/30`. Paired outcome là `7 wins / 0 losses`, McNemar `p=0.0156`.
2. **Variant B cũng cải thiện mạnh.** So với non-thinking, capped thinking tăng
   `5/30 → 14/30` (`9 wins / 0 losses`, `p=0.0039`). So với uncapped thinking sau
   salvage, nó tăng `7/30 → 14/30`, giảm actual tokens khoảng `27.9%` và reasoning
   tokens khoảng `45.6%` (`7 wins / 0 losses`, `p=0.0156`).
3. **Problem-Only hiện là cấu hình tốt nhất:** `17/30` với 133,630 tokens, so với
   Variant B `14/30` với 143,918 tokens. Paired difference giữa hai capped protocol
   chưa significant (`6` Problem-Only-only wins, `3` Variant-B-only wins,
   `p=0.5078`).
4. **Artifact anchoring phụ thuộc dataset.** VVV code + public feedback giúp Variant
   B nhỉnh hơn một task trên LiveCodeBench, nhưng Variant B không cứu được task
   BigCodeBench nào trong khi Problem-Only cứu ba. Đây là evidence gợi ý anchoring,
   chưa phải causal proof.
5. **Bốn truncation vẫn còn ở mỗi capped run.** Reasoning đã bị giới hạn, nhưng
   khoảng 3,500 token còn lại đôi khi vẫn không đủ cho code/JSON dài. Vì vậy bước
   tiếp theo nên phân tích final-code length hoặc thử cap thấp hơn trên train-only,
   không đơn thuần tăng tổng output budget.
6. Đây vẫn là **exploratory result trên 30 hard training tasks**. Không được diễn
   giải các p-value hoặc accuracy này thành external/frozen-test generalization.

Artifacts:

- [Problem-Only capped report](../results/darc_qwen38_problem_only_thinking_budget_30/report/darc_execution_repair_pilot.md)
- [Problem-Only capped task results](../results/darc_qwen38_problem_only_thinking_budget_30/tables/task_results.csv)
- [Variant B capped report](../results/darc_qwen38_variant_b_thinking_budget_30/report/darc_execution_repair_pilot.md)
- [Variant B capped task results](../results/darc_qwen38_variant_b_thinking_budget_30/tables/task_results.csv)

## 32. Qwen3.8 Checkpoint Verification — VVV40 và Full 8-Trajectory Pilot

Hai pilot này quay lại đúng workflow Planner–Coder–Reviewer của CBV-Bench, thay vì
Problem-Only hoặc final-code repair. Student vẫn là
`Qwen2.5-Coder-7B-Instruct-AWQ`; Teacher mới là `Qwen3.8-27B` với native thinking
cap `3,500` và tối đa `7,000` output tokens. Teacher chỉ nhận public task và
checkpoint artifact quan sát được tại thời điểm quyết định; hidden evaluator
feedback không được đưa vào prompt.

- **VVV40:** 40 task train, seed `42`, chỉ chạy trajectory `VVV`; gồm 20 old-oracle
  unsolvable, 10 verification-rescued và 10 SSS-correct tasks.
- **Full20:** 20 task train disjoint, seed `43`, chạy đủ tám trajectory
  `SSS, VSS, SVS, SSV, VVS, VSV, SVV, VVV` bằng shared-prefix tree.

### 32.1. VVV40 — Qwen3.8 so với cached Qwen2.5

| Policy/Teacher | Correct | Accuracy | Teacher tokens |
|---|---:|---:|---:|
| Cached SSS, không Teacher | 10/40 | 25.0% | 0 |
| Qwen2.5 Teacher, VVV | 16/40 | 40.0% | 208,360 |
| **Qwen3.8 Teacher, VVV** | **22/40** | **55.0%** | **607,919** |

Paired comparison giữa hai VVV Teacher cho `8` Qwen3.8 wins, `2` losses, `14`
tie-correct và `16` tie-wrong: cải thiện ròng `+6/40 = +15` điểm phần trăm.
Qwen3.8 còn giải được `4/20` task mà cả tám trajectory Qwen2.5 cũ đều thất bại.

| Dataset | Tasks | Qwen3.8 VVV correct | Rescued vs SSS |
|---|---:|---:|---:|
| BigCodeBench | 27 | 13 | 6 |
| HumanEval | 6 | 5 | 3 |
| LiveCodeBench | 7 | 4 | 3 |

Chi phí của Qwen3.8 VVV là `120` Teacher calls, `607,919` actual Teacher tokens,
trong đó `374,279` reasoning tokens, và `18,545` giây cumulative Teacher latency.
Accuracy tăng rõ, nhưng token cost bằng khoảng `2.92x` Qwen2.5 VVV. Đây chưa phải
một Pareto improvement nếu không định giá thêm lợi ích accuracy.

### 32.2. Full20 — oracle ceiling và fixed trajectory

| Oracle trên 8 observed trajectories | Correct | Accuracy |
|---|---:|---:|
| Qwen2.5 Teacher | 12/20 | 60% |
| **Qwen3.8 Teacher** | **17/20** | **85%** |

Qwen3.8 mở thêm năm task chưa trajectory Qwen2.5 nào giải được:
`BigCodeBench/844`, `BigCodeBench/302`, `LiveCodeBench/abc395_c`,
`LiveCodeBench/abc396_f` và `LiveCodeBench/abc396_g`. Theo dataset, oracle tăng
từ `7/10 → 9/10` trên BigCodeBench, giữ `2/2` trên HumanEval, và tăng
`3/8 → 6/8` trên LiveCodeBench.

| Trajectory | Qwen2.5 correct | Qwen3.8 correct | Qwen3.8 tokens | Paired wins/losses |
|---|---:|---:|---:|---:|
| SSS | 4/20 | 4/20 | 0 | 0 / 0 |
| VSS | 8/20 | 9/20 | 102,238 | 3 / 2 |
| SVS | 7/20 | 10/20 | **96,302** | 4 / 1 |
| **SSV** | 7/20 | **15/20** | 111,223 | **8 / 0** |
| VVS | 12/20 | 12/20 | 205,143 | 3 / 3 |
| VSV | 8/20 | 11/20 | 217,496 | 6 / 3 |
| SVV | 10/20 | 13/20 | 203,216 | 4 / 1 |
| VVV | 12/20 | 12/20 | 323,298 | 4 / 4 |

`SSV` — chỉ Verify CP3 — là fixed trajectory mạnh nhất: `75%` accuracy, cao hơn
VVV `15` điểm phần trăm và chỉ dùng khoảng `34%` token của VVV. Vì vậy Teacher
mạnh hơn không làm `Always VVV` trở thành policy tối ưu; CP1/CP2 vẫn có thể thêm
chi phí hoặc gây hại trước khi workflow đến checkpoint có giá trị nhất.

Full20 được thu bằng shared-prefix tree với `140` unique Teacher calls và
`752,995` unique Teacher tokens. Token trong từng trajectory ở bảng trên là chi
phí replay policy tương ứng; không được cộng các dòng đó để suy ra collection cost.

### 32.3. Local checkpoint utility

Mỗi checkpoint có `80` paired branch-consistent comparisons trên 20 task. Các
comparison trong cùng task không độc lập và chỉ dùng để mô tả local effect.

| Checkpoint | Helpful | Harmful | No-change | Net Helpful−Harmful |
|---|---:|---:|---:|---:|
| CP1 Planner | 13 (16.2%) | 11 (13.8%) | 56 (70.0%) | +2 |
| CP2 Coder | 10 (12.5%) | 2 (2.5%) | 68 (85.0%) | +8 |
| **CP3 Reviewer** | **20 (25.0%)** | **4 (5.0%)** | 56 (70.0%) | **+16** |

CP3 có Helpful rate và net gain cao nhất. CP1 gần cân bằng giữa Helpful và Harmful,
còn CP2 ít gây hại nhưng phần lớn là No-change. Evidence này phù hợp với kết quả
`SSV` và tiếp tục ủng hộ checkpoint-selective, risk/cost-aware controller thay vì
verify đồng loạt.

### 32.4. Recovery caveat và kết luận

Ba task gặp deterministic Student repetition sau Teacher correction và được resume
bằng anti-repetition recovery có log đầy đủ; Teacher protocol không đổi:

- VVV40 `BigCodeBench/1093`: recovery ở Coder, final vẫn sai.
- VVV40 `BigCodeBench/1119`: recovery ở Reviewer, final đúng; Qwen2.5 VVV cũ cũng
  đã đúng nên không tạo Qwen3.8-only win.
- Full20 `BigCodeBench/533`: recovery ở Reviewer; task có successful `SSV` và
  `SVV`, nhưng được giữ như sensitivity case khi báo cáo.

Kết luận hiện tại:

1. Qwen3.8 mở rộng observed oracle ceiling và tăng VVV accuracy so với Qwen2.5.
2. Lợi ích đi kèm chi phí reasoning lớn; Qwen3.8 VVV chưa phải Pareto improvement.
3. `SSV` là fixed policy tốt nhất trong Full20, cho thấy CP3 verification có utility
   cao nhất trên sample này.
4. Kết quả củng cố mục tiêu chính của budget controller: chọn đúng task và đúng
   checkpoint, không phải gọi Teacher nhiều nhất có thể.
5. Hai sample được stratify chủ động trên training split và có kích thước nhỏ;
   accuracy không phải population estimate cho toàn bộ 531 task, cũng không phải
   frozen-test generalization. Cần mở rộng paired collection hoặc dùng confidence
   intervals theo task trước khi đưa ra claim tổng quát.

Artifacts:

- [VVV40 report](../results/darc_qwen38_vvv40/report/darc_qwen38_vvv40_report.md)
- [VVV40 task results](../results/darc_qwen38_vvv40/tables/task_results.csv)
- [VVV40 checkpoint results](../results/darc_qwen38_vvv40/tables/checkpoint_results.csv)
- [Full20 report](../results/darc_qwen38_full20/report/darc_qwen38_full20_report.md)
- [Full20 trajectory comparison](../results/darc_qwen38_full20/tables/trajectory_comparison.csv)
- [Full20 checkpoint effects](../results/darc_qwen38_full20/tables/checkpoint_effects.csv)
- [Full20 oracle comparison](../results/darc_qwen38_full20/tables/task_oracle_comparison.csv)

## 33. DARC v0.5 Myopic i0 retrain trên Qwen3.8 Full-8

Thí nghiệm này kiểm tra liệu controller tốt nhất trước đây có học được verification
value của Teacher Qwen3.8 hay không. `140` task Qwen3.8 có đủ tám trajectory được
chia outcome-blind thành `112` development tasks và `28` retrospective held-out
tasks. Trên `112` task, model selection, early stopping và policy calibration chỉ
dùng bốn-fold task-grouped OOF; held-out không được dùng để tune. Bộ `30` task
prospective riêng vẫn chưa được truy cập: giữ nguyên 20 task đã khóa và bổ sung 10
task deterministic, disjoint, để dành cho confirmatory run sau.

Hai initialization được so sánh với cùng kiến trúc DARC v0.5 Myopic iteration 0,
cùng ba seed và cùng budget protocol:

- **Qwen3.8 scratch:** train controller mới từ random initialization.
- **Qwen2.5 transfer:** warm-start từ DARC/v0.4 Qwen2.5 rồi fine-tune bằng Qwen3.8.

### 33.1. OOF model selection trên 112 development tasks

| Variant | OOF accuracy | Actual Teacher tokens | Selection score | Selected |
|---|---:|---:|---:|---:|
| **Qwen3.8 scratch** | **56.55%** | 1,449,814 | **0.5611** | **Yes** |
| Qwen2.5 transfer | 56.25% | **1,352,038** | 0.5585 | No |

Scratch chỉ hơn `+0.30` điểm phần trăm trên OOF và dùng thêm khoảng `97.8K`
tokens. Vì vậy việc chọn scratch là đúng theo selection objective đã khóa, nhưng
OOF margin nhỏ và chưa phải evidence mạnh rằng random initialization luôn tốt hơn
transfer.

### 33.2. Kết quả trên 28 retrospective held-out tasks

[Figure — Qwen3.8 held-out accuracy–token frontier](../results/final_report_241026/previews/46_heldout_accuracy_cost_3be7d4e213.jpg)

| Policy | Accuracy, task-bootstrap 95% CI | Actual tokens | Calls | Helpful / Harmful / No-change |
|---|---:|---:|---:|---:|
| Never Verify | 21.43% [7.14, 39.29] | 0 | 0.0 | 0 / 0 / 0 |
| Always CP1 | 60.71% [42.86, 78.57] | 133,685 | 28.0 | 11 / 0 / 17 |
| Always CP2 | 60.71% [42.86, 78.57] | **130,506** | 28.0 | 11 / 0 / 17 |
| **Always CP3** | 64.29% [46.43, 82.14] | 149,871 | 28.0 | 12 / 0 / 16 |
| Qwen2.5-transfer DARC | 60.71% [44.05, 77.38] | 316,004 | 65.0 | 11 / 0 / 54 |
| **Qwen3.8-scratch DARC** | **67.86% [50.00, 82.14]** | **330,383** | **68.3** | **13 / 0 / 55.3** |
| Always VVV | **67.86% [50.00, 82.14]** | 398,698 | 84.0 | 13 / 0 / 71 |

Scratch DARC đạt `19/28`, bằng Always VVV nhưng giảm khoảng `68,315` actual
Teacher tokens (`17.1%`) và `15.7` calls (`18.7%`). Cả ba scratch seeds đều giải
đúng `19/28`, dù token còn dao động từ `318,597` đến `349,982`. Transfer kém ổn
định hơn: ba seed lần lượt giải `19`, `15` và `17` task.

### 33.3. Matched-budget Pareto analysis

| Global budget | Qwen3.8-scratch DARC | DARC tokens | Always CP3 | CP3 tokens | Kết luận |
|---:|---:|---:|---:|---:|---|
| 25% | 46.43% | 87.7K | **48.81%** | **86.9K** | CP3 dominates |
| 50% | 55.95% | 192.3K | **64.29%** | **149.9K** | CP3 dominates |
| 75% | 64.29% | 291.8K | **64.29%** | **149.9K** | CP3 cùng accuracy, rẻ hơn |
| 100% | **67.86%** | 330.4K | 64.29% | **149.9K** | DARC thêm 1 task nhưng tốn 2.20x tokens |

DARC vì vậy chưa tạo Pareto frontier tốt hơn fixed CP3 ở budget thấp/trung bình.
Ưu điểm được xác nhận là **giữ accuracy của VVV và cắt bớt Verify dư thừa**, không
phải vượt mọi checkpoint baseline về accuracy–cost.

### 33.4. Decision behavior và oracle gap

Ở full budget, scratch Verify CP1 cho cả `28/28` task ở mọi seed. Verify counts
CP1/CP2/CP3 theo seed lần lượt là `28/24/20`, `28/23/17` và `28/23/14`; action
sequences hầu hết là `VVV`, `VVS` hoặc `VSV`. Controller do đó chủ yếu học bỏ một
phần CP2/CP3 calls sau khi đã Verify CP1, chưa học tốt khi nào nên Skip Teacher từ
đầu.

Trong trung bình `68.3` calls chỉ có `13` Helpful, `0` Harmful và `55.3`
No-change: khoảng `81%` interventions không đổi final correctness. Always CP3 đạt
`12` Helpful trong chỉ `28` calls, nên có selection precision cao hơn đáng kể.

Observed offline oracle trên cùng 28 task giải được `22/28 = 78.57%`, trong khi
DARC và VVV dừng ở `19/28 = 67.86%`. Còn ba task có successful trajectory trong
dữ liệu nhưng controller không chọn đúng sequence.

### 33.5. Kết luận và giới hạn claim

1. **Teacher-specific retraining có ích:** scratch ổn định hơn Qwen2.5 transfer trên
   held-out, cho thấy correction distribution thay đổi theo Teacher.
2. **Token pruning thành công:** scratch giữ nguyên VVV accuracy với ít hơn `17.1%`
   tokens.
3. **Checkpoint allocation chưa đạt:** CP1 luôn được Verify và CP3-only vẫn là
   Pareto baseline mạnh nhất ở đa số budget.
4. **CI còn rộng:** DARC CI `[50.00, 82.14]` chồng lấn mạnh với CP3
   `[46.43, 82.14]`; chưa thể kết luận superiority có ý nghĩa thống kê.
5. Đây là retrospective internal holdout từ cohort đã từng được inspect, không phải
   frozen-test hoặc prospective evidence. Kết luận cuối phải chờ `30` task sealed
   prospective và không được tune tiếp bằng outcome của chúng.

Artifacts:

- [Qwen3.8 DARC retrain report](../results/darc_qwen38_myopic_retrain/report/darc_qwen38_myopic_retrain_report.md)
- [Held-out aggregate table](../results/darc_qwen38_myopic_retrain/tables/heldout_aggregate.csv)
- [OOF variant selection](../results/darc_qwen38_myopic_retrain/tables/variant_selection_oof.csv)

## 34. Qwen3.8 Downstream-Interaction Audit trên 210 Full-8 tasks

Phần này chỉ phân tích dữ liệu counterfactual đã thu thập, chưa cập nhật hay đánh
giá thêm controller. Audit gộp `210` training tasks có đủ tám branch-consistent
trajectories, tương ứng `1,680` final outcomes:

| Dataset | Full-8 tasks | Trajectories |
|---|---:|---:|
| BigCodeBench | 124 | 992 |
| HumanEval | 44 | 352 |
| LiveCodeBench | 42 | 336 |
| **Tổng** | **210** | **1,680** |

Với downstream suffix `x_2x_3`, tác dụng paired của Verify tại CP1 được định
nghĩa là:

\[
A_{CP1}(x_2,x_3)
=Y(V,x_2,x_3)-Y(S,x_2,x_3)\in\{-1,0,+1\}.
\]

Do đó mỗi task cung cấp bốn CP1 contrasts (`SS`, `SV`, `VS`, `VV`), tổng cộng
`840` paired comparisons. Confidence interval được tính bằng `20,000` lần
task-clustered bootstrap; các trajectory trong cùng task không được coi là sample
độc lập.

![CP1 downstream interaction trên 210 Qwen3.8 Full-8 tasks](../results/final_report_241026/previews/47_cp1_downstream_interaction_8632284f16.jpg)

*Hình 34.1 — Panel (a) cho thấy net final-accuracy effect của cùng một hành động
Verify CP1 thay đổi mạnh theo CP2/CP3 continuation. Error bar là task-bootstrap
95% CI. Panel (b) giữ CP2=Skip và đếm cách effect của CP1 thay đổi khi CP3 chuyển
từ Skip sang Verify; `70/210` task nằm ngoài trạng thái effect bất biến. Panel (c)
tóm tắt evidence chính cho non-myopic verification. Đây là paired evidence trên
210 stratified training tasks, không phải population prevalence estimate.*

### 34.1. Finding 1 — Verification utility phụ thuộc downstream decisions

| Quyết định sau CP1 | So sánh paired | Helpful | Harmful | No-change | Net benefit | Bootstrap 95% CI |
|---|---|---:|---:|---:|---:|---:|
| CP2 Skip, CP3 Skip | `SSS → VSS` | 50 | 2 | 158 | **+22.86 pp** | `[+17.14, +29.05]` |
| CP2 Skip, CP3 Verify | `SSV → VSV` | 16 | 14 | 180 | **+0.95 pp** | `[−4.29, +6.19]` |
| CP2 Verify, CP3 Skip | `SVS → VVS` | 29 | 16 | 165 | **+6.19 pp** | `[0.00, +12.38]` |
| CP2 Verify, CP3 Verify | `SVV → VVV` | 6 | 16 | 188 | **−4.76 pp** | `[−9.05, −0.48]` |

Cùng một hành động `Verify CP1` thay đổi từ `+22.86` xuống `−4.76` điểm phần
trăm tùy continuation. Khi giữ CP2=Skip, interaction contrast là:

\[
A_{CP1}(S,V)-A_{CP1}(S,S)=-21.90\ \text{pp},
\]

với bootstrap 95% CI `[−29.05, −14.76]`, không chứa `0`. Khi giữ CP2=Verify,
interaction tương ứng là `−10.95 pp`, CI `[−16.67, −5.24]`. Đây là evidence mạnh
nhất cho thấy một controller chỉ chấm điểm artifact CP1 độc lập với continuation
policy có thể chọn sai checkpoint.

Khi CP2=Skip, CP3 làm thay đổi effect của CP1 trên `70/210 = 33.3%` task:

- `46` task: CP1 từ Helpful thành No-change — giá trị sớm bị CP3 thay thế;
- `12` task: CP1 từ No-change thành Helpful khi CP3 cũng Verify;
- `12` task: CP1 từ No-change thành Harmful khi CP3 cũng Verify;
- `140` task giữ nguyên effect, gồm `134` No-change, `4` Helpful và `2` Harmful.

### 34.2. Finding 2 — Verification có thể gây hại

Trên bốn downstream contexts, `83/210 = 39.5%` task có tác dụng CP1 thay đổi ít
nhất một lần. `8/210 = 3.8%` task chứa cả Helpful và Harmful CP1 effects giữa các
context khác nhau. Con số `8` là strict reversal khi xét toàn bộ bốn suffix; nó
không có nghĩa có tám direct `Helpful → Harmful` transitions chỉ do đổi CP3 trong
khi giữ CP2 cố định.

| Dataset | Context-dependent CP1 | Strict Helpful↔Harmful reversal |
|---|---:|---:|
| BigCodeBench | 46/124 (37.1%) | 5/124 (4.0%) |
| HumanEval | 14/44 (31.8%) | 0/44 (0.0%) |
| LiveCodeBench | 23/42 (54.8%) | 3/42 (7.1%) |
| **Tổng** | **83/210 (39.5%)** | **8/210 (3.8%)** |

Khi CP2 và CP3 đều Verify, thêm CP1 cho `6` Helpful nhưng `16` Harmful cases,
tạo net effect `−4.76 pp`. Verify vì vậy không chỉ là thao tác sửa lỗi cục bộ: nó
thay đổi artifact và trajectory mà Coder/Reviewer tiếp tục xử lý, đôi khi phá một
trajectory vốn sẽ thành công.

### 34.3. Finding 3 — Giá trị bổ sung của CP1 thường bị CP3 thay thế

Trong comparison đúng với câu hỏi `SSV ↔ VSV`:

| Dataset | Helpful (`SSV=0,VSV=1`) | Harmful (`SSV=1,VSV=0`) | No-change | Net |
|---|---:|---:|---:|---:|
| BigCodeBench | 9 | 13 | 102 | −3.23 pp |
| HumanEval | 0 | 0 | 44 | 0.00 pp |
| LiveCodeBench | 7 | 1 | 34 | +14.29 pp |
| **Tổng** | **16** | **14** | **180** | **+0.95 pp** |

Khi biết chắc CP3 sẽ Verify, CP1 không có aggregate benefit đáng tin cậy:
`+0.95 pp`, CI `[−4.29, +6.19]`. Tuy nhiên `16` Helpful và `14` Harmful cases cho
thấy aggregate gần `0` không có nghĩa CP1 luôn vô dụng; nó che giấu task-level
heterogeneity lớn. Ví dụ `LiveCodeBench/abc391_e` và `BigCodeBench/628` được cứu
bởi CP1 trong `VSV`, trong khi `BigCodeBench/302` và
`LiveCodeBench/abc396_g` bị hại.

Ở thời điểm CP1, controller không biết outcome tương lai. Bài toán phù hợp vì vậy
không phải dự đoán riêng `CP1 có lỗi hay không`, mà là ước lượng:

\[
\text{Value(Verify now)}-\text{Value(Wait for downstream verification)}
\]

dưới budget còn lại và continuation policy dự kiến. Đây là cơ sở dữ liệu trực
tiếp cho **Non-Myopic Verification**; chưa phải bằng chứng rằng một thuật toán
continuation cụ thể đã học được signal này.

### 34.4. Phạm vi claim

Các kết luận trên là observed paired evidence hợp lệ trong `210` task đã thu thập.
Tuy nhiên cohort được stratify chủ động và không phải random sample của toàn bộ
CBV-Bench, nên các tỷ lệ `39.5%` hay `3.8%` không được trình bày như prevalence
trên population. Claim an toàn là: **downstream-dependent verification utility tồn
tại với quy mô đáng kể trong observed data, và interaction trung bình CP1–CP3 có
CI không chứa 0**.

Artifacts tái lập:

- [Figure PNG](../results/qwen38_downstream_interaction_210/figures/cp1_downstream_interaction.png)
- [Figure PDF](../results/qwen38_downstream_interaction_210/figures/cp1_downstream_interaction.pdf)
- [Context summary](../results/qwen38_downstream_interaction_210/tables/cp1_context_summary.csv)
- [Task-level SSV–VSV effects](../results/qwen38_downstream_interaction_210/tables/ssv_vsv_task_effects.csv)
- Script: `scripts/analyze_qwen38_cp1_interaction.py`

**Đọc tiếp Phần II.** Audit này đặt câu hỏi liệu controller có thể tận dụng các tương tác downstream khi phân bổ token hay không. [Bản 22/11/2026](final_report_221126.md) tiếp tục với bộ 297 task Full-8 và đánh giá DARC Full-Tree dưới cùng giao thức với các baseline.
