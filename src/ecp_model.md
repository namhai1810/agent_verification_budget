# ECP Full-Tree: Execution-Grounded Counterfactual Primal-Dual Policy

Tài liệu giải thích trực quan và đầy đủ hệ phương trình toán học của **ECP** (`Execution-Grounded Counterfactual Primal-Dual Full-Tree Policy`), giúp đọc hiểu luồng hoạt động từ đầu đến cuối và trích xuất thẳng công thức sang bài báo.

Mã nguồn chính: [darc_fulltree_probes.py](agent_verify/analysis/darc_fulltree_probes.py) · [darc_fulltree_ecp_model.py](agent_verify/analysis/darc_fulltree_ecp_model.py) · [darc_fulltree_ecp_training.py](agent_verify/analysis/darc_fulltree_ecp_training.py) · [darc_fulltree_ecp_experiment.py](agent_verify/analysis/darc_fulltree_ecp_experiment.py)

---

## 1. Bức tranh tổng quan & phát biểu bài toán

![Bức tranh tổng quan luồng ECP](../results/darc_qwen38_fulltree_ecp_v2_500/figures/ecp_overview_pipeline.png)

*Hình 1. Luồng xử lý tổng quan 4 bước của ECP từ trạng thái prefix công khai tới quyết định gọi Teacher dưới trần ngân sách toàn cục. [PDF vector](../results/darc_qwen38_fulltree_ecp_v2_500/figures/ecp_overview_pipeline.pdf)*

### 1.1 Ý tưởng cốt lõi (tại sao cần ECP?)
Student (`Qwen2.5-Coder-7B`) giải mỗi bài toán qua 3 chặng cố định: **CP1 (Planner) → CP2 (Coder) → CP3 (Reviewer)**. Tại mỗi checkpoint $k \in \{1, 2, 3\}$, bộ điều khiển chọn **Skip (`S`)** (dùng tiếp đầu ra của Student với $0$ Teacher tokens) hoặc **Verify (`V`)** (gọi Teacher `Qwen3.8-27B-FP8` sửa/kiểm chứng và trả chi phí Teacher tokens).

- **Vấn đề của các phương pháp cũ** (`EXACT`, `PPO`, `DARCV`, `SeVRA`, `LatentGate`, `EvoRoute`, `VOI`):
  1. Chỉ đọc *text embedding đóng băng* nên **mù thực thi** (không biết code Student có lỗi cú pháp, rớt public test hay nuốt exception).
  2. Học trên rollout lấy mẫu rời rạc (gây phương sai cao) hoặc hồi quy Bellman hậu nghiệm (`DARCV`), không tách được ca **cứu đúng (`helpful`)** khỏi ca **làm hỏng (`harmful`)**.
- **Giải pháp ECP** kết hợp 3 trụ cột: (i) **64 Probes không tốn Teacher token**, (ii) **Tree-Exact Counterfactual DP** triệt rollout variance và tách 5 đầu dự đoán phản thực, và (iii) **Online Primal-Dual VPT Allocation** phân bổ theo giá trị trên mỗi nghìn token.

### 1.2 Ký hiệu toán học chuẩn (Problem Formulation)
Với mỗi task $i \in \{1, \dots, N\}$ ($N = 500$):
- Mỗi lần ra quyết định tương ứng một **prefix hành động** trong 7 nút tiền quyết định của cây nhị phân 3 tầng:
  $$s \in \mathcal{S} = \{\varnothing,\; \mathrm{S},\; \mathrm{V},\; \mathrm{SS},\; \mathrm{SV},\; \mathrm{VS},\; \mathrm{VV}\}, \qquad k(s) = |s| + 1 \in \{1, 2, 3\}.$$
- Một chuỗi 3 quyết định tạo thành một trong 8 nhánh lá $\tau = (a_1, a_2, a_3) \in \{\mathrm{S}, \mathrm{V}\}^3$:
  - $Y_\tau \in \{0, 1\}$: kết quả pass/fail cuối cùng ở nhánh $\tau$.
  - $c(s) \ge 0$: chi phí Teacher tokens thực tế nếu chọn `V` tại nút $s$ (chỉ biết *sau* khi gọi `V`).
  - $C_\tau = \sum_{j=1}^{3} \mathbb{I}[\tau_j = \mathrm{V}]\, c(\tau_{<j})$: tổng Teacher tokens tiêu thụ dọc nhánh $\tau$.
- Mục tiêu tối ưu toàn cục trên $N$ task dưới trần ngân sách $B_{\mathrm{cap}}$ và ngưỡng dự phòng cứng $R_{\mathrm{hard}} = 30{,}000$:
  $$\max_{\pi} \;\frac{1}{N}\sum_{i=1}^{N} \mathbb{E}_{\tau \sim \pi}[Y_{i,\tau}] \quad \text{s.t.} \quad \sum_{i=1}^{N} C_{i,\tau_i} \le B_{\mathrm{cap}}, \;\; R_{\mathrm{global}} \ge R_{\mathrm{hard}} \text{ trước mỗi lần gọi } \mathrm{V}.$$

---

## 2. Kiến trúc mạng hai nhánh `ECPFullTreePolicy`

![Kiến trúc tổng thể ECP Full-Tree](../results/darc_qwen38_fulltree_ecp_v2_500/figures/ecp_architecture_diagram.png)

*Hình 2. Kiến trúc chi tiết `ECPFullTreePolicy`: hợp nhất 4 đoạn embedding với 64 probes qua `probe_gate`, attention tới các bước kế tiếp, rồi tách đôi thành Branch A (có `budget`) và Branch B (`cf_trunk`, độc lập `budget`). [PDF vector](../results/darc_qwen38_fulltree_ecp_v2_500/figures/ecp_architecture_diagram.pdf)*

### 2.1 Mã hóa trạng thái & trộn 64 Probes (không lộ dữ liệu tương lai)
Tại trạng thái prefix $s$, mạng chỉ nhận thông tin công khai đã quan sát được tới trước bước $k(s)$:
1. **4 vector text embedding** (`Qwen3-Embedding-0.6B`, $1024$-d): $\mathbf{e}_{\mathrm{task}}, \mathbf{e}_{\mathrm{art}}(s), \mathbf{e}_{\mathrm{hist}}(s), \mathbf{e}_{\mathrm{role}}(s)$ cùng metadata chuẩn hóa theo training fold $\mathbf{m}(s)$ đi qua các lớp chiếu $1024 \to 128$ và tầng hợp nhất:
   $$\mathbf{z}_0(s) = \mathrm{Fusion}\big([\phi_1(\mathbf{e}_{\mathrm{task}}),\, \phi_2(\mathbf{e}_{\mathrm{art}}),\, \phi_3(\mathbf{e}_{\mathrm{hist}}),\, \phi_4(\mathbf{e}_{\mathrm{role}}),\, \mathbf{m}(s)]\big) \in \mathbb{R}^{128}.$$
2. **Gated Probe Residual (Trụ cột 1):** Vector probes chuẩn hóa $\mathbf{p}(s) \in \mathbb{R}^{64}$ đi qua $\phi_p: \mathbb{R}^{64} \to \mathbb{R}^{128}$ và trộn có cổng sigmoid để tránh nhiễu khi probe không kích hoạt:
   $$\mathbf{g}_p(s) = \sigma\!\big(W_g [\mathbf{z}_0(s);\, \phi_p(\mathbf{p}(s))] + b_g\big), \qquad \mathbf{z}_1(s) = \mathrm{LayerNorm}\!\big(\mathbf{z}_0(s) + \mathbf{g}_p(s) \odot \phi_p(\mathbf{p}(s))\big).$$
3. **Downstream Cross-Attention:** Dùng $\mathbf{z}_1(s)$ làm query chú ý (4-head MHA) tới $4 - k(s)$ vector mô tả phụ thuộc chặng sau, trộn qua `context_gate` và nén qua semantic trunk $128 \to 64$ để thu $\mathbf{h}_{\mathrm{sem}}(s) \in \mathbb{R}^{64}$.

### 2.2 Tách đôi thành 2 nhánh đầu ra (vì sao phải tách?)
Gọi $\mathbf{e}_{\mathrm{act}}(s) \in \mathbb{R}^{64}$ là embedding lịch sử hành động trước đó và $\phi_b(A) \in \mathbb{R}^{64}$ là biểu diễn 3 chiều của ngân sách cho phép hiện tại $A$:
$$\tilde{\mathbf{b}}(A) = \left[\frac{A}{\max(B_{\mathrm{ref}}, 1)},\;\; \frac{\log(1+A)}{\log(1+\max(B_{\mathrm{ref}}, 1))},\;\; \operatorname{clip}\!\left(\frac{A}{\max(B_{\mathrm{ref}}, 1)}, 0, 2\right)\right].$$

- **Branch A — Budget-Conditioned Actor-Critic (`joint`, dùng cho `ECP-PPO`):**
  $$\mathbf{h}_{\mathrm{joint}}(s, A) = \mathrm{MLP}_{\mathrm{joint}}\big([\mathbf{h}_{\mathrm{sem}}(s);\, \mathbf{e}_{\mathrm{act}}(s);\, \phi_b(\tilde{\mathbf{b}}(A))]\big) \in \mathbb{R}^{64}$$
  Xuất xác suất chính sách $\pi_\theta(\mathrm{V} \mid s, A) = \sigma(w_\pi^\top \mathbf{h}_{\mathrm{joint}} + b_\pi)$ và hàm giá trị trạng thái $V_\theta(s, A) = w_V^\top \mathbf{h}_{\mathrm{joint}} + b_V$.
- **Branch B — Budget-Free Counterfactual Trunk (`cf_trunk`, dùng cho `ECP-Alloc`):**
  $$\mathbf{h}_{\mathrm{cf}}(s) = \mathrm{MLP}_{\mathrm{cf}}\big([\mathbf{h}_{\mathrm{sem}}(s);\, \mathbf{e}_{\mathrm{act}}(s)]\big) \in \mathbb{R}^{64}$$
  Tách hoàn toàn khỏi ngân sách $A$ để học 5 đại lượng nội tại của trạng thái $s$:
  $$\hat{Q}_S(s) = \sigma(z_S),\quad \hat{Q}_V(s) = \sigma(z_V),\quad \hat{P}_{\mathrm{help}}(s) = \sigma(z_{\mathrm{help}}),\quad \hat{P}_{\mathrm{harm}}(s) = \sigma(z_{\mathrm{harm}}),\quad \widehat{\log c}(s) = w_c^\top \mathbf{h}_{\mathrm{cf}} + b_c.$$

---

## 3. Trụ cột 1: 64 Probes không tốn Teacher Token (`darc_fulltree_probes.py`)

Toàn bộ probes chỉ quan sát đề bài công khai (`task.prompt`, `entry_point`) và artifact Student tính tới prefix hiện tại, chạy trong sandbox Landlock/seccomp (`signal.alarm(2)`), tuyệt đối không đụng hidden tests hay chi phí Teacher tương lai:

| Nhóm | Số chiều (v1 → v2) | Tín hiệu đại diện |
|---|---:|---|
| Regime & Dataset | 6 → **6** | `is_cp1..3`, `is_bigcodebench`, `is_humaneval`, `is_livecodebench` |
| CP1 Plan & Contract | 6 → **11** | `plan_steps_count`, `plan_edge_cases_count`, `plan_mentions_params_ratio`, `plan_mentions_return_type`, `plan_missing_req_exc_ratio`, `plan_prompt_coverage_ratio` |
| Code AST / CFG | 11 → **25** | `syntax_ok`, `max_nesting_depth`, `cyclomatic_complexity_log`, `broad_except_swallow`, `shadowed_builtin_count`, `return_type_static_mismatch`, `missing_starter_import_ratio`, `cp2_to_cp3_ast_nodes_delta` |
| Sandbox Public Exec & Spec | 7 → **12** | `public_tests_avail/passed`, `public_pass/fail_ratio`, `spec_default_ran`, `spec_default_bug_crash`, `spec_default_ret_mismatch`, `spec_exc_checked`, `spec_exc_satisfied`, inline `>>>` doctests cho BigCodeBench |
| CP2 → CP3 Delta | 10 → **10** | `cp2_to_cp3_syntax_fixed/broken`, `cp2_to_cp3_public_fixed/broken`, `cp2_to_cp3_code_diff_ratio`, `reviewer_changed`, `reviewer_issue_count` |

---

## 4. Trụ cột 2: Tree-Exact Counterfactual DP (`exact_counterfactual_dp`)

![Tree-Exact Counterfactual DP và Online Primal-Dual VPT Replay](../results/darc_qwen38_fulltree_ecp_v2_500/figures/ecp_dp_and_primal_dual.png)

*Hình 3. Trái: Quy hoạch động ngược từ 8 lá về 7 prefix (`exact_counterfactual_dp`). Phải: Quy trình hiệu chỉnh giá bóng và điều phối ngân sách toàn cục (`strict_ecp_replay`). [PDF vector](../results/darc_qwen38_fulltree_ecp_v2_500/figures/ecp_dp_and_primal_dual.pdf)*

### 4.1 Truy hồi ngược chính xác trên cây 8 nhánh (Zero Rollout Variance)
Với chính sách tham chiếu hiện tại $p_s = \pi_{\theta_{\mathrm{old}}}(\mathrm{V} \mid s, A)$ tại mỗi nút $s \in \mathcal{S}$, ta tính chính xác theo chiều từ lá về gốc (Hình 3 trái):

- **Tại tầng lá ($|s| = 2$, tức $s \in \{\mathrm{SS}, \mathrm{SV}, \mathrm{VS}, \mathrm{VV}\}$):**
  $$Q_{\mathrm{acc}}(s, \mathrm{S}) = Y_{s\mathrm{S}}, \qquad Q_{\mathrm{acc}}(s, \mathrm{V}) = Y_{s\mathrm{V}},$$
  $$Q_{\mathrm{cost}}(s, \mathrm{S}) = 0, \qquad Q_{\mathrm{cost}}(s, \mathrm{V}) = c(s),$$
  $$P_{\mathrm{help}}(s) = \max(Y_{s\mathrm{V}} - Y_{s\mathrm{S}},\, 0), \qquad P_{\mathrm{harm}}(s) = \max(Y_{s\mathrm{S}} - Y_{s\mathrm{V}},\, 0).$$

- **Tại tầng trung gian ($|s| \in \{1, 0\}$, tức $s \in \{\mathrm{S}, \mathrm{V}, \varnothing\}$):**
  $$V_{\mathrm{acc}}(s) = (1 - p_s)\,Q_{\mathrm{acc}}(s, \mathrm{S}) + p_s\,Q_{\mathrm{acc}}(s, \mathrm{V}), \qquad Q_{\mathrm{acc}}(s, a) = V_{\mathrm{acc}}(sa),$$
  $$V_{\mathrm{cost}}(s) = (1 - p_s)\,Q_{\mathrm{cost}}(s, \mathrm{S}) + p_s\,Q_{\mathrm{cost}}(s, \mathrm{V}), \qquad Q_{\mathrm{cost}}(s, \mathrm{S}) = V_{\mathrm{cost}}(s\mathrm{S}), \quad Q_{\mathrm{cost}}(s, \mathrm{V}) = c(s) + V_{\mathrm{cost}}(s\mathrm{V}).$$
  Với $P_{\mathrm{help}}(s)$ và $P_{\mathrm{harm}}(s)$ ở $s \in \{\mathrm{S}, \mathrm{V}, \varnothing\}$, ECP ghép cặp phản thực nhánh `S` vs `V` có trọng số xác suất đi tiếp ở các bước sau theo $\pi_{\theta_{\mathrm{old}}}$:
  $$P_{\mathrm{help}}(s) = \sum_{u \in \{\mathrm{S},\mathrm{V}\}^{2-|s|}} w_{\mathrm{old}}(u \mid s\mathrm{S})\,\max(Y_{s\mathrm{V}u} - Y_{s\mathrm{S}u},\, 0), \qquad P_{\mathrm{harm}}(s) = \sum_{u \in \{\mathrm{S},\mathrm{V}\}^{2-|s|}} w_{\mathrm{old}}(u \mid s\mathrm{S})\,\max(Y_{s\mathrm{S}u} - Y_{s\mathrm{V}u},\, 0).$$

- **Lợi ích Lagrangian & Lợi thế phản thực (Counterfactual Advantage):**
  Đặt giá token $\alpha_b = \lambda_b / B_{\mathrm{ref}}$ cho mức ngân sách $b \in \{0.25, 0.50, 0.75, 1.0\}$:
  $$Q_{\mathrm{util}}(s, a) = Q_{\mathrm{acc}}(s, a) - \alpha_b\, Q_{\mathrm{cost}}(s, a), \qquad V_{\mathrm{util}}(s) = (1-p_s)\,Q_{\mathrm{util}}(s, \mathrm{S}) + p_s\,Q_{\mathrm{util}}(s, \mathrm{V}),$$
  $$A(s, a) = Q_{\mathrm{util}}(s, a) - V_{\mathrm{util}}(s).$$

### 4.2 Hàm mất mát huấn luyện tổng hợp
Gọi $\rho_{\mathrm{old}}(s)$ là xác suất chính sách cũ đi tới prefix $s$ (`reach(s)`), và $r_V(s) = \frac{\pi_\theta(\mathrm{V}|s,A)}{p_s}$, $r_S(s) = \frac{1-\pi_\theta(\mathrm{V}|s,A)}{1-p_s}$:
1. **Tree-Exact PPO Actor Loss** (tích phân trên *cả hai nhánh* S và V, triệt tiêu hoàn toàn phương sai lấy mẫu):
   $$\mathcal{L}_{\mathrm{actor}}(\theta) = -\frac{1}{|\mathcal{B}|}\sum_{i \in \mathcal{B}}\sum_{s \in \mathcal{S}} \rho_{\mathrm{old}}(s)\Big[ p_s\,\min\big(r_V(s) A(s,\mathrm{V}),\, \mathrm{clip}(r_V(s), 1\!\pm\!\epsilon_c) A(s,\mathrm{V})\big) + (1-p_s)\,\min\big(r_S(s) A(s,\mathrm{S}),\, \mathrm{clip}(r_S(s), 1\!\pm\!\epsilon_c) A(s,\mathrm{S})\big) \Big].$$
2. **Critic & Counterfactual Decomposition Losses** (với label smoothing $\epsilon_{\mathrm{ls}} = 0.05$ trên mục tiêu $y \mapsto (1-\epsilon_{\mathrm{ls}})y + 0.5\epsilon_{\mathrm{ls}}$ ở ECP v2):
   $$\mathcal{L}_{\mathrm{critic}} = \mathrm{MSE}\big(V_\theta(s,A),\, V_{\mathrm{util}}(s)\big), \qquad \mathcal{L}_{\mathrm{cost}} = \mathrm{SmoothL1}\!\left(\widehat{\log c}(s),\, \log\!\left(1 + \frac{c(s)}{1000}\right)\right),$$
   $$\mathcal{L}_{\mathrm{cf}} = \frac{1}{2}\Big(\mathrm{BCE}(\hat{Q}_S, \tilde{Q}_{\mathrm{acc}}^S) + \mathrm{BCE}(\hat{Q}_V, \tilde{Q}_{\mathrm{acc}}^V)\Big) + \frac{3}{4}\Big(\mathrm{BCE}(\hat{P}_{\mathrm{help}}, \tilde{P}_{\mathrm{help}}) + \mathrm{BCE}(\hat{P}_{\mathrm{harm}}, \tilde{P}_{\mathrm{harm}})\Big).$$
3. **Tổng hàm mất mát:**
   $$\mathcal{L}_{\mathrm{total}} = \mathcal{L}_{\mathrm{actor}} + 0.5\,\mathcal{L}_{\mathrm{critic}} + 1.0\,\mathcal{L}_{\mathrm{cf}} + 0.25\,\mathcal{L}_{\mathrm{cost}} + w_{\mathrm{KL}}\,\overline{\mathrm{KL}}(\pi_\theta \,\|\, \pi_{\mathrm{anchor}}) - w_{\mathrm{ent}}\,\overline{\mathcal{H}}(\pi_\theta).$$
   Ở **ECP v2**, $\mathcal{L}_{\mathrm{cf}}$ và $\mathcal{L}_{\mathrm{cost}}$ chỉ cập nhật **1 lần/batch/epoch** (thay vì 16 lần như v1) và giữ prior `cp3_anchor` $[0.08, 0.08, 0.85]$ ở warm-up.

---

## 5. Trụ cột 3: Online Primal-Dual VPT Allocation (`strict_ecp_replay`)

Cách đọc trực quan vòng lặp điều phối ở Hình 3 phải:
1. **Lợi ích ròng điều chỉnh rủi ro (`delta_v`):** kết hợp chênh lệch độ chính xác kỳ vọng và độ chênh giúp/hại có phạt rủi ro $\gamma_{\mathrm{harm}}$ (`1.0` ở v2, `1.5` ở v1):
   $$\Delta_V(s) = \frac{1}{2}\big(\hat{Q}_V(s) - \hat{Q}_S(s)\big) + \frac{1}{2}\big(\hat{P}_{\mathrm{help}}(s) - \gamma_{\mathrm{harm}}\,\hat{P}_{\mathrm{harm}}(s)\big).$$
2. **Hiệu suất giá trị trên mỗi nghìn token (`VPT`):** từ chi phí dự đoán $\hat{c}(s) = 1000\cdot\max(\exp(\widehat{\log c}(s)) - 1,\, 0.2)$, tính:
   $$\mathrm{VPT}(s) = \frac{\Delta_V(s)}{\max\!\left(\frac{\hat{c}(s)}{1000},\; 0.25\right)}.$$
3. **Hiệu chỉnh giá bóng thuần trên training fold (`_calibrate_shadow_prices`):**
   Tìm cặp $(\tau_{\mathrm{floor}}, \lambda_0)$ tối đa hóa $\mathrm{Acc}_{\mathrm{train}} - 5\!\times\!10^{-7}\cdot\frac{\mathrm{Spent}_{\mathrm{train}}}{N_{\mathrm{train}}}$ dưới trần ngân sách train để tránh đốt tiền vào ca lợi ích âm.
4. **Cổng quyết định & cập nhật đối ngẫu trực tuyến trên held-out:**
   Tại task thứ $t \in \{0, \dots, N-1\}$ và checkpoint $s$:
   $$a_t = \begin{cases} \mathrm{V} & \text{nếu } \Delta_V(s) > \tau_{\mathrm{floor}} \;\land\; \mathrm{VPT}(s) \ge \lambda_t \;\land\; R_{\mathrm{global}} \ge R_{\mathrm{hard}}, \\ \mathrm{S} & \text{ngược lại.} \end{cases}$$
   Sau mỗi task, nếu `is_binding = 1`, cập nhật giá bóng $\lambda_t$ theo sai lệch nhịp tiêu token thực tế $S_{\mathrm{spent}, t}$ so với quỹ tuyến tính kỳ vọng:
   $$\lambda_{t+1} = \mathrm{clip}\!\left(\lambda_t + \eta_{\mathrm{dual}}\,\frac{S_{\mathrm{spent}, t} - B_{\mathrm{cap}}\cdot\frac{t+1}{N}}{B_{\mathrm{cap}}},\;\; \max(0,\, 0.25\lambda_0),\;\; \max(4\lambda_0,\, 1.0)\right), \quad \eta_{\mathrm{dual}} = 0.15.$$

---

## 6. Tiến hóa thiết kế & Kết quả đối chiếu (`DARCV` → `ECP v1` → `ECP v2`)

![Đối chiếu ECP với DARCV và nâng cấp 64 probes](../results/darc_qwen38_fulltree_ecp_v2_500/figures/ecp_vs_darcv_comparison.png)

*Hình 4. Trái: Đường Accuracy–Teacher Tokens của ECP v2 (`ECP-PPO v2` đạt 62,53%, `ECP-Alloc v2` kẹt tại 0,94M) và ECP v1 so với DARCV, PPO, Always CP3, Direct Solve và Offline Oracle trên 500 tasks. Phải: Mở rộng 40 → 64 probes ở ECP v2 cho BigCodeBench và CP1/CP2. [PDF vector](../results/darc_qwen38_fulltree_ecp_v2_500/figures/ecp_vs_darcv_comparison.pdf)*

| Hạng mục | **DARCV** (Value Learning) | **ECP v1** | **ECP v2** (bản mới nhất) |
|---|---|---|---|
| **Probes** | 0 (chỉ Qwen3 embedding) | 40 probes (thiếu BigCodeBench spec & AST/CFG sâu) | **64 probes** (+AST/CFG, CP1 contract, BCB doctest/spec sandbox) |
| **Anchor prior** | Không | `no_anchor` (làm `ECP-PPO` gọi lan CP1/CP2) | **`cp3_anchor`** (`[0.08, 0.08, 0.85]`) giữ ổn định đa chặng |
| **Huấn luyện `cf_trunk`** | MSE trên `Q` phụ thuộc `allowance` | Update `cf_loss` 16×/epoch → **bão hòa `{0, 1}`** | Update **1×/batch/epoch** + `label_smoothing=0.05` + `cf_dropout=0.25` |
| **Hiệu chỉnh VPT & Harm** | So sánh cứng `Q_V > Q_S` | `harm_penalty=1.5`, lọc `delta_v > 0.01` → **kẹt ở 1,10M tokens** | `harm_penalty=1.0`, mở lưới tìm `(floor, vpt_threshold)` theo đúng trần ngân sách |
| **Tối ưu GPU / I/O** | Copy CPU→GPU từng bước, lưu mỗi epoch | Copy CPU→GPU từng bước, 108k lượt replay (~42m26s) | **`ecp_base_arrays` trên VRAM GPU**, batch `cf_heads` khi `alloc` replay (**5m02s**, nhanh 8,4×), lưu `last.pt` mỗi 10 epoch |
| **Accuracy (500 tasks)** | `48,27%–54,73%` (tối đa `1,91M` tok) | `ECP-Alloc: 52,20%` (`1,10M` tok); `ECP-PPO: 60,00%` (`4,79M` tok) | **`ECP-PPO: 56,80%` (`25%`) / `57,93%` (`1,92M`) / `62,53%` (`50%–100%`, `2,74M` tok, `7,3` Harm)**; `ECP-Alloc: 51,07%` (`0,94M` tok do `is_binding=0`) |

> [!NOTE]
> **Giải thích kết quả thực nghiệm ECP v2 ([ecp_comparison.md](../results/darc_qwen38_fulltree_ecp_v2_500/report/ecp_comparison.md)):**
> - **`ECP-PPO` ở v2 đã vượt `Always CP3` (`62,20%`) và `PPO` (`62,20%`) lên `62,53%`** tại `50%–100%` (ngang đỉnh `EvoRoute` nhưng tiết kiệm **4,15M** Teacher tokens và giảm **6,5×** harmful calls).
> - **`ECP-Alloc` vẫn kẹt ở `939,5K` tokens (`51,07%`)** vì `cf_trunk` vẫn memorize tập train 400 task (`71,29%`, `cf_loss = 0,0203`), khiến `_calibrate_shadow_prices` trên tập train khóa $\tau_{\mathrm{floor}} = 0.02$ và `is_binding = 0`. Khi bỏ chốt chặn này và xếp hạng $\mathrm{VPT}$ trực tiếp trên OOF của chính trọng số `ecp_full` đã lưu, accuracy đạt **`57,80%`** (`25%`) và **`58,00%`** (`1,917M`).
