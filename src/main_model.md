# DARC Full-Tree Budgeted Policy Optimization

**Active policy:** DARC Full-Tree · Qwen3 Embedding · No Anchor.

DARC learns when to ask a Teacher to verify an intermediate result. It optimizes final task correctness under a shared Teacher-token budget across a fixed Planner → Coder → Reviewer workflow. At each checkpoint it emits one probability of asking for verification. During training, the objective uses all eight recorded Skip/Verify trajectories to propagate the consequences of later decisions back to earlier actions.

The active configuration reuses the matched 500-task No Anchor policy, which reaches **62.33% accuracy at 2,748,088 actual Teacher tokens** on cross-fitted replay. [Active configuration](../configs/darc_qwen38_fulltree_500_qwen3_no_anchor.yaml) · [Original Qwen3 comparison](../results/darc_qwen38_fulltree_500_qwen3_embedding/report/darc_fulltree_report.md)

## 1. Main flow

~~~text
OFFLINE TRAINING
Cached Full-8 trees
  ├─ 7 pre-action states ── frozen Qwen3 Embedding + observable features
  │                           └─ budget-conditioned policy ── 7 Verify probabilities
  └─ 8 terminal outcomes and recorded token costs
                               └─ exact path-weighted objective ── AdamW update

SEQUENTIAL DECISION AND REPLAY
Public task + current artifact + observed history + budget allowance
  → frozen features → DARC Verify probability → threshold + global token reserve
  → one selected action → resulting artifact and next checkpoint
  → completed-call token usage updates the ledger → terminal correctness
~~~

The Qwen2.5-Coder-7B Student generates the Planner, Coder, and Reviewer artifacts. The Qwen3.8-27B-FP8 Teacher verifies an artifact only on a Verify edge. The experiment replays their cached execution traces. The DARC policy network is the trainable component.

## 2. Data and decision tree

Each task has seven branch-specific pre-action states and eight terminal trajectories. The matched 500-task cohort has 3,500 states and 4,000 outcomes across 312 BigCodeBench, 94 HumanEval and 94 LiveCodeBench tasks.

| Checkpoint | Current artifact | Previous actions defining the state |
|---|---|---|
| CP1 · Planner | Plan just produced by the Planner | Empty history |
| CP2 · Coder | Code generated after the chosen CP1 action | S or V |
| CP3 · Reviewer | Reviewed artifact generated after both previous actions | SS, SV, VS, or VV |
| Terminal | Evaluated final artifact | SSS, VSS, SVS, SSV, VVS, VSV, SVV, or VVV |

At CP2 on prefix V, the policy sees the code that follows CP1 Verify. The alternative CP2 state on prefix S has the code resulting from CP1 Skip. These snapshots can differ even on the same task, so each decision uses the state for its actual prefix.

Each leaf stores binary final correctness $Y_\tau$ and recorded Teacher tokens $C_\tau$. Each Verify edge stores its immediate Teacher-token cost, and each prefix stores the tokens from already completed Verifies. The dataset builder checks that summing Verify edge costs along any path reproduces the recorded leaf cost. [500-task fold assignments](../results/darc_qwen38_fulltree_500_qwen3_embedding/tables/task_folds.csv)

## 3. Inputs and outputs

| Policy input | Representation and availability |
|---|---|
| Public problem | Task description, benchmark, difficulty and entry point |
| Current artifact | Structured pre-action Planner, Coder or Reviewer snapshot for the current prefix |
| Observed artifact history | Earlier artifact snapshots on the selected branch, serialized as text |
| Current role | Short description of the agent's responsibility at this checkpoint |
| Downstream dependencies | Text describing each downstream consumer's dependency on this state, conditioned on the public task, entry point and current artifact |
| Numeric metadata | Observable checkpoint, role, artifact and code statistics, plus benchmark and difficulty metadata. Standardization statistics come from the training fold |
| Previous actions | Up to two discrete actions represented by Skip, Verify and padding embeddings |
| Budget | Current per-task allowance represented by three scalar transforms |

The budget input is based on the allowance $A$ and benchmark reference tokens per task $B_{\rm ref}$. Its three features are the allowance ratio, the normalized log allowance, and the allowance ratio clipped to $[0,2]$.

$$
\left[
\frac{A}{\max(B_{\rm ref},1)},\quad
\frac{\log(1+A)}{\log(1+\max(B_{\rm ref},1))},\quad
\operatorname{clip}\left(\frac{A}{\max(B_{\rm ref},1)},0,2\right)
\right].
$$

The network outputs a scalar logit $z_\theta(s,A)$. Applying sigmoid gives $p_\theta(V\mid s,A)$ and its complement gives $p_\theta(S\mid s,A)$. The terminal outcomes and potential Teacher-token costs serve as training targets and replay measurements. At decision time, only the selected branch's observable state is scored. The usage of a Verify call is recorded after that call.

## 4. Architecture

### 4.1 Frozen semantic encoder

The encoder is **Qwen/Qwen3-Embedding-0.6B**, with 1,024-dimensional embeddings. Task text, current artifact, history, current role and dependency descriptions are encoded separately. Each text uses a 512-token window with stride 480 and at most five chunks. The encoder uses last-token pooling within a chunk, averages the chunk representations and L2-normalizes the result. Frozen features are cached and reused across folds and seeds.

On this cohort, the encoding cache contains 11,940 unique texts and 14,730 encoded chunks. The manifest reports full token coverage for the task, current artifact, history and current-role fields. Three downstream dependency text entries hit the chunk limit. [Embedding coverage manifest](../results/darc_qwen38_fulltree_500_qwen3_embedding/run_manifest.json)

### 4.2 State fusion and downstream attention

1. Four independent Linear → LayerNorm → GELU projections map the task, artifact, history and current-role embeddings from 1,024 to 128 dimensions.
2. Their concatenation and the standardized numeric metadata pass through a fusion layer to produce a 128-dimensional state.
3. Four-head attention uses the fused state as the query and the projected downstream dependency embeddings as keys and values. There are three dependency descriptions at CP1, two at CP2 and one at CP3. A padding mask restricts attention to the descriptions present at each checkpoint.
4. A learned sigmoid gate modulates the attention context before a residual addition and layer normalization. The semantic trunk maps this state to 64 dimensions.

For example, CP1 uses descriptions of how the current plan affects the Coder, Reviewer and final evaluator. CP3 uses a description of how the final evaluator consumes the reviewed code. The dependency descriptions are assembled from the current observable state and workflow structure.

### 4.3 Action and budget fusion

Each previous action uses a 32-dimensional embedding. The two positions are flattened and projected to 64 dimensions. The three budget scalars are independently projected to 64 dimensions. The semantic, action and budget vectors are concatenated into a 192-dimensional vector, mapped through a 128 → 64 MLP and projected to one logit. The configured dropout is 0.15.

Each CV seed and fold trains its own copy of this policy. The fold model supplies its held-out task's action probabilities. Aggregation across seeds reports the variation across repeated fits of that policy.

## 5. Exact optimization over the full tree

For one task the network produces seven probabilities for the seven pre-action states. The probability of a trajectory is the product of its three decisions, evaluated at its own prefixes. For VSV, for instance, let $p_h$ denote the Verify probability at prefix $h$ with that prefix's allowance.

$$
P_\theta(\mathrm{VSV})
=
p_\varnothing\, (1-p_\mathrm{V})\, p_\mathrm{VS}.
$$

Adding all eight leaf probabilities gives 1. Given recorded correctness and cost for each leaf, the expected quantities are finite sums.

$$
\mathbb{E}_\theta[Y]=\sum_\tau P_\theta(\tau)Y_\tau,
\qquad
\mathbb{E}_\theta[C]=\sum_\tau P_\theta(\tau)C_\tau .
$$

As a check, the expected cost also equals the sum of **probability of reaching the prefix × probability of Verify at that prefix × immediate Verify cost** over the seven states. This identity accounts for shared Verify prefixes by their reach probabilities.

The training algorithm takes gradients through the path probabilities. Moving the CP1 Verify probability up shifts probability mass to trajectories beginning with V. The desirability of that shift depends on correctness and cost in the whole V subtree relative to the S subtree, weighted by the policy's later decisions. This is how training accounts for downstream verification opportunities without supervised labels for the best path.

### 5.1 Budget-aware objective

The implementation maximizes the following objective, averaged over tasks. $b$ is the budget fraction, $B_b=b B_{\rm ref}$ is the target Teacher cost per task, and $\lambda_b$ is a nonnegative multiplier for that fraction.

$$
J_b(\theta)
=
\mathbb{E}_\theta[Y]
-\lambda_b\frac{\mathbb{E}_\theta[C]-B_b}{\max(B_{\rm ref},1)}
+0.002\,\overline{\mathcal H}.
$$

The bars denote reach-weighted sums over states divided by three decisions. Entropy rewards a less deterministic training policy. The multiplier starts at 0.05 and is updated once per main epoch using the observed normalized expected-cost excess, a learning rate of 0.10, and clipping to $[0,20]$. This makes expected cost a soft constraint during training.

Training budgets are 25%, 50%, 75% and 100% of the policy's reference cost. At each cached prefix, training uses $A=\max(B_b-\text{tokens already spent on that prefix},0)$. Each fold model computes its reference cost from the four training folds. The global replay cap uses the pooled VVV total or the chosen matched budget.

### 5.2 Optimization schedule

The randomly initialized policy trains for 60 epochs with the full-tree objective. The No Anchor variant sets warm-up epochs and the anchor KL weight to zero.

AdamW uses a learning rate of 0.0005, weight decay of 0.0001, task batches of 32 and gradient clipping at norm 5. Each task supplies its entire tree. Checkpoints save weights and fold-specific normalization. Training logs include loss, expected accuracy, token usage and multipliers per epoch. [Training history](../results/darc_qwen38_fulltree_500_qwen3_embedding/tables/training_history.csv)

## 6. Deterministic global-budget replay

For $N$ tasks and budget fraction $b$, the benchmark sets the initial global budget to $\operatorname{round}(bB_{\rm pooled}N)$, where $B_{\rm pooled}$ is mean VVV Teacher cost across the evaluation cohort. The 500-task run includes a cap of **1,917,049 Teacher tokens**, equal to Direct Solve usage on the matched cohort. For each checkpoint in deterministic replay:

1. Calculate the policy allowance as the smaller of the policy's $B_{\rm ref}$ and the remaining global tokens divided by the number of tasks remaining, including the current task. The allowance cap and the policy normalization use the checkpoint's training-fold reference.
2. Score the state on the current prefix using the held-out task's fold model.
3. Verify when the probability is at least 0.50 and the global ledger has at least 30,000 tokens remaining. Otherwise, Skip.
4. On Verify, apply the recorded branch transition and debit its recorded tokens after the action. On Skip, advance along the Skip edge with zero Teacher cost.
5. Follow the resulting branch to the next checkpoint, then read final correctness at the selected leaf.

The allowance influences the policy score. The reserve determines admission against the global ledger. The maximum observed Verify edge cost was 11,762 tokens, below the 30,000-token reserve. This makes the recorded replay globally budget-feasible. Live use requires an enforced per-call spending bound for the same reserve rule. [500-task integrity audit](../results/darc_qwen38_fulltree_500_qwen3_embedding/integrity.json)

The stochastic evaluation integrates raw path probabilities and their cost expectations using the training-style allowance. Deterministic evaluation applies thresholding and the global reserve. Accuracy and tokens below come from deterministic replay.

## 7. Reference results on 500 tasks

The five outer folds keep every task's seven states and eight trajectories together. Each task is scored by a model fitted on the other four folds, across three seeds (20261031, 20261101 and 20261117).

| Global Teacher-token cap | Accuracy | Actual Teacher tokens |
|---:|---:|---:|
| 0 | 39.40% | 0 |
| 1,800,219 · 25% | 55.00% | 1,772,536 |
| 1,917,049 · Direct Solve reference | 55.73% | 1,891,325 |
| 3,600,439 · 50% | 62.33% | 2,748,088 |
| 5,400,658 · 75% | 62.33% | 2,748,088 |
| 7,200,878 · 100% | 62.33% | 2,748,088 |

At full budget, No Anchor uses 4,079,608 total Student + Teacher tokens. Its paired accuracy difference versus fixed CP3 is +0.13 percentage points, with a 95% interval of [−0.13, +0.40]. Fixed CP3 uses 2,591,163 Teacher tokens. [500-task comparison](../results/darc_qwen38_fulltree_value_500/report/comparison.md)

## 8. Implementation and reproducibility

| Component | Source |
|---|---|
| Full-8 tree tensors, prefix states and cost identity | [darc_fulltree_data.py](agent_verify/analysis/darc_fulltree_data.py) |
| Encoder, embedding cache and dependency descriptions | [darc_data.py](agent_verify/analysis/darc_data.py) |
| Policy architecture and checkpoint format | [darc_fulltree_model.py](agent_verify/analysis/darc_fulltree_model.py) |
| Exact leaf probabilities and objective | [darc_fulltree_objective.py](agent_verify/analysis/darc_fulltree_objective.py) |
| Policy training, optimizer and multiplier updates | [darc_fulltree_training.py](agent_verify/analysis/darc_fulltree_training.py) |
| Fold construction, strict replay and aggregation | [darc_fulltree_experiment.py](agent_verify/analysis/darc_fulltree_experiment.py) |
| Seeds, budget and architecture settings | [Active No Anchor config](../configs/darc_qwen38_fulltree_500_qwen3_no_anchor.yaml) |
| Per-budget results and decision traces | [CV summary](../results/darc_qwen38_fulltree_500_qwen3_embedding/tables/cv_summary.csv), [decision trace](../results/darc_qwen38_fulltree_500_qwen3_embedding/tables/decision_trace.csv) |

The 15 evaluated checkpoints are under `results/darc_qwen38_fulltree_500_qwen3_embedding/checkpoints/crossval/no_anchor/`. Run `bash scripts/run_darc_fulltree.sh --crossval --resume` to replay them using the default preset. The replay writes a separate report under `results/darc_qwen38_fulltree_500_qwen3_no_anchor/`. A final fit on all 500 tasks would require an independent evaluation.
