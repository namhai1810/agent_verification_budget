# DARC Full-Tree Value Learning

The experiment reuses the 500 Full-8 tasks matched to Direct Solve, the completed Qwen3 policy run's five task folds and three seeds, and its frozen 1,024-dimensional Qwen3 embeddings. The original artifacts remain in their original directories. Run settings and the paths to the existing cache and token ledger are in [darc_qwen38_fulltree_value_500.yaml](../configs/darc_qwen38_fulltree_value_500.yaml).

## Inputs and objective

Each tree has seven pre-action states and eight terminal trajectories. The network keeps the task, current artifact, prior actions and artifacts, workflow role, downstream dependency descriptions, and remaining allowance. It returns two scalar utilities in the order `Q(Skip), Q(Verify)`. The no-attention ablation uses the same downstream inputs and replaces attention with masked mean pooling. Selective CP3 always skips CP1 and CP2 and fits only the state reached by `SS`.

For each training task and budget, process CP3 first, then CP2, then CP1. The terminal value is 1 for a correct solution and 0 otherwise. For a feasible action, add the continuation value at the action-specific child and subtract `0.05 × immediate Teacher tokens / fold-local mean VVV Teacher tokens`. The child uses the allowance after the action. The continuation is the larger feasible child action value. Infeasible Verify edges cannot win the maximum. They receive a separate low regression target. The loss is MSE over both action values, with a fixed training schedule and metadata statistics fitted only on the four training folds.

During replay the initial task allowance is the remaining global Teacher budget divided by the number of unfinished tasks, capped at the fold-local VVV mean. The value policy carries that allowance forward and debits completed Verify calls as in target construction. It chooses Verify when predicted `Q(Verify) − Q(Skip) > 0` and the original global hard-call reserve of 30,000 tokens fits. Actual Teacher cost is read after choosing the action. The allowance is a model input and a training feasibility constraint. A prediction can spend more than the allowance at runtime while the global ledger still enforces the hard cap. Historical Qwen3 policies use their own per-checkpoint refreshed allowance and keep their original recorded decisions.

The targets assume hindsight-optimal continuation along the cached branches, including their recorded costs and final outcomes. These targets can overstate the value a policy can recover from the current observation. They are local to one task and do not optimize allocation across tasks. They reflect one cached realization per trajectory. Future artifacts, future costs and terminal outcomes are excluded from network inputs. The reported accuracy is cross-fitted on this cohort.

The offline oracle optimizes one trajectory per task with either a Teacher cap or a total Student + Teacher cap. It starts from the cheapest complete cohort, then buys the cheapest marginal upgrades. Each upgrade adds exactly one correct task. Infeasible caps are reported explicitly. Both objectives include the numeric cap **1,917,049**, the observed Direct Solve cost. Only the oracle uses total-token feasibility. The learned and fixed policies retain the original Teacher ledger even in the total-cost plot.

## Run commands

Set up the shell once from the repository root. Run each training command independently, or run the three commands in order on the same GPU. Change `CUDA_VISIBLE_DEVICES` to select a physical GPU. The experiments can run on different GPUs because each variant has its own output directory and the existing cache is read-only.

```bash
cd /home/llm/hainn/hainn/agent_verification_budget
export PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MPLBACKEND=Agg
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
DARC_PY=/home/llm/hainn/miniconda3/envs/agent_verify/bin/python

"$DARC_PY" scripts/run_darc_fulltree_value.py --check
"$DARC_PY" scripts/run_darc_fulltree_value.py --smoke

CUDA_VISIBLE_DEVICES=2 "$DARC_PY" scripts/run_darc_fulltree_value.py --train --variant selective_cp3 --resume
CUDA_VISIBLE_DEVICES=2 "$DARC_PY" scripts/run_darc_fulltree_value.py --train --variant fulltree_value --resume
CUDA_VISIBLE_DEVICES=2 "$DARC_PY" scripts/run_darc_fulltree_value.py --train --variant fulltree_value_no_attention --resume

"$DARC_PY" scripts/run_darc_fulltree_value.py --oracle
"$DARC_PY" scripts/run_darc_fulltree_value.py --report
```

`--resume` loads completed folds and resumes unfinished training from the last completed epoch. Each variant writes its OOF task results, decision trace, and training history after replay. `--report` reads the completed variants, oracle and original Qwen3 policy artifacts, then writes `results/darc_qwen38_fulltree_value_500/report/comparison.md`, six CSV tables, and PNG/PDF cost curves.
