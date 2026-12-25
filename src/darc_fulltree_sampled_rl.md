# DARC Full-Tree with PPO, GRPO and A2C

The experiment has **12 configurations**. Each of PPO, GRPO and A2C runs with Qwen3 Embedding and UniXcoder, with and without the CP3 anchor. Each configuration fits five task-disjoint folds for each of three seeds, for **180 fold fits** in total. Both encoders use their existing frozen embedding caches. The configurations use the same 500 Full-8 tasks, six evaluation caps and strict Teacher-token replay as the existing Full-Tree comparison.

## Training

At each task and training budget, the actor scores the seven pre-action states. Sampling an eight-way leaf from the product of its branch probabilities is equivalent to sampling the three checkpoint decisions sequentially. The simulator reads the selected trajectory's cached outcomes and Verify costs after sampling. Each Verify pays the current Lagrangian token penalty at its checkpoint. Final correctness contributes a terminal reward of 0 or 1. The token multiplier is updated from observed rollout spend per budget. The original five-epoch CP3 warm-up and anchor KL apply only in the anchor arm.

| Algorithm | Update in this experiment |
|---|---|
| PPO | One trajectory per task and budget, a learned state-value critic, three-step undiscounted returns, then four clipped actor/critic updates on the sampled batch |
| GRPO | Eight independent samples with replacement per task and budget, normalized trajectory utility within the group, then four clipped updates with a critic-free actor |
| A2C | One trajectory per task and budget, a learned state-value critic, three-step undiscounted returns and one synchronous update |

An equal-reward GRPO group has zero policy advantage. The entropy regularizer is shared. For the sampled update, dropout is disabled in both behavior and update passes so log-probability ratios refer to the same policy parameterization. The original replay uses the saved actor only. This is an adaptation of policy-gradient methods to the Full-8 simulator. The three methods see different numbers of sampled episodes or optimizer updates per epoch. The comparison measures policy accuracy and verification cost under matched evaluation budgets. [PPO](https://arxiv.org/abs/1707.06347) · [GRPO](https://arxiv.org/abs/2402.03300) · [A2C](https://openai.com/index/openai-baselines-acktr-a2c/)

## Run and resume

```bash
cd /home/llm/hainn/hainn/agent_verification_budget
CUDA_VISIBLE_DEVICES=2 bash scripts/run_darc_fulltree_rl.sh --all --resume
```

The command trains the 12 settings sequentially in six encoder–algorithm bundles. Each bundle contains both anchor variants. Progress is shown per fold and epoch. The runner saves per-epoch state, fold actor checkpoints, deterministic and stochastic replay tables, and diagnostics. Reuse the same command after interruption. For an individual pair, pass `--train --encoder qwen3 --algorithm ppo --resume`. For already completed runs, `--report` rebuilds the summary from saved outputs.

The output root is `results/darc_qwen38_fulltree_rl_500/`. The final report is `report/comparison.md`. The `tables/` directory includes accuracy, Teacher and total token costs, checkpoint selection and effects, seed-level metrics and paired differences against the matching exact Full-Tree policy and Fixed CP3. The `figures/` directory contains accuracy–cost JPEG/PDF plots, and `logs/` contains console logs.
