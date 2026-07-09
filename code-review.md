# Code Review: OnPolicy Flow-OPD-lite v2

## Scope

Preserve official Flash-WAM for optimizer steps 0-999, then add a conservative
action-only student-source repair objective through step 2000.

## Reviewed Changes

1. The old data endpoint-FM term is disabled for this experiment.
2. A detached student x0 proposal is re-noised at scheduler sigma in
   `[0.05, 0.5]`; teacher and student direct velocities are compared with a
   masked Huber loss every eight optimizer steps from step 1000.
3. Sigma-normalized teacher/student x0 gap selects easy, repairable, and hard
   samples with weights `0.25`, `1.5`, and `0.0`. Bucket decisions and targets
   are detached and are not normalized across the batch.
4. A weight-0.02 offline manifold anchor reuses the main forward and emphasizes
   valid gripper channels, action-tail steps, and gripper-transition windows.
5. The on-policy direct-velocity global weight is 0.02 and is not divided by
   gradient accumulation. Cross-rank finite reduction guards its extra backward.
6. W&B is mandatory by default; rank 0 logs loss, grad norm, learning rate,
   optimizer step, raw/weighted repair losses, gap, and bucket fractions.

## Findings

No blocking issue remains after two independent reviews. The operational launch
must explicitly use `CONFIG_FILE=config_robotwin_1v2a`, start without any
`RESUME_FROM_*`, and set `MAX_TRAIN_STEPS=2000`.

## Checks

Passed in the same A800 Python dependency environment used by training:

```text
python3 -m pytest -q distillation/test_action_flow_matching.py
8 passed
python3 -m py_compile ...
git diff --check
config import: max_train_steps=2000, enable_wandb=True
```

## Runtime Gate

ACP submission is accepted only after four ranks are alive, optimizer step is
increasing, loss/grad_norm/lr are finite, and an offline W&B run is writing to
the shared run directory for later sync to the configured local W&B server.
