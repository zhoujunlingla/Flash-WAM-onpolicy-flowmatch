# OnPolicy v2

Official Flash-WAM losses and forwards remain unchanged. The experiment starts
from the original teacher initialization, runs official-only through step 999,
then enables the offline anchor and an on-policy update every eight optimizer
steps from absolute step 1000 through the step-2000 checkpoint.

The direct velocity term has global weight 0.02. It is not divided by gradient
accumulation because it runs once, after the eight-microbatch official update,
and only every eight optimizer steps.

The detached student x0 proposal is re-noised at a sigma sampled directly from
the action scheduler in `[0.05, 0.5]`. Frozen teacher and student evaluate the
same state. Their direct masked velocity Huber is weighted per sample by the
sigma-normalized x0 gap buckets; hard samples disable only this velocity term.
Any non-finite on-policy state on any rank disables that backward on all ranks.

The offline manifold anchor adds no forward: it compares main-forward student
and frozen-teacher x0 with detached mask-derived gripper, tail, and transition
weights. This is neither DMD nor a true environment/model rollout; it is a
single detached proposal-and-re-noise correction on the offline training state.
