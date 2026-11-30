# diffusion-policy-world-models

This repository reimplements Diffusion Policy (Chi et al., RSS 2023) on the Push-T task, starting from the authors' notebooks, and uses it to study two questions:

1. Can the policy keep its performance with far fewer sampling steps, using DDIM or flow matching?
2. Can a world model learned from data replace the simulator to rank policies?

## Overview

### Diffusion Policy on Push-T

In Push-T, a circular agent must push a T-shaped block onto a fixed target. The score of an episode is the maximum fraction of the target covered by the block. At each decision, Diffusion Policy observes the last two states, generates a sequence of 16 actions by denoising Gaussian noise, and executes the first 8 of them. The original policy uses 100 DDPM denoising steps, each one a full pass through a 1D U-Net. This repository adds two faster samplers: DDIM, which reuses the same network with fewer steps, and flow matching, which trains the network to predict a velocity field integrated with a few Euler steps.

### Evaluating policies in a world model

Evaluating a policy normally requires the simulator or the real robot. A learned world model offers an alternative: it predicts the next states from the current state and the actions of the policy, so a whole episode can be played inside the model and scored with the same rule as in the simulator. The question is whether the scores obtained this way put the policies in the same order as the simulator.

The experiments compare 28 variants of the state-based policy, which differ by sampler, number of steps, action horizon and training length, on the same 150 initial states. Four world models are tested. Two architectures, a deterministic MLP and a conditional diffusion U-Net, are each trained either on the demonstrations alone or on the demonstrations and 800 episodes played by the policies.

## Results

### Reproduction

With the state-based policy, DDPM with 100 steps, 3 training seeds and 50 initial states, the last 10 checkpoints reach a score of 0.856 ± 0.012 on average and the best checkpoint 0.883 ± 0.024. The paper reports 0.91 and 0.95.

### Fewer sampling steps

![Score against the number of sampling steps](assets/steps.png)

The figure shows the score against the number of sampling steps on 150 initial states, with shaded bands of one standard error. With a single step, flow matching keeps a score of 0.78 while DDIM falls to 0.13. With 10 steps, flow matching reaches 0.84, above DDPM with 100 steps (0.78).

### Multimodality

![Episodes of each sampler from a symmetric scene](assets/multimodality.png)

In this scene, symmetric about the diagonal of the arena, going around the T by the left or by the right is equally good. Each sampler plays 50 episodes from it, and each trajectory is coloured by the side it takes, blue for the left and red for the right.

No sampler sends the agent straight into the block, which is what a policy averaging the two ways would do. DDPM already favours the right side (68 %), and flow matching with 10 steps pushes this preference to 94 %, almost losing the left side. With a single step, flow matching stays close to DDPM (76 %).

### Ranking policies in a world model

![Rank of the 28 policies in the simulator and in each world model](assets/ranking.png)

Each line joins the rank of one policy in the simulator (left end) to its rank in a world model (right end). A crossing marks a pair of policies that the world model puts in the wrong order.

| World model | Pairs in the right order | Pairs with a real gap above 0.05 | Bias |
|---|---|---|---|
| MLP, demonstrations | 81 % | 91 % | +0.255 |
| U-Net, demonstrations | 75 % | 84 % | +0.281 |
| MLP, demonstrations and rollouts | 92 % | 100 % | +0.015 |
| U-Net, demonstrations and rollouts | 86 % | 96 % | +0.021 |

A pair of policies is in the right order when the world model and the simulator agree on which one scores higher. The bias is the imagined score minus the real score, averaged over the policies. As a reference, the simulator compared with itself on two halves of 75 initial states puts 86 % of the pairs in the same order, because the 14 best policies score between 0.76 and 0.85. The MLP trained with rollouts orders correctly every pair whose real scores differ by more than 0.05.

### Why demonstrations are not enough

![Prediction error on the position of the T](assets/horizon_error.png)

The figure shows the error on the position of the T over the 8 predicted steps, on held-out demonstrations (left) and on policy rollouts from the test states (right). The dashed grey line is the error of a model that predicts no motion of the T. On rollouts, the models trained on demonstrations alone do no better than this baseline, and the U-Net does worse.

![The same episode in the simulator and in three world models](assets/traversal.gif)

This episode, played from the same initial state in the simulator (left) and in three world models, shows where the problem comes from. In the simulator the agent pushes the block, but in the world models it goes into it, as the red frames show. The demonstrations never contain this situation, so from that point on the predicted motion of the T no longer follows the physics.

The demonstrations also bias the models in another way. Since almost all of them end with the T on the target, the models learn that the T tends to move toward it, and in the imagined episodes the T is drawn to the target even when the agent barely pushes it.

Imagined episodes therefore reach a higher coverage than real ones. In this episode, the MLP trained on demonstrations reaches 0.96 after 109 steps, when the simulator is still at 0.40, which is where the bias in the table above comes from.

Adding 800 rollouts to the training data removes most of this error: after 8 predicted steps, the error on rollouts falls to about 3 px, the level that the first two models reach on held-out demonstrations.

## Usage

```
pip install -r requirements.txt
```

The dataset and the authors' checkpoints are downloaded on first use.

### Policies

```
python train.py --obs state --epochs 100                 # --obs image for the image-based policy
python train.py --obs state --method fm --epochs 100     # flow matching
python eval.py --obs state --ckpt pusht_state.ckpt       # one episode, writes vis.mp4
```

`notebooks/train_colab.ipynb` runs the flow-matching training on Colab.

### Benchmark

```
python benchmark.py --ckpt pusht_state.ckpt --sampler DDIM --num-inference-steps 10 \
    --num-episodes 50 --start-seed 100000
```

The sampler is `DDPM`, `DDIM` or `FM`. Results go to `results/sim/`.

### World models

```
python world_model_training.py --model mlp --epochs 100 --lr 1e-3
python world_model_training.py --model unet --epochs 100
python imagine.py --ckpt pusht_state.ckpt --wm-ckpt checkpoints/wm_mlp.ckpt --num-episodes 50
```

`--trajectories results/train/*/` adds policy rollouts to the training data. `imagine.py` writes to `results/imagined/`.

### Multimodality

```
python multimodality.py --fm-ckpt fm_seed0.ckpt --samplers DDPM:100 DDIM:10 DDIM:1 FM:10 FM:1
```

From mirror-symmetric scenes, where going around the T by the left or by the right is equally good, the script samples action sequences and plays episodes with each sampler, and counts how often each side is taken. `notebooks/multimodality_colab.ipynb` runs it on Colab. Results go to `results/multimodality/`.

### Analysis

```
python -m analysis.ranking_metrics      # pairs in order, bias, noise floor of the simulator
python -m analysis.steps                # figures of this README, written to assets/
python -m analysis.ranking
python -m analysis.horizon_error
python -m analysis.traversal_gif
```

## Files

| Path | Content |
|---|---|
| `train.py`, `eval.py`, `benchmark.py` | policy training and evaluation |
| `world_model_training.py`, `imagine.py` | world model training and evaluation inside a world model |
| `multimodality.py` | left/right mode test for DDPM, DDIM and FM |
| `diffusion_policy/` | environment, demonstrations, U-Net, image encoder, flow matching |
| `world_model/` | world models and their training data |
| `analysis/` | metrics and figures |
| `notebooks/` | Colab versions of the training and of the multimodality test |
| `results/` | scores of every evaluation, in the simulator (`sim/`), in the world models (`imagined/`) and on the training seeds (`train/`) |

## Credits

The Push-T environment, the dataset code, the U-Net and the vision encoder come from [Diffusion Policy](https://github.com/real-stanford/diffusion_policy) (Chi et al., RSS 2023), released under the MIT license.
