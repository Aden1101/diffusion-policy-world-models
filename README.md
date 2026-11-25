# diffusion-policy-sampling

Diffusion Policy on the Push-T task, taken out of the authors' Colab notebooks and put into plain Python files. Both the state-based and the image-based versions are there.

```
pip install -r requirements.txt
python train.py --obs state --epochs 100
python eval.py --obs state --ckpt pusht_state.ckpt
```

Use `--obs image` for the image-based policy. Without `--ckpt`, `eval.py` downloads the authors' 100-epoch checkpoint. It runs one episode, prints the maximum target coverage and writes `vis.mp4`.

### Flow matching

`--method fm` trains the same U-Net as a flow-matching velocity field instead of a noise predictor (linear path from noise to action, see `flow_matching.py`). It saves `pusht_<obs>_fm.ckpt`. In the benchmark, `--sampler FM` integrates it with explicit Euler, and `--num-inference-steps` is then the number of Euler steps:

```
python train.py --obs state --method fm --epochs 100
python benchmark.py --obs state --sampler FM --ckpt pusht_state_fm.ckpt --num-inference-steps 10
```

## Credits

The Push-T environment, the dataset code, the U-Net and the vision encoder come from [Diffusion Policy](https://github.com/real-stanford/diffusion_policy) (Chi et al., RSS 2023), released under the MIT license.
