# diffusion-policy-sampling

State-based Diffusion Policy on the Push-T task, split out of the authors' Colab notebook into plain Python files.

```
pip install -r requirements.txt
python train.py --epochs 100 --out pusht_state.ckpt
python eval.py --ckpt pusht_state.ckpt
```

Running `python eval.py` without `--ckpt` downloads the authors' 100-epoch checkpoint. The script runs one episode, prints the maximum target coverage and writes `vis.mp4`.

## Credits

The Push-T environment, the dataset code and the U-Net come from [Diffusion Policy](https://github.com/real-stanford/diffusion_policy) (Chi et al., RSS 2023), released under the MIT license.
