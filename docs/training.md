# GPU training

## Local RTX 5060

From PowerShell at the repository root, after Pixi installation and both data packs,
create a separate environment with [uv](https://docs.astral.sh/uv/). Skip creation
and installation if using the prepared project directory.

```powershell
uv venv --python .pixi/envs/default/python.exe .venv
uv pip install torch==2.9.1+cu128 --index https://download.pytorch.org/whl/cu128
uv pip install torch-geometric==2.8.1 mlflow==3.19.0 pyyaml numpy "laspy[lazrs]" pyproj scipy pillow
uv pip check
$env:PYTHONPATH = "src"
$env:MLFLOW_ENABLE_TELEMETRY = "false"
.venv/Scripts/python.exe -u -m wroclaw_lidar.train --model randlanet
```

The final command also runs via `make train` with that environment installed.
Pass the primary output directory as the sole argument to
`.venv/Scripts/python.exe -u -m wroclaw_lidar.suite` to run the repeat,
PointNet++, the two feature ablations and capped training in sequence.
Each invocation of the suite launches all five remaining jobs. If it is
interrupted, resume by running only missing jobs with the flags in
[suite.py](../src/wroclaw_lidar/suite.py) and compare the six folders manually.

## Cloud alternative

The [notebook](../notebooks/train.ipynb) uses the training and validation archive only.
Keep the notebook and inputs private. The model code checks the full archive hash
before opening the data. Training outputs include the saved config, metrics, best
checkpoint, Git revision, CUDA device name and a local MLflow database.

## Prepare the input

From the repository root run `pixi run data` followed by `pixi run pack` if
`data/blocks.zip` is missing. On the existing laptop it has already been generated.
Check its SHA-256 against [the packing result](../results/blocks.json).
The packed dataset includes no test points. Never upload `data/raw`, corrected labels,
the whole project folder or any credentials.

## Run one job at a time

1. **Colab**. Import the notebook, choose a GPU runtime and run the cells in order.
   When prompted, upload the original `data/blocks.zip` from the laptop.
2. **Kaggle alternative**. Make a copy named `blocks.bin` to prevent automatic ZIP
   extraction. Create a private dataset containing only this copy. Import the notebook,
   attach the private input, enable the GPU and allow Internet for the GitHub clone
   and package installation. Do not put an API token in the notebook.
3. Keep the first job as RandLA-Net. Check the printed GPU, revision and input path.
   The notebook runs one job per execution and keeps the best validation checkpoint.
   Let early stopping finish. Save the output ZIP before the runtime expires.
4. Extract its run directory into `results/runs/` locally. Keep `metrics.json`,
   `config.yaml`, `best.pt` and `mlflow.db` together. Repeat the run from the same
   revision and seed before claiming reproducibility.
5. For the comparison set the model to `pointnet2`. For the two feature ablations
   use `randlanet` and select `height` or `intensity` under `DROP`. Each setting
   requires its own run. For the low-density experiment run `pixi run pack --thin`
   and use `data/blocks-thin.zip` with `THIN = True` (Kaggle filename
   `blocks-thin.bin`). The cap applies before block
   sampling and leaves all validation examples untouched.

After all six full runs, use `pixi run experiments` followed by their six run directory
paths. It verifies the checkpoints and budgets before writing `results/models.md`
and `results/models.json`. The earlier standard RandLA-Net run is the primary one.
Then run `.venv/Scripts/python.exe -m wroclaw_lidar.speed` with `PYTHONPATH=src`
to append full-density validation timings to the table. Use a free GPU for timing.

## Implementation and checks

The PyG block loader feeds two compact implementations inspired by the
[RandLA-Net example](https://github.com/pyg-team/pytorch_geometric/blob/master/examples/randlanet_segmentation.py)
and [PointNet++ example](https://github.com/pyg-team/pytorch_geometric/blob/master/examples/pointnet2_segmentation.py).
Dense PyTorch neighbourhood queries avoid additional compiled graph extensions.
RandLA-Net uses two local attention stages per residual block, four random
decimations and nearest-neighbour skip decoding. Evaluation uses deterministic
decimation of the randomly sampled inputs. PointNet++ uses farthest point sampling,
radius-limited grouping, global pooling and three-neighbour interpolation.
Both models use the same block size, optimizer, early stopping and maximum epochs.
The notebook uses [local SQLite tracking](https://mlflow.org/docs/latest/ml/tracking/tutorials/local-database).
No experiment server or account is required for tracking.

The optional Pixi model environment is CPU-only. Run these checks there.

```sh
pixi run -e model sanity
pixi run -e model train --smoke --model randlanet
pixi run -e model train --smoke --model pointnet2
```

Smoke outputs stay in `data/smoke/`. One batch checks execution only. No official
comparison is available until full training and evaluation. Never choose a model
or stopping point using either test set.
