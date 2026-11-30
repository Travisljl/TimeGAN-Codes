# Time-conditioned GAN for environmental monitoring data

Python code for modelling changes in element concentrations between the October 2022 and June 2023 sampling campaigns. The workflow trains a time-conditioned GAN, evaluates its generated samples, and uses synthetic and observed sequences to train an LSTM with attention. The repository also contains the missing-data imputation framework. This release contains source code and run instructions only.

## Set up the environment

From the repository root, create a Python environment and install the packages imported by the scripts, including the Excel reader. The commands below use a POSIX shell.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install torch numpy pandas scipy scikit-learn matplotlib seaborn tqdm openpyxl
mkdir -p run
cd run
```

## Prepare the inputs

The scripts resolve input and output paths relative to the current working directory. Place the two observation workbooks in `run/` using these exact filenames.

| Sampling campaign | Filename expected by the scripts |
| --- | --- |
| October 2022 | `河流2210.xlsx` |
| June 2023 | `河流2306.xlsx` |

Use one sample per row in the first worksheet of each workbook. Both worksheets should have the same numeric concentration columns in the same order.

```text
Al  V  Cr  Mn  Fe  Co  Ni  Cu  Zn  As  Cd  Hg  Pb
```

## Train and evaluate the GAN

Run the following commands from `run/`. The first script trains for 2,000 epochs by default, saves `time_cond_gan_v2.pth`, and generates 300 samples at each of six pseudo-time points from 0 to 1. It uses CUDA when available and otherwise runs on CPU.

```sh
python "../codes&models/timegan_conditional_v2.py"
python "../codes&models/timegan_evaluation_v3.py"
```

The evaluator reads the two observation workbooks and the generated `时间条件GAN_生成数据_V2.csv`. It writes figures and tables to `evaluation_results_v3/`. To include the optional V1 comparison, provide `时间条件GAN_生成数据_优化版.csv` in the same working directory.

## Downstream analyses

With the two workbooks and the V2 CSV in `run/`, use the following commands to train the LSTM with attention or compare training strategies. Both scripts accept `--help` to list their options.

```sh
python "../codes&models/train_lstm_attention.py"
python "../codes&models/compare_training_strategies.py"
```

The comparison script uses random pairing for the observed endpoint samples. The Nemerow risk calculator defines its default reference concentrations in `codes&models/imputation_framework/risk_assessment/risk_calculator.py`. Check the reference values, units, and pairing against the intended analysis before interpreting the downstream risk scores.

The `codes&models/imputation_framework/` package contains the imputation methods, missingness masks, experiment classes, and evaluators. The GAN and LSTM entry points above can be run independently of the imputation experiments.
