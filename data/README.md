# Competition data

Download the Santander Value Prediction Challenge files from Kaggle and place the extracted CSV files in this directory:

```bash
kaggle competitions download -c santander-value-prediction-challenge
unzip santander-value-prediction-challenge.zip -d data
```

Expected files:

- `train.csv`
- `test.csv`
- `sample_submission.csv`

Expected SHA-256 checksums for the files used by the committed notebook run are recorded in `reports/reproducibility.json`.

The CSV files are not tracked because `test.csv` is close to 1 GB.
