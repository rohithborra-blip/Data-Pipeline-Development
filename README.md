# Data-Pipeline-Development

This repository contains an example ETL pipeline implemented in Python with `pandas` and `scikit-learn`.

## Included deliverable

- `etl_pipeline.py` - automated ETL pipeline for loading, preprocessing, transforming, and saving tabular data.

## Usage

1. Install dependencies:

```bash
pip install pandas scikit-learn
```

2. Run the pipeline with a CSV input file:

```bash
python etl_pipeline.py --input path/to/data.csv --output-dir output
```

3. Or run the pipeline without an input file to generate sample data:

```bash
python etl_pipeline.py --output-dir output
```

4. The processed data files will be saved to the `output/` directory:

- `train_data.csv`
- `test_data.csv`
