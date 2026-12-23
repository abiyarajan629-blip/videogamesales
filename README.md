# Video Game Sales Prediction

A learning project by Abiya Rajan.

## Important note

The original dataset was lost, so this version uses a **300-row synthetic practice dataset**. It demonstrates the correct method; it does not describe real game sales.

## Target leakage fix

The target is `global_sales`. Regional columns (`na_sales`, `eu_sales`, `jp_sales`, `other_sales`) are excluded because they add up to global sales and would give the model part of the answer.

Safe features used: `platform`, `genre`, `publisher`, and `year`.

## Method

- 240 games for training
- 60 games for testing
- Simple explainable feature-effect model
- Test data checks the model on games it did not learn from

## Practice result

- Mean Absolute Error (MAE): 0.663 million copies
- R2: 0.141
- Simple average-guess MAE: 0.708 million copies

MAE means the prediction is wrong by about 0.663 million copies on average in this synthetic practice data.

## Files

- `practice_games.csv` - synthetic practice dataset
- `train_model.py` - starting model code
