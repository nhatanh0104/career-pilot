# Churn Prediction Model at Brightbasket

## Problem and Data

The retention team at Brightbasket sent the same win-back discount to every customer who had not ordered for 30 days. Most of those customers would have come back anyway, so the discount mostly cost margin. The goal was to rank active customers by their risk of lapsing in the next 28 days, so offers could go to the people where they would change the outcome.

I defined churn as no order in the 28 days after a snapshot date and built training snapshots every week over 18 months, which gave about 2.4 million customer-week rows. Features came from the order history in BigQuery: recency, frequency and basket value over several windows, the share of orders with substitutions or missing items, delivery delays, support contacts, and whether the customer used a promo code on their first order. I wrote the feature queries as dbt models so the same logic fed both training and the weekly scoring job, which avoided the usual mismatch between notebook features and production features.

The trickiest part was leakage. An early version used the number of support contacts in the snapshot week, which partly happened after the cut-off and made the model look much better than it was. I fixed this by computing every feature strictly from events before the snapshot timestamp and adding a test in dbt that fails if any feature table contains events after it.

## Modeling and Evaluation

I compared logistic regression with scikit-learn's histogram gradient boosting. Validation used a time-based split: train on the first 14 months, tune on the next 2, and report on the last 2, so the evaluation matched how the model would be used. Gradient boosting reached 0.81 ROC AUC against 0.74 for logistic regression, and its calibration was good enough after isotonic calibration that the predicted probabilities could be shown to the retention team as risk bands.

Offline metrics were not the real question, so we ran a holdout test. For four weeks, half of the high-risk customers received the offer and half did not. Targeting by model score cut the number of discounts sent by 45% while keeping about the same number of customers retained, which the finance team valued at roughly 30,000 euros per month in saved margin.

## Running It

Scores are produced weekly. An Airflow DAG refreshes the dbt feature models, runs a Python scoring step that loads the pickled model, and writes scores back to BigQuery, where the CRM tool picks them up. I added checks for missing or late input data and a simple drift report comparing feature distributions to the training period. Retraining is still manual every quarter; automating it and moving the model out of a pickle file into a proper model registry are the next steps I would like to learn on a team with ML engineers.
