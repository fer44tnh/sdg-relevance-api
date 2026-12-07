"""Experiment tracking and model versioning with MLflow.

    tracking.py   reads the result files in results/ and logs one MLflow run per experiment run
    registry.py   registers the /predict model, moves the 'production' alias, loads by alias

MLflow is optional: install it with `pip install -r requirements-mlops.txt`. The API and the rest of the
repo work without it.
"""
