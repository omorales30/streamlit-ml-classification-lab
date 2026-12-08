# Interactive ML Classification Lab

Compare logistic regression, SVM, random forest and gradient boosting on synthetic binary data or numeric CSV files. Inspect training-only cross-validation, held-out metrics, ROC and precision-recall curves.

**Educational prototype. Not deployed.**

![Actual local demonstration with synthetic data](assets/demo.png)

## Architecture and learning

Streamlit provides the interface and session state, `src/` contains validation and application logic, and `tests/` contains unit and AppTest checks. See [the educational guide](docs/LEARNING.md) for the model or provider flow, limitations and an exercise.

## Local setup

Use Python 3.12 in a new virtual environment. Install `python -m pip install -r requirements-dev.txt` and run `python -m streamlit run app.py` from this folder. Run `python -m pytest -q tests` for checks. Direct versions are pinned; the Windows/Python 3.12 transitive snapshot lacks hashes and the clean Linux installation was verified. Do not treat it as a cross-platform lock.

## Example

Select Synthetic demo → choose seed and folds → Train and compare → inspect ROC and precision-recall curves.

## Privacy and limitations

The app runs locally without service credentials. Use only synthetic or authorized data. Session data is not intended for confidential information; related or near-duplicate observations can lead to optimistic scores.

## Validation and provenance

Local Windows/Python 3.12 results on 8 December 2026: 18 passed; core 95%, complete code 90%. Coverage is statement coverage; full-code coverage includes `app.py` and `src`. A separate clean Linux/Python 3.12 installation also passed 18 tests with 90% app and source coverage; GitHub Actions was not run. New code and synthetic examples were developed for this portfolio in December 2026. The owner confirmed rights to the original code and synthetic screenshots; dependencies keep their own licenses.

## Roadmap

Improve accessibility and translations.

Omar Morales — Paraguay.

Third-party dependency inventory / Inventario de dependencias: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
