# Financial Inclusion in Uganda

DSC8203 Data Science Lifecycle examination project ? MSc Data Science, Year 1 ? B38630 and B38626

We use the World Bank?s 2024 Global Findex survey to study which adults in Uganda are financially excluded. In this project, exclusion means having neither a financial institution account nor a mobile money account. The analysis is intended to help the Bank of Uganda, the Ministry of Finance, Planning and Economic Development, and payment providers plan outreach.

## Project workflow

1. **Data preparation and exploration.** Pool survey records from Uganda, Kenya, Tanzania, the Democratic Republic of the Congo, and Ethiopia. Clean and explore 5,001 responses, including 1,000 from Uganda.
2. **Statistical modelling.** Compare a baseline with binary logistic regression, check calibration and influence, and examine how the results change under different modelling assumptions.
3. **Machine learning.** Compare regularised logistic regression, random forest, gradient boosting, and a multilayer perceptron. Evaluate the statistical and ML models on the same held-out records.
4. **NLP and decision support.** Use TF-IDF and K-means on 680 Ugandan articles and headlines. Compare news themes with Findex survey barriers, then use the recommended model in a Streamlit prototype.

The recommended model is **M2b logistic regression**. On the 200-person Uganda hold-out set, it recorded a ROC-AUC of **0.7886** and a Brier score of **0.1296**. The **0.38** screening cutoff was chosen using training folds. It helps flag people for possible outreach.

## Data sources

- [World Bank Global Findex 2025, 2024 survey wave](https://microdata.worldbank.org/catalog/7860). The project?s collection script retrieved the structured data on **6 December 2026**. Use the catalogue?s citation and access conditions.
- The Independent Uganda and The Observer Uganda supplied 480 articles, and Google News RSS supplied 200 headlines. The corpus was collected on **6 December 2026**. Access and redistribution permissions must be checked before sharing the full article text.

The public repository contains code and an aggregate NLP summary. The full CSV inputs and trained model bundles are supplied separately where sharing is permitted. The notebook in this repository is a source copy with saved outputs cleared.

## Setup

Use Python **3.14** and the package versions in `requirements.txt`. The original notebook metadata records Python 3.14.8. The analysis uses random seed **42**. Run commands from the repository root.

```sh
python -m venv .venv
# Activate .venv, then:
python -m pip install -r requirements.txt
python -m nltk.downloader wordnet omw-1.4
```

1. Place the authorised `B38630_B38626_raw.csv` and `B38630_B38626_text.csv` in the repository root and the matching `collection_metadata.json` under `Supporting files/`. The notebook verifies the input checksums. The collection scripts are in `Supporting files/`. Recollecting the news may produce a different snapshot.
2. Run `Financial_Inclusion_workbook1.ipynb` from top to bottom in a working copy. The notebook writes the cleaned CSV and model artifacts.
3. For the prototype, place the trusted `B38630_B38626_recommended_model.pkl` beside `app.py` and run:

```sh
python -m streamlit run app.py
```

The notebook contains the preprocessing, training, evaluation and NLP workflow. The examination report, slides, and executed submission copy are separate deliverables.
