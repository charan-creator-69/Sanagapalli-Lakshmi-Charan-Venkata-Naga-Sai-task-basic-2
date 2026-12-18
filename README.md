# Fake News Detection using TF-IDF and Logistic Regression

A beginner-friendly NLP project for binary classification of news articles using Python, Pandas and Scikit-learn. It includes data cleaning, exploratory data analysis, a train/test split, TF-IDF vectorization, a linear classifier, evaluation and visualizations.

## Dataset

Real benchmark: [ISOT Fake News Dataset, University of Victoria](https://onlineacademiccommunity.uvic.ca/isot/2022/11/27/fake-news-detection-datasets/). The dataset contains articles assigned to fake and truthful categories. It is not representative of every publisher, topic or time period.

The official ZIP could not be downloaded in the project creation environment. The included `data/demo_news.csv` contains 60 fictional examples, one duplicate and one missing body, generated solely to demonstrate the pipeline. It is NOT a collection of genuine published news or verified false articles. No real-data performance is claimed.

## Setup and execution

From the project directory:

```bash
python -m pip install -r requirements.txt
python download_data.py
jupyter notebook
```

If the download fails, obtain the archive from the official source above and extract `Fake.csv` and `True.csv` into `data/`. Open `fake_news_detection.ipynb`, choose Restart Kernel and Run All Cells, then save. Confirm the notebook displays `Dataset mode: isot` before submitting. For a smoke test without downloading, run with only the demo CSV present.

## Method

1. Combine the labeled datasets and examine missing values.
2. Normalize text, remove URLs and common Reuters source markers, discard missing or empty bodies, conflicting duplicate labels and exact duplicate texts. Analyze word-count distributions without arbitrarily deleting long articles.
3. Make a stratified 80/20 train/test split.
4. Fit TF-IDF on training text only, using unigrams and bigrams.
5. Train Logistic Regression and compare it to a majority-class baseline.
6. Evaluate accuracy, precision, recall, F1 and confusion matrix on held-out data.
7. Interpret feature weights and generate example predictions.

## Results and insights

**Demo smoke test only:** 62 raw rows, 60 after cleaning, 48 train and 12 test. Accuracy 100%, macro F1 1.00, baseline accuracy 50%. The examples are deliberately simple and stylistically distinct, so these results are not evidence of real-world accuracy.

**ISOT benchmark results:** Not yet run. After downloading the real data, replace this paragraph with the metrics generated in `outputs/isot/metrics.json` and discuss the confusion matrix, class-level errors and model limitations using `outputs/isot/insights.txt`. Keep the demo results clearly labeled or remove them from the final submission.

## Outputs

Each run writes to `outputs/demo/` or `outputs/isot/` depending on the selected data.

- `01_class_distribution.png`: class counts
- `02_word_count_distribution.png`: text length distribution
- `03_confusion_matrix.png`: test predictions versus labels
- `04_class_metrics.png`: precision, recall, F1
- `05_baseline_comparison.png`: comparison with majority classifier
- `06_feature_weights.png`: model coefficients
- `metrics.json`, `classification_report.csv`, `cleaning_report.json`, `word_count_summary.csv`, `feature_weights.csv`, `insights.txt`
- `model.joblib`: trained pipeline (generated locally, excluded from Git)

## Limitations

The model learns correlations in wording and publisher style, not the truth of a claim. Removing source markers and exact duplicates reduces but does not eliminate leakage or near-duplicate risks. Random held-out testing does not establish generalization across publishers or time. Verify claims using independent evidence. Do not use this model as an authoritative fact-checking system.

## GitHub submission

Create a public repository named `fake-news-detection`. Run the following from the project folder, replacing YOUR_USERNAME with your GitHub username:

```bash
git init
git add .
git commit -m "Fake news detection using TF-IDF and logistic regression"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/fake-news-detection.git
git push -u origin main
```

The raw benchmark CSVs and serialized model are excluded from Git by default. Keep the notebook, downloader, requirements, source attribution, charts, evaluation reports and README. Check the public repository link before submitting it. No GitHub upload has been performed here.

## References

- [ISOT official dataset](https://onlineacademiccommunity.uvic.ca/isot/2022/11/27/fake-news-detection-datasets/)
- [Scikit-learn TF-IDF](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html)
- [Logistic Regression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html)
- [Classification metrics](https://scikit-learn.org/stable/modules/model_evaluation.html)
