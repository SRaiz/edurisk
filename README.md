# EduRisk

## Why I started EduRisk

Let's say a university has 1,000 students and can reach out to only 200 of them.
If I had to give the university a list of those 200 students, how would I decide
whom to include?

I wanted to see how much I could tell from the information available when a
student enrols. If I use their first semester grades, I would already have
to wait a semester before I could make that list. That's why I started with
seven admission details and kept the semester results out of the models.

## Research question

Can I identify at least 35% of the students who dropped out if I can only
select 20% of the students for outreach?

I chose these two percentages for the [project proposal](docs/project_proposal.md).
They are assumptions for this experiment. The dataset doesn't tell me how many
students the university could contact or what happened after any intervention.

## What I found

I had **132 places** for the 664 students in my test set. Of the 213 students
who dropped out, **86 were on my list**. That gave me **40.38% recall**.
I needed at least 75 cases to reach my target of 35%.

| Using the same 132 places | Dropout cases on the list | Recall@20% | Precision@20% |
| --- | ---: | ---: | ---: |
| Picking students at random, on average | 42.34 | 19.88% | 32.08% |
| Ranking students with the tuned Random Forest | 86 | 40.38% | 65.15% |

I found just over twice as many cases as I would expect by picking students at
random. I still missed 127. What stood out to me was that **I missed 43 of the
46 cases among students under 20**. I'd want to understand that difference
before anyone used this list to decide whom to contact.

[Run the API locally](#running-edurisk-locally) · [Try the examples](#trying-the-api) · [Read the final results](reports/metrics/12_final_test_results.json)

I saved two charts from Notebook 05 so I could compare the
[final outreach results](reports/figures/16_final_test_performance.png)
and see [which groups I missed](reports/figures/17_final_test_recall_by_group.png).

## Dataset

Predict Students' Dropout and Academic Success

- Source: UCI Machine Learning Repository
- Observations: 4,424
- Features: 36
- Licence: CC BY 4.0
- DOI: https://doi.org/10.24432/C5MC89

Realinho, V., Vieira Martins, M., Machado, J., & Baptista, L.
(2021). Predict Students' Dropout and Academic Success.
UCI Machine Learning Repository.

The original outcomes were Dropout, Enrolled and Graduate. I used 1 for
Dropout and 0 for the other two. A student who was still enrolled when the
data was recorded could drop out later.

## How I worked through the project

1. [Data understanding and EDA](notebooks/01_data_understanding_and_eda.ipynb).
   I went through the 36 features, checked which ones I could use at admission
   and looked at students who had the same admission details but different outcomes.
2. [Preprocessing and baselines](notebooks/02_preprocessing_and_baseline.ipynb).
   I checked what accuracy I could get by predicting the same outcome for everyone.
   I also calculated how many dropout cases I would expect to find by picking
   students at random.
3. [Model training and comparison](notebooks/03_model_training_and_comparison.ipynb).
   I compared Logistic Regression, Random Forest and XGBoost, checked for
   overfitting and tried different settings using five training folds.
   The comparison tables are in `reports/metrics/`.

4. [Error analysis and interpretability](notebooks/04_error_analysis_and_interpretability.ipynb).
   I compared the students the model classified as dropouts with the students
   who made the outreach list. I looked at whom I missed and shuffled one
   admission feature at a time to see how much it affected the ranking.
5. [Final model training and evaluation](notebooks/05_final_model_evaluation.ipynb).
   I kept the settings I chose in Notebook 03, trained on all 3,760 training
   and validation students, saved the pipeline and loaded it again. I checked
   that the predictions matched before evaluating it on the 664 test students.

### Why I chose the tuned Random Forest

With 132 places on the validation list, the tuned Random Forest identified
82 of 214 dropout cases. Tuned XGBoost identified 78. Their average recall
across five folds was close, at 35.71% and 35.61% respectively. The Random
Forest reached 35% in only two folds, so I wouldn't assume it will meet that
target every time. I've kept the [model comparison](reports/metrics/11_model_selection.csv)
so you can see how I made the decision.

### Why I reported two recall figures

On the test set, the model predicted dropout for 72 of the 213 students who
dropped out. That's **33.80% classification recall**. When I sorted everyone
by score and took the first 132 students, I found 86 cases instead. That's
where the **40.38% outreach recall** comes from.

| Test metric | Result |
| --- | ---: |
| Accuracy | 72.74% |
| Precision | 64.29% |
| Recall | 33.80% |
| F1 score | 44.31% |
| ROC-AUC | 0.7630 |
| Average precision | 60.36% |

I used the test set after choosing the model. Running Notebook 05 again repeats
that evaluation on the same students.

## Running EduRisk locally

I used Python 3.12.5 and [uv](https://docs.astral.sh/uv/). On macOS I also
needed the OpenMP runtime for XGBoost, which I installed with `brew install libomp`.

### First run after cloning

Run these commands from the repository root.

```bash
uv sync --locked
uv run python -m edurisk.data.splitting
uv run jupyter lab
```

The split command downloads the data from UCI if needed. On repeat runs it
checks the three saved CSVs against the raw data and current split settings.
If any file is missing or different, it stops without replacing the splits.
Check the raw data and settings first. If you intend to start a new experiment,
move the existing `data/processed/splits` folder aside before running the command again.

**Run Notebook 05 from top to bottom using the project environment before
starting the API.** The trained model and raw data stay out of Git. I've
included the [settings from Notebook 03](reports/metrics/11_provisional_selection.json),
so you can go straight to Notebook 05 once the splits exist. To follow the full
experiment, start with Notebook 01 and work through them in order.

Notebook 05 creates the two files the API loads at startup.

- `artifacts/models/dropout_pipeline.joblib` contains the preprocessing steps and the fitted Random Forest.
- `artifacts/models/model_metadata.json` records the features, training settings and outreach target.

Only load a Joblib file you trust. Loading one can execute code.

### Starting the API

Once both files exist, open a terminal in the repository root and run the following.

```bash
uv run uvicorn edurisk.api.main:app --reload
```

Open [Swagger UI](http://127.0.0.1:8000/docs) to try the endpoints.
If startup fails, check that both files exist and that they came from the
same training run. Restart the server after replacing either file.

## Trying the API

| Method | Path | What I use it for |
| --- | --- | --- |
| GET | [`/health`](http://127.0.0.1:8000/health) | Check that the pipeline and metadata are loaded. |
| GET | [`/model/info`](http://127.0.0.1:8000/model/info) | Check the model, seven features, training count and outreach settings. |
| POST | `/predict` | Get a predicted class and dropout score for one student. |
| POST | `/predict/batch` | Score up to 1,000 students and keep the original order. |
| POST | `/outreach` | Rank the submitted group and flag students for review. |

In Swagger UI, expand an endpoint, choose **Try it out**, paste the request
body and click **Execute**. I used made-up student IDs in the examples below.
I've rounded the scores to six decimal places.

### One student

This is the same admission profile I used at the end of Notebook 05. Send it
to `POST /predict`.

```json
{
  "application_mode": 1,
  "application_order": 1,
  "course": 9500,
  "attendance": 1,
  "previous_qualification": 1,
  "previous_qualification_grade": 135,
  "admission_grade": 130
}
```

The model predicted class 0 and gave this student a dropout score of about 12.29%.

```json
{
  "predicted_outcome": 0,
  "dropout_score": 0.122865
}
```

Use the [UCI codes](https://doi.org/10.24432/C5MC89) for application mode, course
and previous qualification. Swagger lists the accepted values under **Schemas**.
An unknown code returns HTTP 422 for the entire request. Application order runs from 0 to 9, attendance is 0 or 1,
and both grades are on the original 0 to 200 scale. I left the scaling
and encoding inside the [pipeline](src/edurisk/features/preprocessing.py).

### Comparing two students

Send this to `POST /predict/batch`. I added a unique `student_id` to each
record so I could match each score to the right student. The ID stays out
of the model's seven inputs.

```json
{
  "students": [
    {
      "student_id": "S001",
      "application_mode": 1,
      "application_order": 1,
      "course": 9500,
      "attendance": 1,
      "previous_qualification": 1,
      "previous_qualification_grade": 135,
      "admission_grade": 130
    },
    {
      "student_id": "S002",
      "application_mode": 17,
      "application_order": 2,
      "course": 9119,
      "attendance": 1,
      "previous_qualification": 1,
      "previous_qualification_grade": 140,
      "admission_grade": 135
    }
  ]
}
```

Both students received the same predicted class. Their scores were quite different.

```json
{
  "predictions": [
    {"student_id": "S001", "predicted_outcome": 0, "dropout_score": 0.122865},
    {"student_id": "S002", "predicted_outcome": 0, "dropout_score": 0.493328}
  ],
  "total_students": 2
}
```

### Who would I contact if I had one place?

Paste the same batch into `POST /outreach`. With the default capacity of 20%,
two students give me 0.4 places. I round down, so neither student is selected.

To try the same example with one place, add `"outreach_capacity": 0.5,` just
above the `"students"` line. This changes the capacity for this request only.

```json
{
  "total_students": 2,
  "outreach_capacity": 0.5,
  "available_slots": 1,
  "rankings": [
    {
      "student_id": "S002",
      "predicted_outcome": 0,
      "dropout_score": 0.493328,
      "risk_rank": 1,
      "selected_for_outreach": true
    },
    {
      "student_id": "S001",
      "predicted_outcome": 0,
      "dropout_score": 0.122865,
      "risk_rank": 2,
      "selected_for_outreach": false
    }
  ]
}
```

S002 comes first because I ranked both students by score. If I had only
looked at who was predicted to drop out, I wouldn't have picked either of them.

Each request ranks its own group of 1 to 1,000 students. Splitting a larger
group across requests gives you separate shortlists. For tied scores, I use
the same [seeded shuffle](src/edurisk/models/evaluation.py) as in the notebooks.

### If a request fails

- **422** means the request failed validation. Check the field shown in
  `detail`. A duplicate ID or one invalid grade rejects the whole batch.
- **503** means a resource the endpoint needs is unavailable. Check
  `/health` and the startup logs.

Use synthetic records for demos. Validation errors can include the submitted
values, including the whole batch.

## Running the checks

```bash
uv run pytest
uv run ruff check .
uv run ruff format --check .
```

## Responsible use

I built EduRisk to explore how a university might prioritise offers of support.
The results tell me who appeared on a simulated list. They can't tell me
whether outreach would have prevented anyone from dropping out.

The differences across age groups need further investigation. I wouldn't use
this model to decide who gets access to support, admission or scholarships.
The API is a local demonstration for review using example data.

## Licence

The source code is distributed under the MIT Licence.
The dataset is separately licensed under CC BY 4.0.
