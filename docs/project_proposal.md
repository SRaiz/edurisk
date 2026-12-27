# EduRisk - Student Dropout Prediction

## 1. What am I trying to solve?

Every year, students enrol in universities, but some of them end up
dropping out due to various academic, financial or personal reasons.

What I want to explore through this project is whether we can
identify students who are at risk of dropping out early enough
so that universities can reach out to them and provide additional
academic support.

This is the question I keep coming back to.

**Given the information available about a student at the time of
enrolment, can we predict whether the student is likely to drop
out, and can this prediction help universities prioritise students
who may need additional support?**

## 2. Why did I choose this problem?

One thing I found interesting about this problem is that predicting
whether a student will drop out becomes relatively easier when we
have access to their semester grades and academic performance.

But what if we want to identify these students even before they
start attending classes?

I want to understand how much we can actually predict using just
the information available at the time of admission.

I also want to approach this problem from a practical perspective.
For example, if a university has 1,000 students and can provide
additional support to only 200 students, how effectively can a
machine learning model help identify those 200 students?

## 3. Dataset

I will be using the Predict Students' Dropout and Academic Success
dataset from the UCI Machine Learning Repository.

The dataset contains information about students enrolled in
different undergraduate programmes at a higher education
institution in Portugal.

- Number of records: 4,424
- Number of features: 36
- Licence: CC BY 4.0
- Source: https://doi.org/10.24432/C5MC89

The dataset includes academic, demographic and socioeconomic
information, along with student performance in the first and
second semesters.

## 4. How am I going to approach this problem?

When I looked at the original Target column, I came across three possible outcomes.

- Dropout
- Enrolled
- Graduate

Since my main objective is to identify students who drop out,
I will approach this as a binary classification problem.

| Original Target | New Target |
|-----------------|------------|
| Dropout         | 1          |
| Enrolled        | 0          |
| Graduate        | 0          |

One limitation of this approach is that students who are still
enrolled may drop out in the future. My prediction will therefore
be limited to their recorded status at the end of the normal
duration of their programme.

## 5. How will I avoid data leakage?

Since I want to make predictions at the time of enrolment, I
cannot use information that becomes available after a student
has started their programme.

For example, using first or second semester grades might improve
the model's performance, but I would not have access to those
grades at the time of making the prediction.

I will go through the dataset documentation and identify which
features can realistically be used at admission.

I will also ensure that preprocessing steps such as scaling,
encoding and imputation are fitted only on the training data.

## 6. Training and Validation Strategy

I'll keep three separate groups of students so I can compare models and still have a group left for the final evaluation.

| Dataset    | Percentage |
|------------|------------|
| Training   | 70%        |
| Validation | 15%        |
| Testing    | 15%        |

I will use a stratified split to maintain a similar distribution
of dropout and non-dropout cases across all three sets, assuming
there is no reliable information available to split students
chronologically.

My original plan was to use the validation set for both model
comparison and tuning.

**Update after Notebook 03** — I ended up tuning the models using
five folds within the training set. I then used the validation set
to compare the original and tuned versions on the same students.

I will keep the test set untouched until I have finalised my
model and completed all the experiments.

## 7. Models I plan to implement

I will start with a baseline model that predicts the majority
class for every student.

Once I have established the baseline, I will implement and
compare the following models:

1. Logistic Regression
2. Random Forest
3. XGBoost

I want to see whether using more complex models actually provides
a meaningful improvement over a simpler model like Logistic
Regression.

All the models will be evaluated using the same data splits
and evaluation metrics.

## 8. How will I measure success?

I don't think accuracy alone would be a good metric for this
problem.

For example, if 70% of students don't drop out, a model that
predicts that nobody will drop out would still achieve 70%
accuracy without identifying a single dropout case.

For this project, I will assume that the university has the
resources to reach out to 20% of its students.

I want to see how many actual dropout cases my model can
identify within the top 20% of students ranked by predicted risk.

I'll use Recall@20% as my main metric. Going back to my example
of 1,000 students, let's say 300 of them dropped out. If 105 of
those students were on my list of 200, I would have identified
105 out of 300 dropout cases. That gives me 35% recall.

I can also look at it from the university's side. Of the 200
students they contacted, 105 dropped out. That's 52.5% precision
for the same list.

If we select 20% of students randomly, we would expect to
identify around 20% of the dropout cases on average.

I will consider the model potentially useful if it can identify
at least 35% of the dropout cases within the same 20% capacity.

These percentages are assumptions I am making for the purpose
of this project.

I'll also look at the following measures and the confusion matrix.

- Accuracy
- Precision
- Recall
- F1-score
- Average Precision
- Precision@20%
- Confusion Matrix

## 9. Error Analysis

Once I have evaluated the models, I want to look at individual
predictions where the model went wrong.

For example, a student could be just outside my list even though
their score is very close to that of the last student I picked.
I want to separate these cases from the ones where the model
gave a very low score to a student who actually dropped out.

- Are there any common characteristics among students whose
  dropout risk the model failed to identify?
- Are there cases where the model was highly confident but
  still made an incorrect prediction?
- Does the model perform differently across age groups,
  genders or courses?
- Which features have the most influence on the predictions?

## 10. Limitations

These are the limitations I'll need to keep in mind when I interpret the results.

- The dataset comes from a single institution in Portugal, so
  the results may not generalise to other universities or
  countries.
- There could be personal, financial or social factors behind
  a student dropping out that are not captured in the dataset.
- Students who are currently enrolled may eventually drop out.
- Predicting dropout risk does not necessarily mean that we
  know the reason behind a student dropping out.
- The model cannot establish whether providing additional
  support would actually prevent a student from dropping out.

## 11. What I plan to build

Apart from training and evaluating the models, I also want to
use this project as an opportunity to implement some of the
software engineering concepts that I have learnt throughout
the course.

These are the parts I plan to work on as the project progresses.

- A reproducible machine learning pipeline.
- Data validation using Pydantic.
- Model explainability and error analysis.
- A REST API using FastAPI.
- An MCP server using FastMCP, allowing AI assistants to
  interact with the trained model.
- Automated tests using Pytest.
- Continuous integration using GitHub Actions.
- A documented GitHub repository and a final project report.

### What I completed for this submission

I trained and compared three models, checked which students I missed and
saved the final pipeline. I also built a FastAPI application so that I could
try out a single admission profile or prepare an outreach list for a group.

I wrote tests for data ingestion, validation and parts of the modelling
pipeline. I have left the FastMCP server, GitHub Actions and further test
coverage for a later version.

## 12. Expected Outcome

By the end of this project, I want to understand whether the
information available at the time of enrolment is sufficient
to make a useful prediction about student dropout risk.

Even if the models do not meet the success criteria I have
defined, I would like to understand why that is the case,
where the models are failing and what additional information
could potentially improve the predictions.

The intended purpose of this project is to help students
receive additional support. It should never be used to deny
admission, scholarships or educational opportunities.