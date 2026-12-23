# Career decision assistant

Helps a student choose between employers. Paste a resume, say how much pay, growth, work-life
balance, culture and skill match matter, and get ranked companies with quotes from reviews
that explain each result.

**All companies, reviews and students are synthetic.** The results below show that the pipeline
works on this data. They do not show how it would perform on real reviews. Any match with a real
company name is a coincidence.

## Run it

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements-dev.txt
python -m app.build
uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000. API docs are at `/docs`.

```bash
python -m pytest -q
python -m app.evaluate
```

With Docker: `docker build -t career-assistant . && docker run -p 8000:8000 career-assistant`

To put it online with Render, create a new Blueprint from this repository. `render.yaml` holds the
settings.

![Screenshot of the app](screenshot.png)

## How it works

1. `generate.py` creates fictional companies, reviews and students from phrases in
   `phrases.py`. `extra_phrases.py` holds more training sentences.
2. `review_model.py` splits reviews into sentences and predicts an aspect (pay, growth, balance,
   culture) and a sentiment for each, using TF-IDF and logistic regression.
3. `db.py` stores everything in SQLite. A SQL view turns sentences into smoothed company scores.
4. `recommend.py` finds skills in the resume and ranks companies by a weighted average.
5. `main.py` serves the API and the page (`static/index.html`). Labelling happens in `build.py`,
   so requests are fast.

## Results

Run `python -m app.evaluate` to reproduce these.

F1 runs from 0 to 1. Guessing gives about 0.25 for aspect (4 choices) and 0.50 for sentiment.

| Review model (macro F1) | Aspect | Sentiment |
|---|---|---|
| Demo review phrases, keyword rules | 0.86 | 0.85 |
| Demo review phrases, TF-IDF (used) | 0.88 | 0.90 |
| Demo review phrases, word vectors | 0.82 | 0.67 |
| Demo review phrases, both | 0.87 | 0.87 |
| Unseen phrases (cross-validation), TF-IDF | 0.28 | 0.66 |
| Unseen phrases (cross-validation), word vectors | 0.43 | 0.67 |
| Unseen phrases (cross-validation), both | 0.35 | 0.73 |
| Challenge set (24 sentences), keyword rules | 0.25 | 0.44 |
| Challenge set (24 sentences), TF-IDF | 0.56 | 0.50 |
| Challenge set (24 sentences), word vectors | 0.50 | 0.41 |
| Challenge set (24 sentences), both | 0.59 | 0.54 |

NDCG@5 measures how well the top 5 matches the truly best 5 of 480 companies. 1.0 is perfect.

| Recommender | NDCG@5 |
|---|---|
| Random | 0.01 |
| Average star rating | 0.06 |
| Skill match + stars | 0.19 |
| This app with keyword rules | 0.30 |
| This app with TF-IDF (used) | 0.35 |
| This app with word vectors | 0.22 |
| This app with both | 0.37 |

## What the results mean

- **More varied training text helped with topics.** Adding 96 varied sentences raised the TF-IDF
  aspect score on the challenge set from 0.24 to 0.56. Those sentences were written after the
  challenge set existed, so treat the gain as a hint. A set labelled by someone else is needed.
- **Sentiment on unfamiliar wording is still no better than guessing** on the challenge set.
- **TF-IDF is the default** because it scores close to the best version (0.35 against 0.37 for
  both feature sets together) and doesn't need a large word-vector file to deploy. The demo reviews
  share many words with the training phrases, which flatters it, so 0.35 is optimistic.
- **Scores depend on the number of companies.** With 120 companies this version scored 0.56 and
  skill match + stars scored 0.45. Finding the best 5 of 480 is harder for every method.
- **Some quotes are still mislabelled.** The page shows the quotes the model is most confident
  about. In one check across all 480 companies, 84 of 1,697 quotes were wrong.
- **How data is split matters.** A random split gives 0.91 for aspect because copies of a phrase
  land in both training and test. Near-mirror phrases ("above/below average") also have to stay
  together, or the model learns the opposite label from the twin.
- **The recommender test is partly circular.** The simulated "true best" companies use the same
  weighted formula as the app, so it tests recovery of hidden scores from noisy reviews. It does
  not test whether people would be happy with the advice.

## Next steps

1. Label a few hundred real sentences, from a dataset whose licence allows it.
2. Compare an LLM classifier on the same challenge set, including cost and speed.
3. Ask 5 to 10 students to use it and record whether the explanations changed their choice.