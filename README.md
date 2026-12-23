# False News Detector

Paste an English news article. A small neural network says whether it is **written like** the real news or the fake news it learned from.

It checks writing style, not facts. Always check the source.

**Try it online:** https://imran-news-detector.streamlit.app/ (it may take a minute to wake up)

## Run it

```
pip install -r requirements.txt
streamlit run app.py
```

Open http://localhost:8501.

## How it works

1. The text is split into words. Links and the names of news sites are removed.
2. Each word becomes a number, and a CNN looks at 3, 4 and 5 words at a time for patterns.
3. The strongest patterns give one score from 0 (like the real news) to 100% (like the fake news). Between 20% and 80% the app says "Not sure".

**Why remove site names?** In this dataset, 21,266 real articles contain "(Reuters)" and only 16 fake ones do. A model that sees that word can score very well without reading the article. Removing site names gives a lower but fairer score.

## Results

Measured once, on articles that were not used for training:

| Text given | Articles | Accuracy | Fake news found | Real news wrongly flagged |
|---|---|---|---|---|
| Full article | 6,000 | 92.6% | 89.6% | 5.1% |
| Headline only | 5,512 | 76.3% | 87.4% | 32.1% |

These articles come from the same collection as the training articles, so real use will be worse. The collection is mostly US political news from about 2015 to 2018. It has not been tested on newer news or on news from India.

## Files

| File | What it does |
|---|---|
| `app.py` | The web page |
| `newscheck/text.py` | Cleans the text and turns words into numbers |
| `newscheck/model.py` | The CNN |
| `train.py` | Trains the CNN and measures it |

To train it again, download [WELFake_Dataset.csv](https://zenodo.org/records/4561253), then:

```
pip install -r requirements.txt -r requirements-train.txt
python train.py path/to/WELFake_Dataset.csv
```

Tests: `pytest`

## Credits

I first worked on this topic as a college project and presented a paper on it at RTACT 2024. This version was built in 2026 with help from Claude Code. Its results are separate from the results in that paper.

Data: WELFake by Verma, Agrawal and Prodan, [Zenodo](https://zenodo.org/records/4561253), CC BY 4.0.
