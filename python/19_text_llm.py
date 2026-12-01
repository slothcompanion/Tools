# %% Clean text and find the most common terms
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

tk = pd.read_csv("data/tickets.csv")
# Add domain filler words to the stop list; they otherwise form their own "topic"
filler = ["thanks", "help", "urgent", "reply", "waiting", "still"]
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

cv = CountVectorizer(stop_words=list(ENGLISH_STOP_WORDS.union(filler)))
counts = cv.fit_transform(tk["text"])
top = pd.Series(counts.sum(axis=0).A1, index=cv.get_feature_names_out()).nlargest(10)
print(top)

# %% Topic model (LDA): discover themes without labels
lda = LatentDirichletAllocation(n_components=4, random_state=2026).fit(counts)
terms = cv.get_feature_names_out()
for k, comp in enumerate(lda.components_):
    print(f"Topic {k}:", ", ".join(terms[comp.argsort()[-6:][::-1]]))

# %% Supervised classifier: TF-IDF + logistic regression
tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2)
Xt = tfidf.fit_transform(tk["text"])
acc = cross_val_score(LogisticRegression(max_iter=1000), Xt, tk["category"], cv=5)
print(f"5-fold accuracy: {acc.mean():.3f}  (synthetic tickets are easy; expect less)")

# %% LLM classification with structured output (needs an API key; not run here)
LLM_EXAMPLE = """
import anthropic, json
client = anthropic.Anthropic()            # reads ANTHROPIC_API_KEY
prompt = ("Classify this support ticket as billing, access, performance or "
          "feature. Reply with JSON: {\\"category\\": ..., \\"urgent\\": true/false}.")
def classify(text):
    msg = client.messages.create(model="claude-sonnet-5-5", max_tokens=100,
        messages=[{"role": "user", "content": f"{prompt}\\n\\nTicket: {text}"}])
    return json.loads(msg.content[0].text)
sample = tk.sample(50, random_state=1)
sample["llm"] = sample["text"].map(lambda t: classify(t)["category"])
print((sample["llm"] == sample["category"]).mean())   # always check against labels
"""
print("LLM step skipped; see LLM_EXAMPLE. Validate on labeled data before use.")
