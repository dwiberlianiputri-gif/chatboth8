import pandas as pd
from transformers import pipeline
import matplotlib.pyplot as plt

sentiment_analyzer = pipeline(
    model="mdhugol/indonesia-bert-sentiment-classification",
    return_all_scores=False
)

def get_posts(keyword: str) -> pd.DataFrame:
    try:
        df = pd.read_csv("data_postingan.csv", sep=';')
        results = df[df['isi_postingan'].str.contains(keyword, case=False, na=False)]
        if results.empty:
            return pd.DataFrame()
        return results
    except FileNotFoundError:
        return pd.DataFrame()

def analyze_sentiment_from_df(posts_df: pd.DataFrame) -> dict:
    if posts_df.empty:
        return {}
    sentiments = []
    for post in posts_df['isi_postingan']:
        result = sentiment_analyzer(post)[0]['label']
        if result.lower() == 'positive':
            sentiments.append('POS')
        elif result.lower() == 'negative':
            sentiments.append('NEG')
        else:
            sentiments.append('NEU')
    sentiment_counts = {
        "Positif": sentiments.count('POS'),
        "Negatif": sentiments.count('NEG'),
        "Netral": sentiments.count('NEU')
    }
    return sentiment_counts

def find_most_liked_post_from_df(posts_df: pd.DataFrame) -> str:
    if posts_df.empty:
        return "Tidak ada postingan yang ditemukan."
    top_post = posts_df.loc[posts_df['jumlah_like'].idxmax()]
    return (
        f"Postingan terpopuler adalah dari @{top_post['username']} dengan {top_post['jumlah_like']} likes:\n"
        f"'{top_post['isi_postingan']}'"
    )

def create_sentiment_pie_chart(sentiment_counts: dict):
    if not sentiment_counts or sum(sentiment_counts.values()) == 0:
        return None
    labels = sentiment_counts.keys()
    sizes = sentiment_counts.values()
    fig, ax = plt.subplots()
    ax.pie(sizes, labels=labels, autopct='%1.1f%%', startangle=90, colors=['#4CAF50', '#F44336', '#FFC107'])
    ax.axis('equal')
    return fig