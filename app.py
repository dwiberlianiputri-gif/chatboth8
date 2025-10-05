import streamlit as st
from tools import get_posts, analyze_sentiment_from_df, find_most_liked_post_from_df, create_sentiment_pie_chart
from transformers import pipeline

# --- Konfigurasi Halaman & Model Lokal ---
st.set_page_config(page_title="Social Sentinel Bot (Offline)", page_icon="📊")
st.title("📊 Social Sentinel Bot (Mode Darurat)")
st.caption("Chatbot ini berjalan 100% offline menggunakan model Analisis Sentimen lokal.")

# Inisialisasi model sentimen yang sudah ada di komputermu
# Pindahkan ini ke sini agar bisa dipakai langsung
sentiment_analyzer = pipeline(
    model="mdhugol/indonesia-bert-sentiment-classification",
    return_all_scores=False
)

st.info("Selamat datang! Chatbot ini akan menganalisis data postingan berdasarkan pertanyaanmu.")

# --- Manajemen Riwayat Chat ---
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if "chart" in message and message["chart"] is not None:
            st.pyplot(message["chart"])

# --- Logika Inti Chatbot Offline ---
if prompt := st.chat_input("Tanyakan sesuatu tentang 'Serum Kilau Pagi'..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        
        # 1. Analisis sentimen dari PERTANYAAN pengguna
        user_sentiment = sentiment_analyzer(prompt)[0]['label'].lower()

        # 2. Ambil semua data postingan
        keyword = "Serum Kilau Pagi" 
        relevant_posts_df = get_posts(keyword)
        
        if relevant_posts_df.empty:
            response_text = "Maaf, data postingan tidak ditemukan."
            chart_figure = None
        else:
            # 3. Lakukan analisis pada DATA
            sentiment_counts = analyze_sentiment_from_df(relevant_posts_df)
            top_post_str = find_most_liked_post_from_df(relevant_posts_df)
            chart_figure = create_sentiment_pie_chart(sentiment_counts)
            
            # 4. Berikan jawaban berdasarkan sentimen PERTANYAAN pengguna
            if user_sentiment == 'negative':
                response_text = (
                    "Saya mendeteksi Anda menanyakan hal negatif. Berikut adalah analisis keluhan dari data:\n"
                    f"- Ditemukan {sentiment_counts.get('Negatif', 0)} komentar negatif.\n"
                    f"- Postingan terpopuler yang relevan adalah: \n{top_post_str}"
                )
            elif user_sentiment == 'positive':
                response_text = (
                    "Tentu, Anda terdengar positif! Berikut adalah ringkasan sentimen positif dari data:\n"
                    f"- Ditemukan {sentiment_counts.get('Positif', 0)} komentar positif.\n"
                    f"- Berikut adalah pie chart keseluruhan sentimen:"
                )
            else: # Neutral
                response_text = (
                    "Baik, saya akan analisis data secara keseluruhan.\n"
                    f"- Total {len(relevant_posts_df)} postingan dianalisis.\n"
                    f"- Positif: {sentiment_counts.get('Positif', 0)}, Negatif: {sentiment_counts.get('Negatif', 0)}, Netral: {sentiment_counts.get('Netral', 0)}.\n"
                    f"- Postingan terpopuler: \n{top_post_str}"
                )

        message_placeholder.markdown(response_text)
        if chart_figure:
            st.pyplot(chart_figure)

    st.session_state.messages.append({
        "role": "assistant", 
        "content": response_text,
        "chart": chart_figure
    })