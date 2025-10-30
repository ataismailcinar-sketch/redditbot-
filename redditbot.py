import praw
import json
import time
import random
import numpy as np
import threading
import requests
from datetime import datetime, timedelta
from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from transformers import pipeline

# Reddit API bilgileri
client_id = 'h6NBilyVZuCxT657Wa2LBA'
client_secret = 'mhVEkqoZW5toFgAO9TGNiN6BUFUQ6g'
username = 'Tassakbot'
password = 'UxUataUxU5017.'
user_agent = 'personal use script: example bot by /u/Tassakbot'
subreddit_name = "KGBTR"



# Makine öğrenmesi modeli ve vektörleştirme pipeline'ı
custom_stop_words = list(ENGLISH_STOP_WORDS) + ["ve", "bir", "bu", "çok", "olarak"]  
vectorizer = CountVectorizer(stop_words=custom_stop_words)
model = make_pipeline(vectorizer, MultinomialNB())

# Transformer modeli başlatma (Hugging Face)
generator = pipeline('text-generation', model='gpt2')

# Global değişken olarak trendleri saklayacağız
trending_topics = set()

# data.json dosyasından verileri yükle
def load_dialog_data(filename="data.json"):
    try:
        with open(filename, 'r', encoding="utf-8") as f:
            data = json.load(f)
            return data["dialogs"]
    except FileNotFoundError:
        return []

# Eğitim için veri setini yükleyin ve modeli eğitin
def train_model(dialogs):
    texts = [dialog["user_input"] for dialog in dialogs]
    labels = [dialog["bot_response"] for dialog in dialogs]
    model.fit(texts, labels)

# Pushshift API kullanarak son 1 haftanın yorumlarını çekme
def fetch_last_week_comments(subreddit_name, size=100, retries=3):
    url = "https://api.pushshift.io/reddit/comment/search/"
    one_week_ago = int((datetime.utcnow() - timedelta(weeks=1)).timestamp())
    params = {
        "subreddit": subreddit_name,
        "after": one_week_ago,
        "size": size,
        "sort": "asc"
    }
    for attempt in range(retries):
        try:
            response = requests.get(url, params=params, timeout=10)
            response.raise_for_status()
            return response.json().get('data', [])
        except requests.exceptions.RequestException as e:
            print(f"İstek denemesi {attempt + 1} hatası: {e}")
            time.sleep(2)  # 2 saniye bekleyip tekrar deneyin
    print("Pushshift API'ye erişimde sürekli hata oluştu.")
    return []

# Son 1 haftanın yorumlarını data.json dosyasına ekleme
def update_data_with_last_week(subreddit_name="KGBTR"):
    comments = fetch_last_week_comments(subreddit_name)
    if not comments:
        print("Yeni yorum bulunamadı.")
        return

    new_dialogs = []
    for comment in comments:
        user_input = comment.get('body', '').strip()
        if len(user_input) > 10 and not user_input.startswith('u/') and not user_input.startswith('/u/'):
            bot_response = "Bu konuda daha fazla bilgiye ihtiyacım var veya bu konuyla ilgili bir yanıt veremiyorum."
            new_dialogs.append({
                "user_input": user_input,
                "bot_response": bot_response
            })

    if new_dialogs:
        try:
            with open("data.json", 'r', encoding="utf-8") as f:
                data = json.load(f)
        except FileNotFoundError:
            data = {"dialogs": []}

        data["dialogs"].extend(new_dialogs)

        with open("data.json", 'w', encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=4)
        print(f"{len(new_dialogs)} yeni diyalog eklendi.")
    else:
        print("Eklemek için yeterli yeni diyalog bulunamadı.")

# Trendleri çekmek için fonksiyon
def fetch_trending_topics(limit=10):
    trending_topics = set()
    subreddit = reddit.subreddit('all')
    for submission in subreddit.hot(limit=limit):
        trending_topics.add(submission.title.lower())
    return trending_topics

# Trendleri güncellemek için planlayıcı
def update_trending_topics(interval=3600):
    global trending_topics
    while True:
        trending_topics = fetch_trending_topics()
        print(f"Güncellenen trendler: {trending_topics}")
        time.sleep(interval)  # Belirli aralıklarla güncelle

# Kullanıcıdan gelen mesaja uygun cevabı bul (Transformer modeli kullanarak)
def get_response(user_input):
    user_input_lower = user_input.lower()
    for topic in trending_topics:
        if topic in user_input_lower:
            return f"Görünüşe göre '{topic}' şu anda trendde! Bu konuda düşündüklerim şunlar: ..."
    try:
        responses = generator(user_input, max_length=150, num_return_sequences=1)
        bot_response = responses[0]['generated_text'].strip()
        return bot_response
    except Exception as e:
        print(f"Transformer modeli hatası: {e}")
        prediction = model.predict([user_input])
        return prediction[0]

# Yorumları ve cevapları kaydetme
def save_dialog_data(user_input, bot_response, filename="data.json"):
    try:
        with open(filename, 'r', encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        data = {"dialogs": []}

    data["dialogs"].append({"user_input": user_input, "bot_response": bot_response})

    with open(filename, 'w', encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=4)

# Yeni verilerle model güncelleme
def update_model(new_dialogs):
    texts = [dialog["user_input"] for dialog in new_dialogs]
    labels = [dialog["bot_response"] for dialog in new_dialogs]
    model.fit(texts, labels)

# Başkalarının başkalarına verdiği cevapları öğrenmek için yorumların cevaplarını çekme
def fetch_comments_and_replies(subreddit_name="KGBTR", limit=100):
    subreddit = reddit.subreddit(subreddit_name)
    comments = []
    for comment in subreddit.comments(limit=limit):
        if comment.body and len(comment.body) > 10:
            comments.append(comment)
    return comments

def update_data_with_replies(subreddit_name="KGBTR"):
    comments = fetch_comments_and_replies(subreddit_name)
    if not comments:
        print("Yeni yorum bulunamadı.")
        return

    new_dialogs = []
    for comment in comments:
        user_input = comment.body.strip()
        if comment.parent_id and comment.parent_id.startswith("t1_"):
            try:
                parent_comment = reddit.comment(id=comment.parent_id.split("_")[1])
                bot_response = parent_comment.body.strip()
                if len(bot_response) > 10:
                    new_dialogs.append({
                        "user_input": bot_response,
                        "bot_response": user_input
                    })
            except Exception as e:
                print(f"Parent yorum alınamadı: {e}")

    if new_dialogs:
        try:
            with open("data.json", 'r', encoding="utf-8") as f:
                data = json.load(f)
        except FileNotFoundError:
            data = {"dialogs": []}

        data["dialogs"].extend(new_dialogs)

        with open("data.json", 'w', encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=4)
        print(f"{len(new_dialogs)} yeni diyalog eklendi.")
    else:
        print("Eklemek için yeterli yeni diyalog bulunamadı.")

# Reddit'teki bir subreddit'i izlemek
def monitor_subreddits():
    dialogs = load_dialog_data()
    train_model(dialogs)

    update_data_with_last_week()
    update_data_with_replies()
    dialogs = load_dialog_data()
    train_model(dialogs)

    trend_thread = threading.Thread(target=update_trending_topics, args=(3600,), daemon=True)
    trend_thread.start()

    subreddit = reddit.subreddit(subreddit_name)
    print("Bot çalışıyor...")

    for comment in subreddit.stream.comments(skip_existing=True):
        try:
            if comment.author != username:
                if comment.parent_id.startswith("t3_"):
                    user_input = comment.body
                    bot_response = get_response(user_input)
                    comment.reply(bot_response)
                    print(f"Yorum: {user_input}")
                    print(f"Bot Cevabı: {bot_response}")
                    save_dialog_data(user_input, bot_response)
                elif f"t1_{comment.id}" in comment.parent_id:
                    user_input = comment.body
                    bot_response = get_response(user_input)
                    comment.reply(bot_response)
                    print(f"Yorum: {user_input}")
                    print(f"Bot Cevabı: {bot_response}")
                    save_dialog_data(user_input, bot_response)
            dialogs = load_dialog_data()
            if len(dialogs) % 10 == 0:
                update_model(dialogs[-10:])
        except Exception as e:
            print(f"Bir hata oluştu: {e}")

# Botu başlat
if __name__ == "__main__":
    monitor_subreddits()
