import json
import os
from transformers import GPT2LMHeadModel, GPT2Tokenizer, pipeline
from sklearn.cluster import KMeans
import numpy as np

# Kullanıcı Bilgileri Dosyasına Kaydetme ve Yükleme
def save_user_profile(user_profile, filename="user_profile.json"):
    with open(filename, "w", encoding="utf-8") as file:
        json.dump(user_profile, file, ensure_ascii=False, indent=4)

def load_user_profile(filename="user_profile.json"):
    if os.path.exists(filename):
        with open(filename, "r", encoding="utf-8") as file:
            return json.load(file)
    return {}

# JSON Kaydetme ve Yükleme
def save_conversation(conversation, filename="conversation_history.json"):
    with open(filename, "w", encoding="utf-8") as file:
        json.dump(conversation, file, ensure_ascii=False, indent=4)

def load_conversation(filename="conversation_history.json"):
    if os.path.exists(filename):
        with open(filename, "r", encoding="utf-8") as file:
            return json.load(file)
    return []

# Mesaj Ekleme
def add_message_to_conversation(conversation, sender, message):
    conversation.append({"sender": sender, "message": message})

# Duygu Analizi
def analyze_sentiment(text):
    sentiment_analyzer = pipeline("sentiment-analysis")
    result = sentiment_analyzer(text)
    return result[0]['label']

# Kişisel Sorular: Derinlemesine Bağlantılar
def ask_deeper_questions(user_profile):
    if "hobby" in user_profile:
        return f"Sevdiğin aktivitelerle ilgili derinlemesine neler düşünüyorsun? {user_profile['hobby']} sana nasıl hissettiriyor?"
    return "Bugün nasıl hissediyorsun? Hangi aktiviteleri yapmak seni mutlu eder?"

# Kişiselleştirilmiş Tavsiyeler
def give_personalized_advice(user_profile, sentiment):
    if sentiment == "POSITIVE":
        return f"Harika bir ruh halindesin! Belki biraz {user_profile['hobby']} yaparak bu keyfi katlayabilirsin."
    elif sentiment == "NEGATIVE":
        return f"Üzgün görünüyorsun, {user_profile['name']}. Belki sevdiğin bir şeyler yapmak yardımcı olabilir. {user_profile['hobby']} gibi."
    return "Bir öneriyle geliyorum! Bugün biraz kitap okumak ya da doğa yürüyüşü yapmak isteyebilirsin."

# Makine Öğrenmesi: Kullanıcının Ruh Halini ve Tercihlerinin Öğrenilmesi
def learn_from_user_input(conversation_history):
    # Kullanıcıyla yapılan konuşmalardan duygu ve ilgi alanı verilerini al
    moods = []
    hobbies = []
    for entry in conversation_history:
        if entry['sender'] == "Kullanıcı":
            mood = analyze_sentiment(entry['message'])
            moods.append(mood)
            if "hobby" in entry['message']:
                hobbies.append(entry['message'])
    
    # KMeans ile ruh halini ve hobileri gruplayarak kullanıcı tercihlerine göre yanıt üretmek
    kmeans = KMeans(n_clusters=2)  # Üzgün ve mutlu olarak iki kategori
    moods_vector = np.array([1 if mood == "POSITIVE" else 0 for mood in moods]).reshape(-1, 1)
    kmeans.fit(moods_vector)
    return kmeans.predict(moods_vector)[-1]

# Ana Program
if __name__ == "__main__":
    # Kullanıcı Profili Yükle
    user_profile = load_user_profile()

    # GPT Modeli ve Tokenizer'ı Yükle
    model_name = "cenkersisman/gpt2-turkish-900m"
    tokenizer = GPT2Tokenizer.from_pretrained(model_name)
    model = GPT2LMHeadModel.from_pretrained(model_name)

    # Konuşma Geçmişini Yükle
    conversation_history = load_conversation()

    # Kullanıcı Profili Eksikse, Kullanıcıdan Bilgi Al
    if not user_profile:
        user_name = input("Adın nedir? ")
        user_profile["name"] = user_name
        user_hobby = input(f"Merhaba {user_name}! Hangi aktiviteleri seversin? ")
        user_profile["hobby"] = user_hobby
        save_user_profile(user_profile)

    # Kullanıcıdan Mesaj Al
    user_message = input(f"{user_profile['name']}, seninle sohbet etmeye başlamak harika! Ne yapmak istersin? ")

    # Duygu analizi
    sentiment = analyze_sentiment(user_message)
    ai_response = give_personalized_advice(user_profile, sentiment)

    # Derinlemesine Soru Sor
    deeper_question = ask_deeper_questions(user_profile)

    # Konuşmaya Kullanıcı ve AI Mesajını Ekle
    add_message_to_conversation(conversation_history, "Kullanıcı", user_message)
    add_message_to_conversation(conversation_history, "AI", ai_response)
    add_message_to_conversation(conversation_history, "AI", deeper_question)

    # Makine Öğrenmesi ve Öğrenilen Verileri Kullan
    user_mood = learn_from_user_input(conversation_history)

    # Bağlam Yönetimi: Son 3 Mesajı Kullan
    last_n_messages = conversation_history[-3:]  # Son 3 mesaj
    input_text = "".join([f"{entry['sender']}: {entry['message']}\n" for entry in last_n_messages]) + "AI:"
    
    input_ids = tokenizer.encode(input_text, return_tensors="pt")

    # Yanıt Üretme (kapsamı artırmak için parametreler)
    output = model.generate(input_ids, max_length=300, temperature=0.7, top_p=0.9, do_sample=True)

    # Yanıtı Çözme
    ai_response = tokenizer.decode(output[0], skip_special_tokens=True)

    # Yeni Yanıtı Konuşmaya Kaydet ve Yazdır
    add_message_to_conversation(conversation_history, "AI", ai_response)
    save_conversation(conversation_history)

    print(f"AI: {ai_response}")
