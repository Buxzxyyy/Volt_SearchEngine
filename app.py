from flask import Flask, render_template, request, send_from_directory
import nltk
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from nltk.corpus import stopwords
import string
import os
import PyPDF2
import pickle

app = Flask(__name__)

# --- Setup NLP & Sastrawi ---
nltk.download('punkt')
nltk.download('stopwords')

factory = StemmerFactory()
stemmer = factory.create_stemmer()
stop_words = set(stopwords.words("indonesian")) | set(stopwords.words("english"))

CACHE_FILE = "index_cache.pkl"
DOCS_DIR = "documents"

def preprocess(text):
    """Fungsi pembersihan teks."""
    if not text: return ""
    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    tokens = nltk.word_tokenize(text)
    processed = [stemmer.stem(word) for word in tokens if word not in stop_words]
    return " ".join(processed)

def extract_pdf_text(path):
    """Ekstraksi teks dari PDF."""
    text = ""
    try:
        with open(path, "rb") as f:
            reader = PyPDF2.PdfReader(f)
            for page in reader.pages:
                text += page.extract_text() or ""
    except: pass
    return text

def build_index():
    """Membangun cache index agar pencarian instan."""
    # Jika cache sudah ada, langsung muat
    if os.path.exists(CACHE_FILE):
        print("Memuat index dari cache...")
        with open(CACHE_FILE, 'rb') as f:
            return pickle.load(f)

    print("Membangun index baru (Proses ini hanya sekali)...")
    all_data = []
    
    if not os.path.exists(DOCS_DIR):
        os.makedirs(DOCS_DIR)
        
    for filename in os.listdir(DOCS_DIR):
        if filename.endswith(".pdf"):
            print(f"Memproses: {filename}")
            path = os.path.join(DOCS_DIR, filename)
            raw_text = extract_pdf_text(path)
            clean_text = preprocess(raw_text) # Proses berat Sastrawi
            
            all_data.append({
                "filename": filename,
                "content": raw_text,
                "clean_content": clean_text
            })
    
    # Simpan hasil ke file pkl agar tidak diproses lagi nanti
    with open(CACHE_FILE, 'wb') as f:
        pickle.dump(all_data, f)
        
    return all_data

# Muat data ke memori saat aplikasi start
indexed_data = build_index()

@app.route("/", methods=["GET", "POST"])
def index():
    query = ""; results = []; labels = []; scores = []
    query_tokens = []; query_tfidf_terms = {}
    
    if request.method == "POST":
        query = request.form.get("query", "")
        
        if indexed_data and query.strip():
            # Langsung ambil teks bersih dari memori
            docs_clean = [r["clean_content"] for r in indexed_data]
            
            vectorizer = TfidfVectorizer()
            tfidf_matrix = vectorizer.fit_transform(docs_clean)
            
            # Preprocess kueri (cepat karena cuma beberapa kata)
            query_clean = preprocess(query)
            query_tokens = query_clean.split()
            query_vec = vectorizer.transform([query_clean])
            
            # Cosine Similarity
            cosine_sim = cosine_similarity(query_vec, tfidf_matrix).flatten()
            
            for idx, score in enumerate(cosine_sim):
                if score > 0:
                    results.append({
                        "filename": indexed_data[idx]["filename"],
                        "score": round(float(score), 4),
                        "snippet": indexed_data[idx]["content"][:160].replace('\n', ' ') + "..."
                    })
            
            results = sorted(results, key=lambda x: x["score"], reverse=True)
            labels = [r['filename'] for r in results[:5]]
            scores = [r['score'] for r in results[:5]]
            
            # TF-IDF Term Analysis
            feature_names = vectorizer.get_feature_names_out()
            query_array = query_vec.toarray()[0]
            for word in query_tokens:
                if word in feature_names:
                    idx_w = list(feature_names).index(word)
                    query_tfidf_terms[word] = round(float(query_array[idx_w]), 4)

    return render_template("index.html", query=query, results=results, 
                           labels=labels, scores=scores, 
                           query_tokens=query_tokens, query_tfidf_terms=query_tfidf_terms)

@app.route("/document/<filename>")
def open_document(filename):
    return send_from_directory(DOCS_DIR, filename)

if __name__ == "__main__":
    app.run(debug=True)