from django.shortcuts import render

# Create your views here.
import os
import re
import docx
import fitz  # PyMuPDF
import requests
from collections import Counter
from django.shortcuts import render
from django.core.files.storage import default_storage
from django.conf import settings
from langdetect import detect
from openai import OpenAI
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw

# === API Keys ===
GEMINI_API_KEY = "AIzaSyDRDtbkFrO1sm_PSSpzJlRD-huR2nRG2Z0"
OPENAI_API_KEY = "your-openai-api-key"

# === AI Clients & Models ===
client = OpenAI(api_key=OPENAI_API_KEY)
model = SentenceTransformer("all-MiniLM-L6-v2")

# === Similarity Thresholds ===
ALPHA = 0.3
PLAG_THRESH = 0.85
PARA_THRESH = (0.7, 0.85)

# === Text Extractor ===
def extract_text_from_file(file_path):
    ext = os.path.splitext(file_path)[1].lower()
    text = ""
    if ext == ".txt":
        with open(file_path, "r", encoding="utf-8") as f:
            text = f.read()
    elif ext == ".docx":
        doc = docx.Document(file_path)
        text = "\n".join([para.text for para in doc.paragraphs])
    elif ext == ".pdf":
        doc = fitz.open(file_path)
        for page in doc:
            text += page.get_text()
    else:
        raise ValueError("Unsupported file type.")
    return text.strip()

# === Gemini Summarizer ===
def summarize_text(text):
    prompt = f"""
Summarize the following content in 3-5 concise lines. Keep the main idea intact and simplify the language where possible:

\"\"\"{text}\"\"\"
"""
    data = { "contents": [{"parts": [{"text": prompt}]}] }
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key={GEMINI_API_KEY}"

    try:
        response = requests.post(url, json=data)
        if response.status_code == 200:
            result = response.json()
            return result['candidates'][0]['content']['parts'][0]['text']
        else:
            return f"Error: {response.status_code} - {response.text}"
    except Exception as e:
        return f"Exception: {e}"

# === Sentence Split ===
def split_sentences(text):
    return [s.strip() for s in text.split('.') if s.strip()]

# === Hybrid Comparison ===
def compare_docs(doc1, doc2):
    results = []
    sents1 = split_sentences(doc1)
    sents2 = split_sentences(doc2)

    for s1 in sents1:
        best_score, best_match = 0, ""
        for s2 in sents2:
            tfidf = cosine_similarity(TfidfVectorizer().fit_transform([s1, s2]))[0][1]
            sbert = cosine_similarity([model.encode(s1)], [model.encode(s2)])[0][0]
            hybrid = ALPHA * tfidf + (1 - ALPHA) * sbert
            if hybrid > best_score:
                best_score = hybrid
                best_match = s2

        label = "Unique"
        if best_score >= PLAG_THRESH:
            label = "Plagiarized"
        elif PARA_THRESH[0] <= best_score < PLAG_THRESH:
            label = "Paraphrased"

        results.append({
            "sentence": s1,
            "match": best_match,
            "score": round(best_score, 2),
            "label": label
        })
    return results

# === GPT Rewriter ===
def rewrite_with_gpt(sentence):
    try:
        response = client.chat.completions.create(
            model="gpt-4",
            messages=[
                {"role": "system", "content": "You are a rephrasing assistant."},
                {"role": "user", "content": f"Rewrite this sentence to avoid plagiarism: '{sentence}'"}
            ]
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        return f"[GPT Error: {e}]"

# === Gemini Plagiarism Checker (Textual Response) ===
def gemini_plagiarism_report(text):
    prompt = f"""
Act as an AI-powered plagiarism checker.

Analyze the following content which could be a paragraph, code, or mixed-language content:

\"\"\"{text}\"\"\"

Respond with:
1. Estimated Plagiarism Percentage
2. Estimate of AI-written vs Human-written percentage
3. A 1–2 line summary
4. 3–6 relevant keywords
5. Suggestions to improve and make content more unique
6. Final Verdict: Original / Partially Plagiarized / Heavily Plagiarized
"""
    data = { "contents": [{"parts": [{"text": prompt}]}] }
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key={GEMINI_API_KEY}"
    try:
        response = requests.post(url, json=data)
        if response.status_code == 200:
            result = response.json()
            return result['candidates'][0]['content']['parts'][0]['text']
        else:
            return f"Error: {response.status_code} - {response.text}"
    except Exception as e:
        return f"[Error] {str(e)}"

# === AI vs Human Pie Chart ===
def extract_ai_human_percentages(text):
    ai, human = 0, 0
    match_ai = re.search(r"AI[- ]?generated[^\d]*(\d{1,3})%", text, re.IGNORECASE)
    match_human = re.search(r"Human[- ]?written[^\d]*(\d{1,3})%", text, re.IGNORECASE)
    if match_ai: ai = int(match_ai.group(1))
    if match_human: human = int(match_human.group(1))
    if match_ai and not match_human: human = 100 - ai
    elif match_human and not match_ai: ai = 100 - human
    return ai, human

def plot_pie_chart(ai, human):
    if ai + human == 0: return None
    labels = ['AI-Generated', 'Human-Written']
    sizes = [ai, human]
    colors = ['#ff9999', '#99ff99']
    explode = (0.1, 0)
    fig, ax = plt.subplots()
    ax.pie(sizes, explode=explode, labels=labels, colors=colors,
           autopct='%1.1f%%', shadow=True, startangle=140)
    ax.axis('equal')
    # Correct path for: plag/static/images/pie_chart.png
    path = os.path.join(settings.BASE_DIR, 'plag', 'static', 'images', 'pie_chart.png')
    plt.title("Content Origin Analysis")
    plt.savefig(path)
    plt.close()
    return '/static/images/pie_chart.png'

# === VIEWS ===

def home_page(request):
    return render(request, 'homep.html')

def welcome_page(request):
    return render(request, 'welcome1.html')

def summarizer_view(request):
    summary, original_text = "", ""
    if request.method == "POST":
        if 'manual_text' in request.POST and request.POST['manual_text'].strip():
            original_text = request.POST['manual_text']
        elif 'file_input' in request.FILES:
            file = request.FILES['file_input']
            path = default_storage.save(file.name, file)
            full_path = os.path.join(default_storage.location, path)
            original_text = extract_text_from_file(full_path)
            default_storage.delete(path)

        if original_text.strip():
            summary = summarize_text(original_text)

    return render(request, "summarizer.html", {
        "summary": summary,
        "original": original_text
    })

def paraphraser(request):
    if request.method == 'POST':
        original = request.POST.get("original")
        student = request.POST.get("student")
        results = compare_docs(student, original)

        for res in results:
            if res["label"] != "Unique":
                res["rewrite"] = rewrite_with_gpt(res["sentence"])

        label_counts = dict(Counter([res['label'] for res in results]))

        return render(request, 'paraphraser.html', {
            "results": results,
            "original": original,
            "student": student,
            "label_counts": label_counts
        })
    return render(request, 'paraphraser.html')

def plagiarism_checker_view(request):
    result_text = ""
    language = "Unknown"
    ai_percent, human_percent = 0, 0
    pie_chart_url = None
    input_text = ""

    if request.method == "POST":
        if 'manual_text' in request.POST and request.POST['manual_text'].strip():
            input_text = request.POST['manual_text']
        elif 'file_input' in request.FILES:
            file = request.FILES['file_input']
            path = default_storage.save(file.name, file)
            full_path = os.path.join(default_storage.location, path)
            input_text = extract_text_from_file(full_path)
            default_storage.delete(path)

        if input_text.strip():
            try:
                language = detect(input_text)
            except:
                language = "Unknown"

            result_text = gemini_plagiarism_report(input_text)
            ai_percent, human_percent = extract_ai_human_percentages(result_text)
            pie_chart_url = plot_pie_chart(ai_percent, human_percent)

    return render(request, "plagiarism_check.html", {
        "original": input_text,
        "result": result_text,
        "language": language.upper(),
        "ai_percent": ai_percent,
        "human_percent": human_percent,
        "pie_chart_url": pie_chart_url,
    })