import os
from flask import Flask, request, jsonify
from core.rag_pipeline import PharmaRAG

app = Flask(__name__)

rag = PharmaRAG()
rag.ingest_pdf(os.path.join(os.path.dirname(__file__), "sample.pdf"))

@app.route("/")
def home():
    return """
    <h2>💊 PharmaMind AI</h2>
    <form action="/ask" method="get">
      <input name="q" placeholder="Ask a question" style="width:300px">
      <button>Ask</button>
    </form>
    """

@app.route("/ask")
def ask():
    q = request.args.get("q", "")
    return jsonify({"answer": str(rag.ask(q))})
