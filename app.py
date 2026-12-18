from core.rag_pipeline import PharmaRAG

rag = PharmaRAG()

rag.ingest_pdf("sample.pdf")

print("\n💊 PHARMAMIND AI IS READY!")

while True:

    question = input("\nAsk PharmaMind AI: ")

    if question.lower() == "exit":
        break

    answer = rag.ask(question)

    print("\nPHARMAMIND AI:")
    print(answer)