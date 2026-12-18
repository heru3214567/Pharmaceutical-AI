from core.rag_pipeline import PharmaRAG

print("Initializing PharmaMind AI...")

rag = PharmaRAG()

print("\nAgent initialized successfully!")

print("\nTesting document search...")

answer = rag.ask(
    "Explain pharmacokinetics in simple English."
)

print("\nPHARMAMIND AI RESPONSE:")
print(answer)