from core.rag_pipeline import PharmaRAG
from evaluation.evaluation_runner import EvaluationRunner


def main():

    print("\nInitializing PharmaMind AI...")

    # Initialize PharmaMind RAG system
    pharma = PharmaRAG()

    # Initialize Evaluation Runner
    runner = EvaluationRunner(pharma)

    # Run complete evaluation
    results = runner.run_evaluation()

    # Display final results
    print("\n")
    print("=" * 60)
    print("PHARMAMIND AI EVALUATION COMPLETED")
    print("=" * 60)

    print(f"Total questions tested: {len(results)}")

    print("\nEvaluation reports saved successfully!")


if __name__ == "__main__":

    main()