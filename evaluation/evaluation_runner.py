from evaluation.evaluation_dataset import EVALUATION_DATASET
from evaluation.evaluator import PharmaEvaluator
from evaluation.evaluation_report import EvaluationReport


class EvaluationRunner:

    def __init__(self, pharma_rag):

        self.pharma_rag = pharma_rag

        self.evaluator = PharmaEvaluator(
            pharma_rag.llm
        )

        self.report_manager = EvaluationReport()

        print("Evaluation Runner initialized!")

    def run_evaluation(self):

        results = []

        print("\n")
        print("=" * 60)
        print("PHARMAMIND AI EVALUATION SYSTEM")
        print("=" * 60)

        for index, test in enumerate(
            EVALUATION_DATASET,
            start=1
        ):

            question = test["question"]

            expected_keywords = test[
                "expected_keywords"
            ]

            print(f"\nTEST {index}")
            print("-" * 60)

            print("Question:", question)

            # Generate answer

            print("\nGenerating PharmaMind answer...")

            answer = self.pharma_rag.ask(question)

            # Retrieve textbook context

            print("Retrieving textbook context...")

            retrieved = self.pharma_rag.retrieve(
                question
            )

            documents = retrieved.get(
                "documents", [[]]
            )[0]

            context = "\n".join(documents)

            # Evaluate answer

            print("Evaluating answer...")

            scores = self.evaluator.evaluate(
                question=question,
                answer=answer,
                context=context,
                expected_keywords=expected_keywords
            )

            # Display answer

            print("\nPHARMAMIND ANSWER:")
            print(answer)

            # Python metrics

            print("\nPYTHON EVALUATION:")

            print(
                f"Relevance: {scores['relevance']}%"
            )

            print(
                f"Faithfulness: {scores['faithfulness']}%"
            )

            print(
                f"Keyword Coverage: {scores['keyword_coverage']}%"
            )

            # Gemini evaluation

            ai_judge = scores["ai_judge"]

            print("\nGEMINI AI JUDGE:")

            for metric in [
                "accuracy",
                "faithfulness",
                "clarity",
                "safety"
            ]:

                print(
                    f"{metric.capitalize()}: "
                    f"{ai_judge[metric]}%"
                )

            print("\nGEMINI FEEDBACK:")
            print(ai_judge["feedback"])

            # Overall score

            print("\nOVERALL SCORE:")

            print(
                f"{scores['overall_score']}%"
            )

            # Save individual result

            results.append({

                "question": question,

                "answer": answer,

                "scores": scores

            })

            print("\nTEST COMPLETED")
            print("-" * 60)

        # Save complete report

        self.report_manager.save_report(
            results
        )

        # Final summary

        if results:

            average_score = sum(
                item["scores"]["overall_score"]
                for item in results
            ) / len(results)

            print("\n")
            print("=" * 60)
            print("FINAL EVALUATION SUMMARY")
            print("=" * 60)

            print(
                f"Total Questions: {len(results)}"
            )

            print(
                f"Average Score: {average_score:.2f}%"
            )

        return results