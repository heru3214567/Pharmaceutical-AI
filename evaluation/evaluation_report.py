import json
import os
from datetime import datetime


class EvaluationReport:

    def __init__(self):

        self.report_directory = "evaluation/reports"

        os.makedirs(
            self.report_directory,
            exist_ok=True
        )

        print("Evaluation Report Manager initialized!")

    # ======================================
    # SAVE EVALUATION RESULTS
    # ======================================

    def save_report(self, results):

        timestamp = datetime.now().strftime(
            "%Y%m%d_%H%M%S"
        )

        filename = f"evaluation_{timestamp}.json"

        file_path = os.path.join(
            self.report_directory,
            filename
        )

        report = {

            "project": "PharmaMind AI",

            "evaluation_date": datetime.now().isoformat(),

            "total_questions": len(results),

            "results": results

        }

        with open(
            file_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                report,
                file,
                indent=4,
                ensure_ascii=False
            )

        print("\n")
        print("=" * 50)
        print("EVALUATION REPORT SAVED")
        print("=" * 50)

        print("Location:", file_path)

        return file_path

    # ======================================
    # LOAD PREVIOUS REPORT
    # ======================================

    def load_report(self, filename):

        file_path = os.path.join(
            self.report_directory,
            filename
        )

        if not os.path.exists(file_path):

            raise FileNotFoundError(
                "Evaluation report not found."
            )

        with open(
            file_path,
            "r",
            encoding="utf-8"
        ) as file:

            return json.load(file)