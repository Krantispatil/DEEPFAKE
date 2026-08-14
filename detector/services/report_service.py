from django.http import HttpResponse

from detector.models import PredictionRecord


def build_text_report(record: PredictionRecord) -> HttpResponse:
    body = (
        "Deepfake Detection Report\n"
        "=========================\n"
        f"Filename: {record.filename}\n"
        f"File Type: {record.file_type}\n"
        f"Prediction: {record.prediction_result}\n"
        f"Confidence: {record.confidence_score:.2f}%\n"
        f"Uploaded At: {record.created_at}\n"
    )
    response = HttpResponse(body, content_type="text/plain")
    response["Content-Disposition"] = f'attachment; filename="{record.filename}_report.txt"'
    return response
