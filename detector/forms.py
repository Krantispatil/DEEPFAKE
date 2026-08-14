from django import forms

from .models import PredictionRecord


class UploadFileForm(forms.ModelForm):
    class Meta:
        model = PredictionRecord
        fields = ["uploaded_file"]

    def clean_uploaded_file(self):
        file = self.cleaned_data["uploaded_file"]
        valid_extensions = (".jpg", ".jpeg", ".png", ".mp4", ".avi", ".mov", ".mkv")
        if not file.name.lower().endswith(valid_extensions):
            raise forms.ValidationError("Unsupported file format.")
        return file
