from django.db import migrations, models


class Migration(migrations.Migration):
    initial = True

    dependencies = []

    operations = [
        migrations.CreateModel(
            name="PredictionRecord",
            fields=[
                ("id", models.BigAutoField(auto_created=True, primary_key=True, serialize=False, verbose_name="ID")),
                ("uploaded_file", models.FileField(upload_to="uploads/")),
                ("filename", models.CharField(max_length=255)),
                ("file_type", models.CharField(choices=[("image", "Image"), ("video", "Video")], max_length=10)),
                ("prediction_result", models.CharField(choices=[("REAL", "REAL"), ("DEEPFAKE", "DEEPFAKE")], max_length=20)),
                ("confidence_score", models.FloatField()),
                ("created_at", models.DateTimeField(auto_now_add=True)),
            ],
            options={"ordering": ["-created_at"]},
        ),
    ]
