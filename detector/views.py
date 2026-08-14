from pathlib import Path

from django.contrib import messages
from django.shortcuts import get_object_or_404, redirect, render,redirect
from django.core.files.storage import FileSystemStorage
from .predict import predict_image
from .forms import UploadFileForm
from .models import *
from .services.preprocessing import detect_and_crop_face, get_face_detector, preprocess_bgr_image, read_image
from .services.report_service import build_text_report
from .services.video_service import predict_video
from .services.model_service import get_predictor


def home(request):
    return render(request, "detector/home.html")

def changepassword(request):
    msg=""
    if request.method=="POST":
        currentpassword=request.POST["currentpassword"]
        newpassword=request.POST["newpassword"]
        confirmnewpassword=request.POST["confirmnewpassword"]
        if confirmnewpassword!=newpassword:
            msg="New password & Confirm new password must be same"
        else:
            if RegisterData.objects.filter(password=currentpassword,
                mobilenumber=request.session["mobilenumber"]).exists():

                RegisterData.objects.filter(password=currentpassword,
                    mobilenumber=request.session["mobilenumber"]).update(password=newpassword)

                msg="Password changed"
            else:
                msg="Current password is invalid "
    return render(request,"detector/changepassword.html",{"msg":msg})


def login(request):
    msg=""
    print("am called")
    if request.method=="POST":
        print("am in post")
        if RegisterData.objects.filter(mobilenumber=request.POST["mobilenumber"],password=request.POST["password"]).exists():
            user = RegisterData.objects.get(mobilenumber=request.POST["mobilenumber"],password=request.POST["password"])
            request.session["userid"] = user.id
            request.session["mobilenumber"]=request.POST["mobilenumber"]
            msg="all ok"
            return redirect("home")
        else:
            msg="Invalid mobile number or password"
        print(msg)
    return render(request,"detector/login.html",{"msg":msg})



def register(request):
    msg=""
    if request.method=="POST":
        if RegisterData.objects.filter(mobilenumber=request.POST["mobilenumber"]).exists():
            msg="Mobile number already exists"
        else:
            sd=RegisterData()
            sd.username=request.POST["username"]
            sd.mobilenumber=request.POST["mobilenumber"]
            sd.password=request.POST["password"]
            sd.emailid=request.POST["emailid"]
            userphoto=request.FILES["userphoto"]    #if compulsory
            if userphoto!="":
                fs=FileSystemStorage()
                fs.save(userphoto.name,userphoto)
                sd.userphoto=fs.url(userphoto)
            sd.save()
            msg="Registered successfully"
    return render(request,"detector/register.html",{"msg":msg})




def upload_file(request):
    form = UploadFileForm()
    return render(request, "detector/upload.html", {"form": form})


def detect_file(request):
    if request.method != "POST":
        return redirect("upload")

    form = UploadFileForm(request.POST, request.FILES)
    if not form.is_valid():
        messages.error(request, "Please upload a valid image/video file.")
        return redirect("upload")

    record = form.save(commit=False)
    upload = request.FILES["uploaded_file"]
    record.filename = upload.name
    suffix = Path(upload.name).suffix.lower()
    is_video = suffix in [".mp4", ".avi", ".mov", ".mkv"]
    record.file_type = "video" if is_video else "image"
    record.save()

    try:
        if is_video:
            label, confidence = predict_video(record.uploaded_file.path)

        else:
            label, confidence = predict_image(record.uploaded_file.path)            
    except FileNotFoundError:
        messages.error(request, "No trained model found. Train and place `deepfake_model.pth` in project root.")
        record.delete()
        return redirect("upload")
    except Exception:
        messages.error(request, "Prediction failed due to model/runtime error. Please retry.")
        record.delete()
        return redirect("upload")

    record.prediction_result = label
    record.confidence_score = confidence
    record.userid_id=request.session["userid"]



    record.save(update_fields=["prediction_result", "confidence_score","userid_id"])

    request.session["last_record_id"] = record.id
    return redirect("result")


def result_view(request):
    record_id = request.session.get("last_record_id")
    if not record_id:
        messages.info(request, "No detection result available yet.")
        return redirect("upload")
    record = get_object_or_404(PredictionRecord, id=record_id)
    return render(request, "detector/result.html", {"record": record})


def history_view(request):
    print("--->",request.session["userid"])
    records = PredictionRecord.objects.filter(userid=request.session["userid"])
    print("records---",records)
    return render(request, "detector/history.html", {"records": records})


def download_report(request, record_id: int):
    record = get_object_or_404(PredictionRecord, id=record_id)
    return build_text_report(record)
