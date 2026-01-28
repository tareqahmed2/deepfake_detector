from fastapi import APIRouter, UploadFile, File, HTTPException
from services.video_detector import detect_video

router = APIRouter()

@router.post("/detect/video")
async def detect_video_api(file: UploadFile = File(...)):
    if not file.filename.endswith(".mp4"):
        raise HTTPException(status_code=400, detail="Only MP4 videos supported")

    result = detect_video(file)
    return result
