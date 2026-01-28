def get_file_type(filename):
    ext = filename.lower().split(".")[-1]

    if ext in ["jpg", "jpeg", "png"]:
        return "image"
    if ext in ["wav", "mp3"]:
        return "audio"
    if ext in ["mp4", "avi", "mov"]:
        return "video"

    return "unknown"
