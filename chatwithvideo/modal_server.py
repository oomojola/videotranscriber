from typing import Optional
from uuid import UUID

from pydantic import BaseModel
import fastapi
import fastapi.staticfiles
from pathlib import Path
from fastapi import File, HTTPException,UploadFile
from uuid_extensions import uuid7,uuid7str
from loguru import logger

import modal

from .processor import Rect
from .main import execute_index_job




def load_ocr_model():
    from  .processor.ocr import FrameOcrProcessor
    FrameOcrProcessor()


image = modal.Image.debian_slim(python_version="3.12") \
        .apt_install(["ffmpeg"]) \
        .poetry_install_from_file("pyproject.toml") \
        .run_function(load_ocr_model)


app = modal.App(name="video-transcriber",image=image)
inputVolume = modal.Volume.from_name("video-input",create_if_missing=True)
outputVolume = modal.Volume.from_name("video-output",create_if_missing=True)


INPUT_DIR = Path("/data/input")
OUTPUT_DIR = Path("/data/output")



class JobRequest(BaseModel):
    intervalTime:int = 1
    max_frames:int|None =  None
    start_at:str|None = None
    end_at:str|None = None
    crop:Rect|None = None



web_app = fastapi.FastAPI()



@web_app.post("/api/v1/file/")
def create_video():
    # Upload a file 
    pass
    

@web_app.post("/api/v1/file/{id}/upload")
def upload_video(id:UUID,file:UploadFile):
    tgt = INPUT_DIR / str(id)
    logger.info("Uploading Video -> {}",tgt)
    with open(tgt ,"wb") as f:
        f.write(file.file.read())
    logger.info("Video Updated -> {} bytes",tgt.stat().st_size)
    inputVolume.commit() 


@web_app.post("/api/v1/file/{id}/transcribe")
def transcribe_video(id:UUID,req:JobRequest):
    logger.info("Request Job!")
    # Refresh the input volume
    inputVolume.reload()
    tgt = INPUT_DIR / str(id)
    out_dir=  OUTPUT_DIR / str(id)
    # make directory
    out_dir.mkdir(parents=True,exist_ok=True)
    out_file = out_dir / "result.html"
    if not tgt.exists():
        raise HTTPException(status_code=404,detail="Item not found")
    try:
        execute_index_job(tgt,output=out_file,
                          **req.dict(exclude_none=True,exclude_defaults=True,exclude_unset=True))
        outputVolume.commit()
    except:
        logger.exception("Failed to run job!")

    return "OK"




@app.function(volumes={
    str(INPUT_DIR):inputVolume,
    str(OUTPUT_DIR):outputVolume
    })
@modal.asgi_app()
def driver():
    #web_app.mount(
    #        "/",fastapi.staticfiles.StaticFiles(directory="/assets", html=True))

    return web_app
    
