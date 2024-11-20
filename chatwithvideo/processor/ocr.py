import io
import os

from doctr.io import DocumentFile
from doctr.models import ocr_predictor
from dataclasses import dataclass
from doctr.models.predictor import OCRPredictor
from pydantic import BaseModel
from imgcat import imgcat
from PIL import Image
import numpy as np
from loguru import logger
import cv2


@dataclass
class FrameOcrProcessor:
    model:OCRPredictor
    framebuf:io.BytesIO
    """
    Ocr Processor for Frame
    """
    def __init__(self):
        self.model = ocr_predictor(pretrained=True)#,det_arch='db_resnet50', reco_arch='crnn_vgg16_bn')
        self.framebuf = io.BytesIO()

    def run(self):
        frame = 0
        framebuf = self.framebuf
        while True:
            frame+=1
            buf:np.ndarray = yield 
            if buf.ndim ==2:
                img = Image.frombytes("L",buf.shape,buf)
            else:
                img = Image.frombytes("RGB",buf.shape[0:2],buf)
            framebuf.truncate(0)
            img.save(self.framebuf,format="bmp")
            framebuf.seek(0)
            print("Buf Shape - ",buf.ndim,buf.shape)
            buf = cv2.imdecode(np.asarray(framebuf.getbuffer()),cv2.IMREAD_COLOR)
            result = self.model([buf]) 
            logger.info("text 0> {}",result)

