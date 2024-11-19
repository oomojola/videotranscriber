from doctr.io import DocumentFile
from doctr.models import ocr_predictor
from dataclasses import dataclass
from doctr.models.predictor import OCRPredictor
from pydantic import BaseModel
from imgcat import imgcat
from PIL import Image
import numpy as np
from loguru import logger


@dataclass
class FrameOcrProcessor:
    model:OCRPredictor
    """
    Ocr Processor for Frame
    """
    def __init__(self):
        self.model = ocr_predictor(pretrained=True)#,det_arch='db_resnet50', reco_arch='crnn_vgg16_bn')

    def run(self):
        frame = 0
        while True:
            frame+=1
            buf:np.ndarray = yield 
            if buf.ndim ==2:
                # Single channel image we need to 4 expand to 3 channels of grayscale
                # Convert row major to column major order
                buf = buf.transpose()
                buf = np.stack((buf,)*3,axis=-1)
            print("Buf Shape - ",buf.ndim,buf.shape)
            #img = Image.frombytes("RGB",buf.shape[:2],buf)
            #if frame < 10:
            #    img.save(f"/tmp/frame{frame}.png")
            #imgcat(img)
            result = self.model([buf]) 
            logger.info("text 0> {}",result)

