import io
from typing import Any
import os
import time 
import json;


from doctr.io import DocumentFile,Page,Block,Line,Document
from doctr.models import ocr_predictor
from dataclasses import dataclass
from doctr.models.predictor import OCRPredictor
from pydantic import BaseModel
from imgcat import imgcat
from PIL import Image
import numpy as np
from loguru import logger
import cv2
import pyarrow as pa

from defusedxml import defuse_stdlib

defuse_stdlib()
from xml.etree import ElementTree as ET
from xml.etree.ElementTree import Element as ETElement
from xml.etree.ElementTree import SubElement
import pandas as pd

from .io import VideoFrame


FLOAT_LIST_TYPE =  pd.ArrowDtype( pa.list_(pa.list_(pa.float64(),2)))

def render_geometry(x:list[tuple[float,float]]):
    return json.dumps(x)

def format_timestamp(tme:float):
    return time.strftime('%H:%M:%S', time.gmtime(tme))



@dataclass
class FrameText:
    doc:Document
    timestamp:float 

    def text_content(self) -> str:
        return self.doc.render()
    @staticmethod
    def start_page():
        root=  ETElement("html", attrib={"xmlns": "http://www.w3.org/1999/xhtml", "xml:lang": "en"})
        body =SubElement(root,"body")
        return (root,body)

    def render_page_block(self,body:ETElement,frame_number:int):
        for d in [self.doc]:
            for p in d.pages: 
                height, width =p.dimensions
                
                page =SubElement(body,"div",attrib={
                    "class":"ocr_page ctv-page",
                    "data-timestamp":f"{self.timestamp}"
                    })
                ts = SubElement(page,"div")
                ts.text = "Timestamp :: " +  format_timestamp(self.timestamp) + "\n"

                for block_num,block in enumerate(p.blocks):
                    geometry =  block.geometry
                    block_div =  SubElement(page,"div",attrib={
                        "class":"ocr_block ctv-block",
                        "data-block-index":f"{block_num}",
                        "data-geometry":render_geometry(geometry)
                        })
                    paragraph = SubElement(
                            block_div,
                            "p",
                            attrib={
                                "class": "ocr_par",
                                "id": f"par_{frame_number}.{block_num}",
                                }
                            )
                    for line_num,line in enumerate(block.lines):
                        if line_num > 0:
                            SubElement(paragraph,"br")
                        (xmin, ymin), (xmax, ymax) = line.geometry

                        # NOTE: baseline, x_size, x_descenders, x_ascenders is currently initalized to 0
                        line_span = SubElement(
                            paragraph,
                            "span",
                            attrib={
                                "class": "ocr_line",
                                "id": f"line_{frame_number}.{line_num}",
                                "data-bbox":json.dumps([xmin,ymin,xmax,ymax]),
                                "title": f"bbox {int(round(xmin * width))} {int(round(ymin * height))} \
                                {int(round(xmax * width))} {int(round(ymax * height))}; \
                                baseline 0 0; x_size 0; x_descenders 0; x_ascenders 0",
                            },
                        )
                        line_span.tail = "\n"
                        for word_num,word in enumerate(line.words):
                            (xmin, ymin), (xmax, ymax) = word.geometry
                            conf = word.confidence
                            word_div = SubElement(
                                line_span,
                                "span",
                                attrib={
                                    "class": "ocrx_word",
                                    "id": f"word_{frame_number}.{word_num}",
                                    "data-bbox":json.dumps([xmin,ymin,xmax,ymax]),
                                    "data-confidence":f"{round(conf,4)}",
                                    "title": f"bbox {int(round(xmin * width))} {int(round(ymin * height))} \
                                    {int(round(xmax * width))} {int(round(ymax * height))}; \
                                    x_wconf {int(round(conf * 100))}",
                                },
                            )
                            # set the text
                            word_div.text = word.value
                            word_div.tail = "\n"

    def to_df(self,frame_number:int) -> pd.DataFrame:
        ## Construct a dataframe with the information extracted via OCR
        frame_no= []
        timestamp = []
        page_no = []
        block_no = []
        block_geometries = []
        line_geometries = []
        line_no = []
        word_geometries = []
        words = []
        word_no = []
        confidences = []


        for d in [self.doc]:
            for p in d.pages: 
                height, width =p.dimensions
                for block_num,block in enumerate(p.blocks):
                    geometry =  block.geometry
                    if len(block.lines)  == 0: continue
                    for line_num,line in enumerate(block.lines):
                        if len(line.words) == 0: continue
                        for word_num,word in enumerate(line.words):
                            word_geometries.append(word.geometry)
                            confidences.append(word.confidence)
                            word_no.append(word_num)
                            words.append(word.value)
                        # Append line number chunk
                        line_no.extend([line_num] * (word_num+1))
                        line_geometries.extend([line.geometry] * (word_num+1))
                    # Append Block number  up to chunk
                    block_children = (len(words) -  len(block_no))
                    block_no.extend([block_num] * block_children )
                    block_geometries.extend([geometry] * block_children )
            timestamp.extend([self.timestamp] * len(words))
        return pd.DataFrame(data = {
            "frame_no": pd.Series([frame_number] * len(words),dtype="int64"),
            "timestamp": pd.Series(timestamp,dtype="int64"),
            "block_no":pd.Series(block_no,dtype="int32"),
            "block_geometry":pd.Series(block_geometries,dtype=FLOAT_LIST_TYPE),
            "line_geometry":pd.Series(line_geometries,dtype=FLOAT_LIST_TYPE),
            "line_no":pd.Series(line_no,dtype="int32"),
            "word":pd.Series(words,dtype=pd.ArrowDtype(pa.string())),
            "word_no":pd.Series(word_no,dtype="int32"),
            "word_geometry":pd.Series(word_geometries,dtype=FLOAT_LIST_TYPE),
            "confidence": pd.Series(confidences,dtype="float64")
            })





@dataclass
class FrameOcrProcessor:
    model:OCRPredictor
    framebuf:io.BytesIO
    """
    Ocr Processor for Frame
    """
    def __init__(self):
        self.model = ocr_predictor(pretrained=True,det_arch='fast_small', reco_arch='crnn_mobilenet_v3_large')
        self.framebuf = io.BytesIO()

    def run(self):
        frame = 0
        framebuf = self.framebuf
        while True:
            frame+=1
            f:VideoFrame= yield 
            buf = f.data
            if buf.ndim ==2:
                img = Image.frombytes("L",buf.shape,buf)
            else:
                img = Image.frombytes("RGB",buf.shape[0:2],buf)
            framebuf.truncate(0)
            img.save(self.framebuf,format="bmp")
            framebuf.seek(0)
            #print("Buf Shape - ",buf.ndim,buf.shape)
            buf = cv2.imdecode(np.asarray(framebuf.getbuffer()),cv2.IMREAD_COLOR)
            result = self.model([buf]) 
            yield FrameText(result,timestamp=f.timestamp)
