from pathlib import Path
from typing import Optional,Annotated

import typer
from loguru import logger

from .processor import VideoFrameReader,Rect,FrameOcrProcessor


app = typer.Typer()






@app.command()
def main(file:Path,
         intervalTime:int = 1,
         differenceThreshold:float =0.25,
         max_frames:int = 5000,
         preview:bool=False,
         crop:Annotated[Optional[Rect],typer.Option(parser=Rect.parse)] = None):
    proc = VideoFrameReader(file,interval=intervalTime,
                            limit=max_frames,
                            preview=preview,
                            crop=crop)
    # Start ocr Processor
    logger.info("Readying OCR Processor")
    ocr_proc = FrameOcrProcessor()
    logger.info("OCR REady...")
    ocr_pin = ocr_proc.run()
    ocr_pin.send(None)
    for f in proc.run():
        ocr_pin.send(f)


if __name__ == "__main__":
    app()
