from pathlib import Path
import io
from typing import Optional,Annotated

import typer
from loguru import logger
from xml.etree import ElementTree as ET
import pandas as pd


from .processor import VideoFrameReader,Rect,FrameOcrProcessor,FrameText


app = typer.Typer()






@app.command()
def execute_index_job(file:Path,
         intervalTime:int = 1,
         differenceThreshold:float =0.25,
         max_frames:int = 5000,
         preview:bool=False,
         output:Optional[Path]=None,
         start_at:Optional[str] =  None,
         end_at:Optional[str] = None,
         crop:Annotated[Optional[Rect],typer.Option(parser=Rect.parse)] = None):
    proc = VideoFrameReader(file,interval=intervalTime,
                            limit=max_frames,
                            preview=preview,
                            start_at=start_at,
                            end_at=end_at,
                            crop=crop)
    # Start ocr Processor
    logger.info("Readying OCR Processor")
    ocr_proc = FrameOcrProcessor()
    logger.info("OCR REady...")
    ocr_pin = ocr_proc.run()
    ocr_pin.send(None)
    outf:io.IOBase|None = None
    html_output = output.suffix  == ".html" if output else False
    parquet_output = output.suffix == ".parquet" if output else False
    if html_output:
        root,body = FrameText.start_page()
    elif parquet_output:
        df = None
    if html_output and output:
        outf = open(output,"w")
    print("Output -> ",output)
    try:
        for frame_no,f in enumerate(proc.run()):
            ft = ocr_pin.send(f)
            if ft is not None:
                if parquet_output:
                    if df is None:
                        df = ft.to_df(frame_number=frame_no)
                        print("Got ->",df)
                    else:
                        df =  pd.concat([df,ft.to_df(frame_number=frame_no)])
                elif outf:
                    if html_output:
                        ft.render_page_block(body,frame_no)
                    else:
                        outf.write(f"Frame[{ft.timestamp}]========\n")
                        outf.write(ft.text_content() + "\n")
                else:
                    print(ft.text_content())
    finally:
        if outf:
            if html_output:
                outf.truncate()
                outf.seek(0)
                outf.write(ET.tostring(root,encoding="unicode", method="xml"))
        elif parquet_output:
            if df is not None:
                print("Writing ->",output)
                df.to_parquet(output)
            else:
                print("Not Writing OUt ->",output)

if __name__ == "__main__":
    app()
