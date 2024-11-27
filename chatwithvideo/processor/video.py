from typing import Any
from pathlib import Path
from dataclasses import dataclass

from loguru import logger
import ffmpeg

from .io import Rect,VideoFrame
import numpy as np
from imgcat import imgcat
from PIL import Image, ImageOps


@dataclass
class VideoFrameReader:
    """
    Video Frame Reader that will take a file a
    """
    file:Path
    interval:int = 1
    crop:Rect|None = None
    limit:int = 5000000
    delta_fraction:float = 0.10
    preview:bool = False
    start_at:str|None = None
    end_at:str|None = None
    
    def run(self):
        """
        Start Processing Video Stream
        """
        probe = ffmpeg.probe(self.file)
        video_stream = next((stream for stream in probe['streams'] if stream['codec_type'] == 'video'), None)
        width = int(video_stream['width'])
        height = int(video_stream['height'])
        logger.info(f"Video Size -> {width}x{height}")
        opts:dict[str,Any] = {"vsync":0} 
        if self.start_at:
            opts["ss"] = self.start_at
        if self.end_at:
            opts["to"] = self.end_at

        # Extract 1 frame per second
        pipeline =( ffmpeg.input(self.file,r=1,**opts) 
                   #.filter("select","not(mod(n,24))")
                 )
        if self.crop:
            # Resolve the width and height  using th eactual video size information
            crop = self.crop.resolve(width,height)
            logger.info("Crop Sizing -> {} -> {}",self.crop,crop)
            pipeline = pipeline.crop(crop.x,crop.y,crop.width,crop.height)
            width = int(crop.width)
            height = int(crop.height)

        frame_size=width*height
        
        pipeline = pipeline.output('pipe:',format='rawvideo',pix_fmt='gray')
        frames = pipeline.run_async(pipe_stdout=True)
        frame_number = 0;
        lastframe =  None
        start_timestamp = 0  # start time of the input video
        in_framerate = 1 # number of frames per second from input 
        try:
            for frame_number in range(0,self.limit):
                in_bytes= frames.stdout.read(int(frame_size))
                if not in_bytes:
                    logger.info("No bytes")
                    break
                frame = np.frombuffer(in_bytes,np.uint8)
                delta_sum=None
                delta_pixels = None 
                delta_frac = 0.0 
                try:
                    frame = frame.reshape(width,height) 
                    if lastframe is not None:
                        diffpixels = frame - lastframe
                        delta_sum =diffpixels.sum()
                        delta_pixels =(diffpixels != 0).sum()
                        delta_frac =delta_pixels/frame_size
                        if delta_sum  == 0:
                            #print("\rNoDelta|")
                            continue
                        if delta_frac < self.delta_fraction:
                            #logger.debug("\rNot enough change  < {} |",delta_frac)
                            continue
                        # Want the grayscale  image
                        yield VideoFrame(data=frame,timestamp=start_timestamp +in_framerate*frame_number,
                                         frame_number=frame_number)
                        if self.preview:
                            img =Image.frombytes("L",(width,height),in_bytes)
                            imgcat(img)
                        lastframe =  frame
                    else:
                        yield VideoFrame(data=frame,timestamp=start_timestamp+in_framerate*frame_number,
                                         frame_number=frame_number)
                finally:
                    if lastframe is None:
                        lastframe = frame
                logger.info(f"Frame -> {frame_number}[{delta_sum} <> {delta_pixels} <> {delta_frac*100}]")
        finally:
            frames.stdout.close()
            logger.info("Last Framer Number ->{}",frame_number)
            
