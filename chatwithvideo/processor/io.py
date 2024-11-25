from typing import Optional,Any

from dataclasses import dataclass
from pydantic import BaseModel,StrictInt

import numpy as np



class Rect(BaseModel):
    """
    A rectangle
    """
    x:StrictInt|float
    y:StrictInt|float
    width:StrictInt|float
    height:StrictInt|float

    def __init__(self,x,y,width,height):
        def parse(v:Any):
            match v:
                case int()|float():
                    return v
                case str():
                    if "." not in v:
                        return int(v)
            return v;

            
        super(Rect,self).__init__(x=parse(x),y=parse(y),width=parse(width),height=parse(height))

    def resolve(self,width:int,height:int):
        def scale(v:int|float,size:int):
            match v:
                case float(): return int(v * size)
                case _: return v
        return Rect(x = scale(self.x,width),y=scale(self.y,height),
                    width=scale(self.width,width),
                    height=scale(self.height,height))

    @staticmethod
    def parse(value:Any):
        match value:
            case str():
                return Rect(*value.split(","))
            case ( int()|float() as w, int()|float() as h):
                return Rect(0,0,int(w),int(h))
            case (x,y,w,h):
                for p in [x,y,w,h]:
                    match p:
                        case int()|float():
                            pass
                        case _:
                            assert False,"Input is int or float"
                return Rect(x,y,w,h)




@dataclass
class VideoFrame:
    data:np.ndarray
    timestamp:float # seconds  
    frame_number:int




__all__ = ["Rect","VideoFrame"]
