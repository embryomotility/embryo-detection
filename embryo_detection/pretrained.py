"""                            
@name: somenets.pretrained.py
@description:                  
    Module for generating pretrained models

@author: Christopher Brittin   
@email: "cabrittin"+ <at>+ "gmail"+ "."+ "com"
@date: 2019-12-05              
"""

from .model import build_model

def mask_faster_rcnn(num_classes, hidden_layer=256):
    return build_model(num_classes, hidden_layer)


