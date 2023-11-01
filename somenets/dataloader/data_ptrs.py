"""
@name: somenets.dataloader.data_ptrs.py                       
@description:                  
    Module for loading path pointers to data 

@author: Christopher Brittin   
@email: "cabrittin"+ <at>+ "gmail"+ "."+ "com"
@date: 2019-12-05              
"""

import os

from pycsvparser import read,write


def _image_and_label(func):
    def inner(cfg):
        img_path,label_path = func(cfg)
        imgs = []
        labels = []
        for (k,v) in read.into_list(label_path,multi_dim=True):
            imgs.append(os.path.join(img_path,k))
            labels.append(float(v))
        return imgs,labels
    return inner

@_image_and_label
def train_image_and_label(cfg):
    return cfg.TRAIN_PATH,cfg.TRAIN_LABELS

@_image_and_label
def test_image_and_label(cfg):
    return cfg.TEST_PATH,cfg.TEST_LABELS


