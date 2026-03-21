"""
@name: somenets.dataloader.data_ptrs.py                       
@description:                  
    Module for loading path pointers to data 

@author: Christopher Brittin   
@email: "cabrittin"+ <at>+ "gmail"+ "."+ "com"
@date: 2019-12-05              
"""

import os
from natsort import natsorted
import glob
#from pycsvparser import read,write

class DPtrPath:
    def __init__(self,dir_path):
        self.data = natsorted([f for f in glob.iglob(f"{dir_path}/*")])
    
    def __getitem__(self,idx):
        return self.data[idx]
    
    def __len__(self):
        return len(self.data)


def _image_and_label(func):
    def inner(cfg):
        img_path,label_path = func(cfg)
        imgs = []
        labels = []
        for row in read.into_list(label_path,multi_dim=True):
            imgs.append(os.path.join(img_path,row[0]))
            labels.append(float(row[cfg.LABEL_INDEX]))
        return imgs,labels
    return inner

@_image_and_label
def train_image_and_label(cfg):
    return cfg.TRAIN_PATH,cfg.TRAIN_LABELS

@_image_and_label
def test_image_and_label(cfg):
    return cfg.TEST_PATH,cfg.TEST_LABELS

def _image_and_image(func):
    def inner(cfg):
        img_x,img_y = func(cfg)
        
        s_img_x = natsorted([f for f in glob.iglob(f'{img_x}/*')])
        s_img_y = natsorted([f for f in glob.iglob(f'{img_y}/*')])
        
        return s_img_x,s_img_y

    return inner

@_image_and_image
def train_image_and_image(cfg):
    return cfg.TRAIN_PATH_X,cfg.TRAIN_PATH_Y

@_image_and_image
def test_image_and_image(cfg):
    return cfg.TEST_PATH_X,cfg.TEST_PATH_Y


