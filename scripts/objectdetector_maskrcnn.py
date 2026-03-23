"""                            
@name: 
@description:                  

@author: Christopher Brittin   
@email: "cabrittin"+ <at>+ "gmail"+ "."+ "com"
@date: 2019-12-05              
"""
import sys
import os
from configparser import ConfigParser,ExtendedInterpolation
import argparse
from inspect import getmembers,isfunction
import numpy as np
import time
from tqdm import tqdm
from natsort import natsorted
import glob

import matplotlib.pyplot as plt
import matplotlib.patches as patches

import torch
from torch.utils.data import DataLoader
import torch.nn as nn
#from torchvision import transforms as T
from torchvision.transforms import v2 as T
import torchvision
from embryo_detection._training.engine import train_one_epoch,evaluate
from torchvision import tv_tensors
from torchvision.transforms.v2 import functional as F

from embryo_detection import cfg_parse
from embryo_detection.dataloader.data_ptrs import DPtrPath

## Modify as needed
from embryo_detection.pretrained import mask_faster_rcnn as pretrained_model

class ImageDataset(torch.utils.data.Dataset):
    def __init__(self,x_ptr:DPtrPath,y_ptr:DPtrPath,transforms=None):
        self.x_ptr = x_ptr
        self.y_ptr = y_ptr
        self.transforms = transforms
    
    def __getitem__(self, idx):
        #img = np.stack([np.load(self.x_ptr[idx])]*3,axis=-1)
        img = np.load(self.x_ptr[idx])
        #img = torch.as_tensor(np.load(self.x_ptr[idx]),dtype=torch.uint8)
        #img = torch.as_tensor(img,dtype=torch.uint8)
        ydat = np.load(self.y_ptr[idx])
        boxes = ydat['roi']
        mask = torch.from_numpy(ydat['mask'])
        
        labels = torch.ones((boxes.shape[0],), dtype=torch.int64)
        if 'label' in ydat: labels = torch.as_tensor(ydat['label'], dtype=torch.int64) 
        
        # instances are encoded as different colors
        obj_ids = torch.unique(mask)
        # first id is the background, so remove it
        obj_ids = obj_ids[1:]
        num_objs = len(obj_ids)
         
        masks = (mask == obj_ids[:,None, None]).to(dtype=torch.uint8)

        if boxes.shape[0] == 0: boxes = np.array([[0,0,0,0]])
        boxes = torch.as_tensor(boxes, dtype=torch.float32)
        area = (boxes[:, 3] - boxes[:, 1]) * (boxes[:, 2] - boxes[:, 0])    
        iscrowd = torch.zeros((boxes.shape[0],), dtype=torch.int64)
        #labels = torch.zeros((boxes.shape[0],), dtype=torch.int64)
        #image_id = torch.tensor([idx])
        
        img = tv_tensors.Image(img)

        image_id = idx
        target = {}
        target["boxes"] = tv_tensors.BoundingBoxes(boxes, format="XYXY", canvas_size=F.get_size(img))
        target["masks"] = tv_tensors.Mask(masks)
        target["labels"] = labels
        target["image_id"] = image_id
        target["area"] = area
        target["iscrowd"] = iscrowd
        target["image_id"] = image_id
        
        if self.transforms is not None:
            img, target = self.transforms(img, target)

        return img,target

    def __len__(self):
        return len(self.x_ptr)

def get_transform():
    transforms = []
    transforms.append(T.ToDtype(torch.float, scale=True))
    transforms.append(T.ToPureTensor())
    return T.Compose(transforms)

def collate_fn(batch):
    return tuple(zip(*batch))

def train(args):
    cfg = cfg_parse.load(args.ini) 
    
    transform = get_transform()
     

    dataset = ImageDataset(DPtrPath(cfg_parse.train_x(cfg)),
                           DPtrPath(cfg_parse.train_y(cfg)),
                           transforms=transform)
    
    dataset_test = ImageDataset(DPtrPath(cfg_parse.test_x(cfg)),
                                DPtrPath(cfg_parse.test_y(cfg)),
                                transforms=transform)

    num_classes = cfg_parse.num_classes(cfg)
    model = pretrained_model(num_classes)
 
    ## Mostly boiler plate code beyond here ##

    dl = torch.utils.data.DataLoader(dataset, 
                                     batch_size=args.batch_size,
                                     shuffle=True,
                                     num_workers=args.num_workers,
                                     collate_fn=collate_fn)

    dl_test = torch.utils.data.DataLoader(dataset_test,
                                          batch_size=args.batch_size,
                                          shuffle=False,
                                          num_workers=args.num_workers,
                                          collate_fn=collate_fn)
    
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    print("We use the following device: ", device)
    model.to(device)

    # construct an optimizer
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=0.005,
                                momentum=0.9, weight_decay=0.0005)

    # and a learning rate scheduler which decreases the learning rate by
    # 10x every 3 epochs
    lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer,
                                                   step_size=3,
                                                   gamma=0.1)
    num_epochs = args.num_epochs
    
    for epoch in range(num_epochs):
        # training for one epoch
        train_one_epoch(model, optimizer, dl, device, epoch, print_freq=10)
        # update the learning rate
        lr_scheduler.step()
        # evaluate on the test dataset
        evaluate(model, dl_test, device=device)
    
    torch.save(model.state_dict(), cfg_parse.model_path(cfg))
    print(f'Saved model to {cfg_parse.model_path(cfg)}')

def viz(args):
    cfg = cfg_parse.load(args.ini)
    print(cfg_parse.train_x(cfg))
    dptr = ImageDataset(DPtrPath(cfg_parse.train_x(cfg)),DPtrPath(cfg_parse.train_y(cfg)))
    img,target = dptr[0]
    boxes = target["boxes"]
    fig,ax = plt.subplots(1,1)
    ax.imshow(np.squeeze(img),cmap='gray')
    for i in range(len(boxes)):
        box = boxes[i,:]
        x, y, width, height  = box[0], box[1], abs(box[2]-box[0]), abs(box[3]-box[1])
        rect = patches.Rectangle((x, y),
                         width, height,
                         linewidth = 1,
                         edgecolor = 'r',
                         facecolor = 'none')
        ax.add_patch(rect)

    plt.show()

if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)

    parser.add_argument('mode',
                        action = 'store',
                        choices = [t for (t,o) in getmembers(sys.modules[__name__]) if isfunction(o)],
                        help = 'Function call')
    
    parser.add_argument('ini',
                        action = 'store',
                        help = 'Path to data ini file')
    

    parser.add_argument('--gpu',
                        action = 'store',
                        dest= 'gpu',
                        required = False,
                        default = -1,
                        type = int,
                        help = "GPU number" 
                        )
    
    parser.add_argument('--batch_size',
                        action = 'store',
                        dest= 'batch_size',
                        required = False,
                        default = 5,
                        type = int,
                        help = "Batch size for training" 
                        )
    
    parser.add_argument('-n','--num_workers',
                        action = 'store',
                        dest= 'num_workers',
                        required = False,
                        default = 4,
                        type = int,
                        help = "Number of cpu workers for training" 
                        )
    
    parser.add_argument('-e','--num_epochs',
                        action = 'store',
                        dest= 'num_epochs',
                        required = False,
                        default = 5,
                        type = int,
                        help = "Number of training epochs" 
                        )
    
    args = parser.parse_args()
    eval(args.mode + '(args)')


