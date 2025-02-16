"""                            
@name: cfg_parse.py 
@description:                  
    Module for parsing the config file

@author: Christopher Brittin   
@email: "cabrittin"+ <at>+ "gmail"+ "."+ "com"
@date: 2019-12-05              
"""
from configparser import ConfigParser,ExtendedInterpolation

def load(ini:str) -> ConfigParser:
    cfg = ConfigParser(interpolation=ExtendedInterpolation())
    cfg.read(ini)
    return cfg
 
def train_x(cfg:ConfigParser) -> str:
    return cfg['structure']['train_x']

def train_y(cfg:ConfigParser) -> str:
    return cfg['structure']['train_y']

def test_x(cfg:ConfigParser) -> str:
    return cfg['structure']['test_x']

def test_y(cfg:ConfigParser) -> str:
    return cfg['structure']['test_y']

def model_path(cfg:ConfigParser) -> str:
    return cfg['archive']['model']

def num_classes(cfg:ConfigParser) -> int:
    return cfg.getint('description','num_classes')

