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

def model_path(cfg:ConfigParser, weights_only=True) -> str:
    if weights_only: 
        return cfg['archive']['model']
    else:
        return cfg['archive']['model_all']

def pretrained_model_path(cfg:ConfigParser) -> str:
    return cfg['archive']['pretrained_model']


def num_classes(cfg:ConfigParser) -> int:
    return cfg.getint('description','num_classes')

def type_conversion(cfg:ConfigParser) -> dict:
    _cfg = {}  
    for k,v in cfg.items():
        _cfg[k] = v 
        if is_int(v):
            _cfg[k] = int(v)
        elif is_float(v):
            _cfg[k] = float(v)
        elif is_bool(v):
            _cfg[k] = eval(v)
    return _cfg

def is_int(element: any) -> bool:
    try:
        int(element)
        return True
    except ValueError:
        return False

def is_float(element: any) -> bool:
    try:
        float(element)
        return True
    except ValueError:
        return False

def is_bool(element: any) -> bool:
    return (element in ['True','False'])
