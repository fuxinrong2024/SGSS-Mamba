from torchvision import transforms
from utils import *
from datetime import datetime

class setting_config:
    """
    The unified config of training setting for both ISIC and PH2 datasets.
    """

    network = 'wmsm'
    
    datasets = 'isic17' 
    fold = 1  

    if datasets == 'isic18':
        data_path = './data/isic2018/'
    elif datasets == 'isic17':
        data_path = './data/isic2017/'
    elif datasets == 'PH2':
        data_path = './data/PH2/'
    else:
        raise Exception('datasets is not right!')


    batch_size = 32          
    val_interval = 30
    
    model_config = {
        'num_classes': 1,
        'input_channels': 3,
        'depths': [2, 2, 2, 2],
        'depths_decoder': [2, 2, 2, 1],
        'drop_path_rate': 0.3,
        'load_ckpt_path': './pre_trained_weights/vmamba_small_e238_ema.pth',
    }

    criterion = BceDiceLoss(wb=1, wd=1)
    pretrained_path = './pre_trained/'
    num_classes = 1
    input_size_h = 256
    input_size_w = 256
    input_channels = 3
    distributed = False
    local_rank = -1
    num_workers = 0
    seed = 42
    world_size = None
    rank = None
    amp = False
    gpu_id = '0'
    epochs = 300

    # Repeated training settings used by Tr.py.
    repeat_train_epochs = 40
    repeat_stop_miou = 0.80
    repeat_max_runs = None

    work_dir = 'results/' + network + '_' + datasets + '_' + datetime.now().strftime('%A_%d_%B_%Y_%Hh_%Mm_%Ss') + '/'

    print_interval = 20
    save_interval = 5
    threshold = 0.5
    only_test_and_save_figs = False
    best_ckpt_path = 'results/wmsm_isic17_Monday_06_July_2026_15h_47m_41s/checkpoints/best.pth'  
    img_save_path = 'PATH_TO_SAVE_IMAGES'

    train_transformer = transforms.Compose([
        myNormalize(datasets, train=True),
        myToTensor(),
        myRandomHorizontalFlip(p=0.5),
        myRandomVerticalFlip(p=0.5),
        myRandomRotation(p=0.5, degree=[0, 360]),
        myResize(input_size_h, input_size_w)
    ])
    
    test_transformer = transforms.Compose([
        myNormalize(datasets, train=False),
        myToTensor(),
        myResize(input_size_h, input_size_w)
    ])

    opt = 'AdamW'
    assert opt in ['Adadelta', 'Adagrad', 'Adam', 'AdamW', 'Adamax', 'ASGD', 'RMSprop', 'Rprop', 'SGD'], 'Unsupported optimizer!'
    
    if opt == 'AdamW':
        lr = 0.001
        betas = (0.9, 0.999)
        eps = 1e-8
        weight_decay = 1e-2
        amsgrad = False

    sch = 'CosineAnnealingLR'
    if sch == 'CosineAnnealingLR':
        T_max = 50
        eta_min = 0.00001
        last_epoch = -1
