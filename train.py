import torch
from torch.utils.data import DataLoader
import timm
from datasets.dataset import NPY_datasets
from tensorboardX import SummaryWriter
from models.wmsm.wmsm import WMSM

from engine import *
import os
import sys
import numpy as np

from utils import *
from configs.config_setting import setting_config
from sklearn.model_selection import KFold

import warnings
warnings.filterwarnings("ignore")


def main(config, return_test_metrics=False):

    print('#----------Creating logger----------#')
    sys.path.append(config.work_dir + '/')
    log_dir = os.path.join(config.work_dir, 'log')
    checkpoint_dir = os.path.join(config.work_dir, 'checkpoints')
    resume_model = os.path.join(checkpoint_dir, 'latest.pth')
    outputs = os.path.join(config.work_dir, 'outputs')
    if not os.path.exists(checkpoint_dir):
        os.makedirs(checkpoint_dir)
    if not os.path.exists(outputs):
        os.makedirs(outputs)

    global logger
    logger_name = 'train_' + os.path.basename(os.path.normpath(config.work_dir))
    logger = get_logger(logger_name, log_dir)
    global writer
    writer = SummaryWriter(config.work_dir + 'summary')

    log_config_info(config, logger)


    print('#----------GPU init----------#')
    os.environ["CUDA_VISIBLE_DEVICES"] = config.gpu_id
    set_seed(config.seed)
    torch.cuda.empty_cache()


    print('#----------Preparing 5-Fold Dataset----------#')
    base_train_dataset = NPY_datasets(config.data_path, config, train=True)
    base_val_dataset = NPY_datasets(config.data_path, config, train=False)
    all_data = base_train_dataset.data + base_val_dataset.data
    total_samples = len(all_data)
    
    kf = KFold(n_splits=5, shuffle=True, random_state=config.seed)
    folds_indices = list(kf.split(np.zeros(total_samples)))
    
    current_fold = int(os.environ.get('WMSM_FOLD', getattr(config, 'fold', 0)))
    assert 0 <= current_fold < 5, "config.fold 必须在 0 到 4 之间！"
    
    train_and_val_idx, test_idx = folds_indices[current_fold]
    
    val_split_num = len(train_and_val_idx) // 8
    train_idx = train_and_val_idx[:-val_split_num]  
    val_idx = train_and_val_idx[-val_split_num:]    
    
    log_info = (f'>>> 5-Fold Cross-Validation | Running Fold 【{current_fold}】:\n'
                f'>>> Total={total_samples} | Train(70%)={len(train_idx)} | '
                f'Val(10%)={len(val_idx)} | Test(20%)={len(test_idx)}')
    print(log_info)
    logger.info(log_info)

    train_data_list = [all_data[i] for i in train_idx]
    val_data_list = [all_data[i] for i in val_idx]
    test_data_list = [all_data[i] for i in test_idx]
    
    train_dataset = NPY_datasets(config.data_path, config, train=True)
    train_dataset.data = train_data_list
    
    val_dataset = NPY_datasets(config.data_path, config, train=False)
    val_dataset.data = val_data_list
    
    test_dataset = NPY_datasets(config.data_path, config, train=False)
    test_dataset.data = test_data_list

    train_loader = DataLoader(train_dataset,
                                batch_size=config.batch_size, 
                                shuffle=True,
                                pin_memory=True,
                                num_workers=config.num_workers)
    val_loader = DataLoader(val_dataset,
                                batch_size=1,
                                shuffle=False,
                                pin_memory=True, 
                                num_workers=config.num_workers,
                                drop_last=True)
    test_loader = DataLoader(test_dataset,
                                batch_size=1,
                                shuffle=False,
                                pin_memory=True, 
                                num_workers=config.num_workers,
                                drop_last=True)


    print('#----------Prepareing Model----------#')
    model_cfg = config.model_config
    if config.network == 'wmsm':
        model = WMSM(
            num_classes=model_cfg['num_classes'],
            input_channels=model_cfg['input_channels'],
            depths=model_cfg['depths'],
            depths_decoder=model_cfg['depths_decoder'],
            drop_path_rate=model_cfg['drop_path_rate'],
            load_ckpt_path=model_cfg['load_ckpt_path'],
        )
        model.load_from()
        
    else:
        raise Exception('network in not right!')
    
    model = model.cuda()

    cal_params_flops(model, 256, logger)


    print('#----------Prepareing loss, opt, sch and amp----------#')
    criterion = config.criterion
    optimizer = get_optimizer(config, model)
    scheduler = get_scheduler(config, optimizer)


    print('#----------Training----------#')
    min_loss = 999
    start_epoch = 1
    min_epoch = 1

    if config.only_test_and_save_figs:
        checkpoint = torch.load(config.best_ckpt_path, map_location=torch.device('cpu'))
        model.load_state_dict(checkpoint)
        config.work_dir = config.img_save_path
        if not os.path.exists(config.work_dir + 'outputs/'):
            os.makedirs(config.work_dir + 'outputs/')
        loss = test_one_epoch(
                test_loader,  
                model,
                criterion,
                logger,
                config,
                return_metrics=return_test_metrics,
            )
        writer.close()
        return loss


    if os.path.exists(resume_model):
        print('#----------Resume Model and Other params----------#')
        checkpoint = torch.load(resume_model, map_location=torch.device('cpu'))
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        saved_epoch = checkpoint['epoch']
        start_epoch += saved_epoch
        min_loss, min_epoch, loss = checkpoint['min_loss'], checkpoint['min_epoch'], checkpoint['loss']

        log_info = f'resuming model from {resume_model}. resume_epoch: {saved_epoch}, min_loss: {min_loss:.4f}, min_epoch: {min_epoch}, loss: {loss:.4f}'
        logger.info(log_info)


    step = 0
    print('#----------Training----------#')
    for epoch in range(start_epoch, config.epochs + 1):

        torch.cuda.empty_cache()

        step = train_one_epoch(
            train_loader,
            model,
            criterion,
            optimizer,
            scheduler,
            epoch,
            step,
            logger,
            config,
            writer
        )

        loss = val_one_epoch(
                val_loader,  
                model,
                criterion,
                epoch,
                logger,
                config
            )

        if loss < min_loss:
            torch.save(model.state_dict(), os.path.join(checkpoint_dir, 'best.pth'))
            min_loss = loss
            min_epoch = epoch

        torch.save(
            {
                'epoch': epoch,
                'min_loss': min_loss,
                'min_epoch': min_epoch,
                'loss': loss,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
            }, os.path.join(checkpoint_dir, 'latest.pth')) 

    if os.path.exists(os.path.join(checkpoint_dir, 'best.pth')):
        print('#----------Testing----------#')
        best_weight = torch.load(config.work_dir + 'checkpoints/best.pth', map_location=torch.device('cpu'))
        model.load_state_dict(best_weight)
        loss = test_one_epoch(
                test_loader,  
                model,
                criterion,
                logger,
                config,
                return_metrics=return_test_metrics,
            )
        writer.close()
        return loss


if __name__ == '__main__':
    config = setting_config
    main(config)
