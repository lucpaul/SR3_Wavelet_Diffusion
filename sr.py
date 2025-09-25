import torch
import data as Data
import model as Model
import argparse
import logging
import core.logger as Logger
import core.metrics as Metrics
from core.wandb_logger import WandbLogger
from torch.utils.tensorboard import SummaryWriter
import os
import numpy as np
import tifffile
from data.util import adaptive_instance_normalization
import csv

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('-c', '--config', type=str, default='config/sr_sr3_16_128.json',
                        help='JSON file for configuration')
    parser.add_argument('-p', '--phase', type=str, choices=['train', 'val'],
                        help='Run either train(training) or val(generation)', default='train')
    parser.add_argument('-gpu', '--gpu_ids', type=str, default=None)
    parser.add_argument('-debug', '-d', action='store_true')
    parser.add_argument('-enable_wandb', action='store_true')
    parser.add_argument('-log_wandb_ckpt', action='store_true')
    parser.add_argument('-log_eval', action='store_true')

    # parse configs
    args = parser.parse_args()
    opt = Logger.parse(args)
    # Convert to NoneDict, which return None for missing key.
    opt = Logger.dict_to_nonedict(opt)

    # logging
    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.benchmark = True

    Logger.setup_logger(None, opt['path']['log'],
                        'train', level=logging.INFO, screen=True)
    Logger.setup_logger('val', opt['path']['log'], 'val', level=logging.INFO)
    logger = logging.getLogger('base')
    logger.info(Logger.dict2str(opt))
    tb_logger = SummaryWriter(log_dir=os.path.join(opt['path']['tb_logger'], opt['name']))

    # Initialize WandbLogger
    if opt['enable_wandb']:
        import wandb
        wandb_logger = WandbLogger(opt)
        wandb.define_metric('validation/val_step')
        wandb.define_metric('epoch')
        wandb.define_metric("validation/*", step_metric="val_step")
        val_step = 0
    else:
        wandb_logger = None

    # dataset
    for phase, dataset_opt in opt['datasets'].items():
        if phase == 'train' and args.phase != 'val':
            train_set = Data.create_dataset(dataset_opt, phase)
            train_loader = Data.create_dataloader(train_set, dataset_opt, phase)
        elif phase == 'val':
            dataset_opt["data_len"] = -1
            dataset_opt["batch_size"] = 8 ### We need to test if the evaluation works smoothly with other batch sizes
            val_set = Data.create_dataset(dataset_opt, phase)
            val_loader = Data.create_dataloader(val_set, dataset_opt, phase)
    logger.info('Initial Dataset Finished')

    # model
    diffusion = Model.create_model(opt)
    logger.info('Initial Model Finished')

    # Train
    current_step = diffusion.begin_step
    current_epoch = diffusion.begin_epoch
    n_iter = opt['train']['n_iter']

    if opt['path']['resume_state']:
        logger.info('Resuming training from epoch: {}, iter: {}.'.format(
            current_epoch, current_step))

    diffusion.set_new_noise_schedule(
        opt['model']['beta_schedule'][opt['phase']], schedule_phase=opt['phase'])
    torch.manual_seed(42)
    best_psnr = 0
    best_checkpoint = ""
    best_opt_checkpoint = ""
    if opt['phase'] == 'train':
        while current_step < n_iter:
            current_epoch += 1
            for _, train_data in enumerate(train_loader):
                current_step += 1
                if current_step > n_iter:
                    break
                diffusion.feed_data(train_data)
                diffusion.optimize_parameters()
                #diffusion.scheduler.step(current_step) # For pytorch cosine scheduler
                diffusion.scheduler.step() # For custom scheduler with warmup and decay
                tb_logger.add_scalar('LR',float(diffusion.scheduler.optimizer.param_groups[0]['lr']),current_step)
                # log
                if current_step % opt['train']['print_freq'] == 0:
                    logs = diffusion.get_current_log()
                    lr = diffusion.scheduler.optimizer.param_groups[0]['lr']
                    message = '<epoch:{:3d}, iter:{:8,d}, lr:{:8,f}> '.format(
                        current_epoch, current_step, lr)
                    for k, v in logs.items():
                        message += '{:s}: {:.4e} '.format(k, v)
                        tb_logger.add_scalar(k, v, current_step)
                    logger.info(message)
                    if wandb_logger:
                        wandb_logger.log_metrics(logs)

                # validation
                if current_step % opt['train']['val_freq'] == 0:
                    avg_psnr = 0.0
                    lpips_score = 0.0
                    clip_score = 0.0
                    idx = 0
                    result_path = '{}/{}'.format(opt['path']['results'], current_epoch)
                    os.makedirs(result_path, exist_ok=True)

                    diffusion.set_new_noise_schedule(opt['model']['beta_schedule']['val'], schedule_phase='val')
                    for _,  val_data in enumerate(val_loader):
                        idx += 1
                        diffusion.feed_data(val_data)
                        
                        diffusion.test(continous=False)
                        visuals = diffusion.get_current_visuals()

                        sr_img = adaptive_instance_normalization(visuals['SR'], visuals['LR'])
                        
                        hr_img = visuals['HR']  # uint8
                        lr_img = visuals['LR']  # uint8
                        fake_img = visuals['INF']  # uint8
                        
                        sr_img_plot = Metrics.tensor2img(sr_img, min_max=(0,1))# sr_img)#visuals['SR'])  # uint8
                        hr_img_plot = Metrics.tensor2img(hr_img, min_max=(0,1))  # uint8
                        #lr_img_plot = Metrics.tensor2img(lr_img, min_max=(0,1))  # uint8
                        fake_img_plot = Metrics.tensor2img(fake_img, min_max=(0,1))  # uint8
                        hr_img_plot = hr_img_plot[:,-390:,-390:]
                        sr_img_plot = sr_img_plot[:,-390:,-390:]
                        fake_img_plot = fake_img_plot[:,-390:,-390:]
                        
                        hr_img_plot=np.transpose(hr_img_plot, axes=(1,2,0))
                        sr_img_plot=np.transpose(sr_img_plot, axes=(1,2,0))
                        fake_img_plot=np.transpose(fake_img_plot, axes=(1,2,0))
                        # generation

                        hr_img_plot_RGB = np.clip(255*hr_img_plot[:,:,0:3], 0, 255)
                        sr_img_plot_RGB = np.clip(255*sr_img_plot[:,:,0:3], 0, 255)
                        fake_img_plot_RGB = np.clip(255*fake_img_plot[:,:,0:3], 0, 255)

                        img_RGB = np.concatenate((hr_img_plot_RGB, sr_img_plot_RGB, fake_img_plot_RGB), axis=1)

                        hr_img_plot_GBN = np.clip(255*hr_img_plot[:,:,1:4], 0, 255)
                        sr_img_plot_GBN = np.clip(255*sr_img_plot[:,:,1:4], 0, 255)
                        fake_img_plot_GBN = np.clip(255*fake_img_plot[:,:,1:4], 0, 255)

                        img_GBN = np.concatenate((hr_img_plot_GBN, sr_img_plot_GBN, fake_img_plot_GBN), axis=1)

                        plot_img_full = np.concatenate((img_RGB, img_GBN), axis=0)

                        plot_img_full = np.transpose(plot_img_full, [2, 0, 1])

                        tb_logger.add_image(
                            'Iter_{}'.format(current_step),
                            plot_img_full,
                            idx)
                            #dataformats="NCHW")

                        avg_psnr += Metrics.calculate_psnr(sr_img, hr_img)[0]

                        for i in range(sr_img.shape[0]):
                            clip_score += Metrics.calculate_clipscore(sr_img[i], hr_img[i], "clip-ViT-B/16")
                            lpips_score += Metrics.calculate_lpips(sr_img[i], hr_img[i], "vgg")

                        if wandb_logger:
                            wandb_logger.log_image(f'validation_{idx}', np.concatenate((fake_img, sr_img, hr_img), axis=1))

                    avg_psnr = avg_psnr / idx
                    lpips_score = lpips_score / (idx * 8)
                    clip_score = clip_score / (idx * 8)

                    diffusion.set_new_noise_schedule(opt['model']['beta_schedule']['train'], schedule_phase='train')
                    # log
                    logger.info('# Validation # PSNR: {:.4e} # CLIPScore: {:.4e} # LPIPS: {:.4e}'.format(avg_psnr, clip_score, lpips_score))
                    logger_val = logging.getLogger('val')  # validation logger
                    logger_val.info('<epoch:{:3d}, iter:{:8,d}> psnr: {:.4e}'.format(current_epoch, current_step, avg_psnr))
                    
                    if avg_psnr > best_psnr:
                        diffusion.save_network(current_epoch, current_step, best_ckp=True)
                        logger.info('# Saving New Best model checkpoint at epoch {:3d}, iter {:8,d}'.format(current_epoch, current_step))
                        if os.path.exists(best_checkpoint):
                            os.remove(best_checkpoint)
                        if os.path.exists(best_opt_checkpoint):
                            os.remove(best_opt_checkpoint)
                        best_checkpoint = os.path.join(opt["path"]["checkpoint"], opt["name"]+'_I{}_E{}_best_gen.pth'.format(current_step, current_epoch))
                        best_opt_checkpoint = os.path.join(opt['path']['checkpoint'], opt["name"]+'_I{}_E{}_best_opt.pth'.format(current_step, current_epoch))
                        best_psnr = avg_psnr                    
                    
                    # tensorboard logger
                    tb_logger.add_scalar('psnr', avg_psnr, current_step)
                    tb_logger.add_scalars('perceptual-metrics', {"LPIPS":lpips_score, "CLIPScore":clip_score}, current_step)

                    
                    if wandb_logger:
                        wandb_logger.log_metrics({
                            'validation/val_psnr': avg_psnr,
                            'validation/val_step': val_step
                        })
                        val_step += 1
                    


                if current_step % opt['train']['save_checkpoint_freq'] == 0:
                    logger.info('Saving models and training states.')
                    diffusion.save_network(current_epoch, current_step)

                    if wandb_logger and opt['log_wandb_ckpt']:
                        wandb_logger.log_checkpoint(current_epoch, current_step)

            if wandb_logger:
                wandb_logger.log_metrics({'epoch': current_epoch-1})

        # save model
        logger.info('End of training.')
    else:
        logger.info('Begin Model Evaluation.')
        avg_psnr_sr = 0.0
        avg_ssim_sr = 0.0
        clip_score_sr = 0.0
        lpips_score_sr = 0.0

        avg_psnr_lr = 0.0
        avg_ssim_lr = 0.0
        clip_score_lr = 0.0
        lpips_score_lr = 0.0

        idx = 0
        result_path = '{}'.format(opt['path']['results'])
        os.makedirs(result_path, exist_ok=True)
        for _,  val_data in enumerate(val_loader):
            idx += 1

            sr_data_names = [os.path.basename(filename) for filename in val_data["SR_path"]]
            result_data_names = [os.path.join(result_path, os.path.basename(sr_file_name)) for sr_file_name in val_data["SR_path"]]

            diffusion.feed_data(val_data)
            diffusion.test(continous=False)
            visuals = diffusion.get_current_visuals()

            # For individual samples
            # sr_img = adaptive_instance_normalization(visuals['SR'][-1], visuals['LR'][0])

            # For bigger batch sizes

            sr_img = adaptive_instance_normalization(visuals['SR'], visuals['LR'])
            hr_img = visuals['HR'].cpu().numpy()
            lr_img = visuals['LR'].cpu().numpy()
            # print("SR image shape: ", sr_img.shape, "LR image shape: ", lr_img.shape)

            sr_img_mode = 'single'
            if sr_img_mode == 'single':

                sr_img = sr_img.cpu().numpy()#.clamp_(*min_max)  # clamp


                Metrics.save_img(sr_img, result_data_names)
            else:
                # grid img
                sr_img = Metrics.tensor2img(sr_img)  # uint8
 
                Metrics.save_img(sr_img, result_data_names)

            # generation

            # Calculate metrics between generated SR image and GT

            eval_psnr_sr, batch_psnrs_sr = Metrics.calculate_psnr(sr_img, hr_img)
            eval_ssim_sr, batch_ssims_sr = Metrics.calculate_ssim(np.transpose(sr_img, axes=(0, 2, 3, 1)), np.transpose(hr_img, axes=(0, 2, 3, 1)))

            eval_psnr_lr, batch_psnrs_lr = Metrics.calculate_psnr(lr_img, hr_img)
            eval_ssim_lr, batch_ssims_lr = Metrics.calculate_ssim(np.transpose(lr_img, axes=(0, 2, 3, 1)), np.transpose(hr_img, axes=(0, 2, 3, 1)))

            with open(os.path.join(opt["path"]["results"], "test_ssim_lr.csv"), "a") as my_csv_ssim_lr:
                wr_1 = csv.writer(my_csv_ssim_lr)
                wr_1.writerow(batch_ssims_lr)

            with open(os.path.join(opt["path"]["results"], "test_ssim_sr.csv"), "a") as my_csv_ssim_sr:
                wr_2 = csv.writer(my_csv_ssim_sr)
                wr_2.writerow(batch_ssims_sr)

            with open(os.path.join(opt["path"]["results"], "test_psnr_lr.csv"), "a") as my_csv_psnr_lr:
                wr_3 = csv.writer(my_csv_psnr_lr)
                wr_3.writerow(batch_psnrs_lr)

            with open(os.path.join(opt["path"]["results"], "test_psnr_sr.csv"), "a") as my_csv_psnr_sr:
                wr_4 = csv.writer(my_csv_psnr_sr)
                wr_4.writerow(batch_psnrs_sr)
            
            avg_psnr_sr += eval_psnr_sr
            avg_ssim_sr += eval_ssim_sr

            avg_psnr_lr += eval_psnr_lr
            avg_ssim_lr += eval_ssim_lr

            clip_score_batch_sr = 0.0
            lpips_score_batch_sr = 0.0
            
            clip_score_batch_lr = 0.0
            lpips_score_batch_lr = 0.0
            
            invalid_idx = 0
            for i in range(sr_img.shape[0]): # iterate through the batch

                # calculate a score per image and add before taking average of batch
                clip_score_sr = Metrics.calculate_clipscore(sr_img[i], hr_img[i], "clip-ViT-B/16")
                clip_score_batch_sr += clip_score_sr

                clip_score_lr = Metrics.calculate_clipscore(lr_img[i], hr_img[i], "clip-ViT-B/16")
                clip_score_batch_lr += clip_score_lr

                with open(os.path.join(opt["path"]["results"], "test_clip_lr.csv"), "a") as my_csv_clip_lr:
                    wr_5 = csv.writer(my_csv_clip_lr)
                    wr_5.writerow([clip_score_lr])

                with open(os.path.join(opt["path"]["results"], "test_clip_sr.csv"), "a") as my_csv_clip_sr:
                    wr_6 = csv.writer(my_csv_clip_sr)
                    wr_6.writerow([clip_score_sr])
                
                lpips_sr = Metrics.calculate_lpips(sr_img[i], hr_img[i], "vgg")
                lpips_lr = Metrics.calculate_lpips(lr_img[i], hr_img[i], "vgg")

                if lpips_lr is None or lpips_sr is None:
                    invalid_idx += 1
                    continue

                else:
                    print("LPIPS SR: ", lpips_sr, "LPIPS LR: ", lpips_lr)
                    lpips_score_batch_lr += lpips_lr
                    lpips_score_batch_sr += lpips_sr

                with open(os.path.join(opt["path"]["results"], "test_lpips_lr.csv"), "a") as my_csv_lpips_lr:
                    wr_7 = csv.writer(my_csv_lpips_lr)
                    wr_7.writerow([lpips_lr])

                with open(os.path.join(opt["path"]["results"], "test_lpips_sr.csv"), "a") as my_csv_lpips_sr:
                    wr_8 = csv.writer(my_csv_lpips_sr)
                    wr_8.writerow([lpips_sr])

            lpips_score_sr += lpips_score_batch_sr / (sr_img.shape[0] - invalid_idx) # 16 is the batch size here. Has to be changed if batch size is chosen differently.
            clip_score_sr += clip_score_batch_sr / sr_img.shape[0]

          # Calculate metrics between LR image and GT as baseline
            lpips_score_lr += lpips_score_batch_lr / (lr_img.shape[0] - invalid_idx) # 16 is the batch size here. Has to be changed if batch size is chosen differently.
            clip_score_lr += clip_score_batch_lr / lr_img.shape[0]

            print("SR vs HR: ", "PSNR: ", eval_psnr_sr, "SSIM: ", eval_ssim_sr, "LPIPS: ", lpips_score_batch_sr / (sr_img.shape[0] - invalid_idx), "CLIPScore: ", clip_score_batch_sr / sr_img.shape[0])
            print("LR vs HR: ", "PSNR: ", eval_psnr_lr, "SSIM: ", eval_ssim_lr, "LPIPS: ", lpips_score_batch_lr / (lr_img.shape[0] - invalid_idx), "CLIPScore: ", clip_score_batch_lr / lr_img.shape[0])

        avg_psnr_sr = avg_psnr_sr / idx
        avg_ssim_sr = avg_ssim_sr / idx

        clip_score_avg_sr = clip_score_sr / idx
        lpips_score_avg_sr = lpips_score_sr / idx

        avg_psnr_lr = avg_psnr_lr / idx
        avg_ssim_lr = avg_ssim_lr / idx

        clip_score_avg_lr = clip_score_lr / idx
        lpips_score_avg_lr = lpips_score_lr / idx

        # log
        logger.info('# Validation SR vs HR # PSNR: {:.4e}'.format(avg_psnr_sr))
        logger.info('# Validation SR vs HR # SSIM: {:.4e}'.format(avg_ssim_sr))
        logger.info('# Validation SR vs HR # CLIP: {:.4e}'.format(clip_score_avg_sr))
        logger.info('# Validation SR vs HR # LPIPS: {:.4e}'.format(lpips_score_avg_sr))

        logger.info('# Validation LR vs HR # PSNR: {:.4e}'.format(avg_psnr_lr))
        logger.info('# Validation LR vs HR # SSIM: {:.4e}'.format(avg_ssim_lr))
        logger.info('# Validation LR vs HR # CLIP: {:.4e}'.format(clip_score_avg_lr))
        logger.info('# Validation LR vs HR # LPIPS: {:.4e}'.format(lpips_score_avg_lr))

        logger_val = logging.getLogger('val')  # validation logger
        logger_val.info('<epoch:{:3d}, iter:{:8,d}> psnr: {:.4e}, ssim：{:.4e}'.format(current_epoch, current_step, avg_psnr, avg_ssim))