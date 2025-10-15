import argparse
import os
import torch

import modules.models  # registers your timm model via @register_model

from timm import create_model
from torchsummary import summary
from torchvision.transforms import transforms
from torch.optim.lr_scheduler import ReduceLROnPlateau

from modules.dataset import phosc_dataset
from modules.engine import train_one_epoch, accuracy_test
from modules.loss import PHOSCLoss


def get_args_parser():
    parser = argparse.ArgumentParser('Main', add_help=False)

    # Modes
    parser.add_argument('--mode', type=str, choices=['train', 'test', 'pass'], required=True,
                        help='train or test a model')

    # Model settings
    parser.add_argument('--name', type=str, help='Name of run')
    parser.add_argument('--model', type=str, required=True, help='Name of model (e.g., PHOSCnet_temporalpooling)')
    parser.add_argument('--pretrained_weights', type=str, help='path to pretrained weights (.pt)')

    # Dataset paths
    parser.add_argument('--train_csv', type=str, help='Train csv')
    parser.add_argument('--train_folder', type=str, help='Train root folder')
    parser.add_argument('--valid_csv', type=str, help='Valid csv')
    parser.add_argument('--valid_folder', type=str, help='Valid root folder')

    parser.add_argument('--test_csv_seen', type=str, help='Seen test csv')
    parser.add_argument('--test_folder_seen', type=str, help='Seen test root folder')
    parser.add_argument('--test_csv_unseen', type=str, help='Unseen test csv')
    parser.add_argument('--test_folder_unseen', type=str, help='Unseen test root folder')

    # Dataloader
    parser.add_argument('--batch_size', type=int, default=32, help='batch size')
    parser.add_argument('--num_workers', type=int, default=8, help='DataLoader workers')

    # Optimizer
    parser.add_argument('--lr', type=float, default=1e-4, help='learning rate')

    # Training
    parser.add_argument('--epochs', type=int, default=30, help='epochs')

    return parser


def main(args):
    print('Creating dataset...')

    # Build loaders based on mode
    validate_model = False
    data_loader_train = data_loader_valid = None
    data_loader_test_seen = data_loader_test_unseen = None

    if args.mode == 'train':
        dataset_train = phosc_dataset(args.train_csv, args.train_folder, transforms.ToTensor(), augment=True)
        data_loader_train = torch.utils.data.DataLoader(
            dataset_train,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            drop_last=False,
            shuffle=True
        )

        if args.valid_csv and args.valid_folder:
            validate_model = True
            dataset_valid = phosc_dataset(args.valid_csv, args.valid_folder, transforms.ToTensor(), augment=False)
            data_loader_valid = torch.utils.data.DataLoader(
                dataset_valid,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                drop_last=False,
                shuffle=False
            )

    elif args.mode == 'test':
        dataset_test_seen = phosc_dataset(args.test_csv_seen, args.test_folder_seen, transforms.ToTensor(), augment=False)
        data_loader_test_seen = torch.utils.data.DataLoader(
            dataset_test_seen,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            drop_last=False,
            shuffle=False
        )

        dataset_test_unseen = phosc_dataset(args.test_csv_unseen, args.test_folder_unseen, transforms.ToTensor(),augment=False)
        data_loader_test_unseen = torch.utils.data.DataLoader(
            dataset_test_unseen,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            drop_last=False,
            shuffle=False
        )

    # Device
    use_gpu = torch.cuda.is_available()
    print('Training on GPU:', use_gpu)
    device = torch.device('cuda' if use_gpu else 'cpu')

    # Model
    model = create_model(args.model).to(device)

    # Summary (always handy)
    summary(model, (3, 50, 250))

    # ---- inner helpers ----
    def training():
        os.makedirs(args.model, exist_ok=True)

        log_path = os.path.join(args.model, 'log.csv')
        if not os.path.exists(log_path):
            with open(log_path, 'w') as f:
                f.write('epoch,loss,acc\n')

        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=5e-5)

        # Scheduler: use accuracy (max) if validating, otherwise train loss (min)
        sched_mode = 'max' if validate_model else 'min'
        scheduler = ReduceLROnPlateau(
            opt,
            mode=sched_mode,
            factor=0.25,
            patience=5,
            threshold=1e-4,
            cooldown=2,
            min_lr=1e-7,
            eps=1e-8,
        )

        criterion = PHOSCLoss()

        mx_acc = 0.0
        best_epoch = 0

        for epoch in range(1, args.epochs + 1):
            mean_loss = train_one_epoch(model, criterion, data_loader_train, opt, device, epoch)

            acc_for_log = -1.0
            if validate_model:
                acc, _, __ = accuracy_test(model, data_loader_valid, device)
                acc_for_log = float(acc)

                if acc > mx_acc:
                    # remove previous best
                    prev = os.path.join(args.model, f'epoch{best_epoch}.pt')
                    if best_epoch != 0 and os.path.exists(prev):
                        os.remove(prev)

                    mx_acc = acc
                    best_epoch = epoch
                    torch.save(model.state_dict(), os.path.join(args.model, f'epoch{best_epoch}.pt'))

            # log
            with open(log_path, 'a') as f:
                f.write(f'{epoch},{mean_loss},{acc_for_log}\n')

            # step scheduler
            metric = acc_for_log if validate_model else mean_loss
            scheduler.step(metric)

            # (optional) print current LR
            lrs = [pg['lr'] for pg in opt.param_groups]
            print(f'Epoch {epoch} done | loss={mean_loss:.4f} | val_acc={acc_for_log:.4f} | lrs={lrs}')

    def testing():
        if not args.pretrained_weights or not os.path.exists(args.pretrained_weights):
            raise FileNotFoundError(
                f"Pretrained weights not found: {args.pretrained_weights}. "
                f"Point --pretrained_weights to something like {args.model}/epoch<N>.pt"
            )
        model.load_state_dict(torch.load(args.pretrained_weights, map_location=device))

        acc_seen, _, __ = accuracy_test(model, data_loader_test_seen, device)
        acc_unseen, _, __ = accuracy_test(model, data_loader_test_unseen, device)

        os.makedirs(args.model, exist_ok=True)
        with open(os.path.join(args.model, 'testresults.txt'), 'a') as f:
            f.write(f'{args.model} test results\n')
            f.write(f'Seen acc: {acc_seen}\n')
            f.write(f'Unseen acc: {acc_unseen}\n')

        print(f'accuracies of model: {args.model}')
        print('Seen accuracies:', acc_seen)
        print('Unseen accuracies:', acc_unseen)

    # ---- run ----
    if args.mode == 'train':
        training()
    elif args.mode == 'test':
        testing()
    else:
        # --mode pass: just build & summarize the model/datasets and exit
        print('PASS mode: model summarized, nothing else to do.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser('train ', parents=[get_args_parser()])
    main(parser.parse_args())
