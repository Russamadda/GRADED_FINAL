# DTE2502 - Graded assignment1: PHOSCnet TF to Pytorch conversion

This is a PHOSCnet version for recognizing handwritten words in images based on the PHOSCnet from the paper: *Anuj Rai, Narayanan C. Krishnan, Sukalpa Chanda:
Pho(SC)Net: An Approach Towards Zero-shot Word Image Recognition in Historical Documents. ICDAR (1) 2021: page:19-33* which will be used in the assignment.

python main.py --mode train `
  --model PHOSCnet_temporalpooling `
  --train_csv data/train.csv --train_folder data/train `
  --valid_csv data/valid.csv --valid_folder data/valid `
  --batch_size 64 --num_workers 0 --epochs 30

python main.py --mode test `
  --model PHOSCnet_temporalpooling `
  --pretrained_weights PHOSCnet_temporalpooling/epoch37.pt `
  --test_csv_seen data/test_seen.csv --test_folder_seen data/test_seen `
  --test_csv_unseen data/test_unseen.csv --test_folder_unseen data/test_unseen `
  --batch_size 64 --num_workers 0
