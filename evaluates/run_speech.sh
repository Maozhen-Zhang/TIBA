python eval.py \
--model ResNet \
--dataset librispeech_30 \
--n_clients 20  --sample_client 10 --aggregate_rate 1 \
--n_malicious 4 --poisoning_rate_client 0.25 --poisoning_rate 1 \
--defense fedavg --attack tibafl --method mp3 --compress_ratio 16k  \
--local_epochs 5 --learning_rate 0.1 \
--local_epochs_bd 5 --learning_rate_bd 0.1 \
--batch_size 128 --num_epochs 400 --patience 999 \
--sample_rate 16000 --n_mfcc 13 --n_fft 2048 --hop_length 512 --n_mels 128 \
--iid --dirichlet_alpha 0.5 \
--record results --result baseline_13_2048_512 \
--visual \
--save_prepare_data  --save_prepare_data_backdoor \
--loading_prepare_data --loading_prepare_data_backdoor




python eval.py \
--model ResNet \
--dataset librispeech_30 \
--n_clients 20  --sample_client 10 --aggregate_rate 1 \
--n_malicious 4 --poisoning_rate_client 0.25 --poisoning_rate 1 \
--defense fedavg --attack tibafl --method mp3 --compress_ratio 32k  \
--local_epochs 5 --learning_rate 0.1 \
--local_epochs_bd 5 --learning_rate_bd 0.1 \
--batch_size 128 --num_epochs 400 --patience 999 \
--sample_rate 16000 --n_mfcc 13 --n_fft 2048 --hop_length 512 --n_mels 128 \
--iid --dirichlet_alpha 0.5 \
--record results --result baseline_13_2048_512 \
--visual \
--save_prepare_data  --save_prepare_data_backdoor \
--loading_prepare_data --loading_prepare_data_backdoor



python eval.py \
--model ResNet \
--dataset librispeech_30 \
--n_clients 20  --sample_client 10 --aggregate_rate 1 \
--n_malicious 4 --poisoning_rate_client 0.25 --poisoning_rate 1 \
--defense fedavg --attack tibafl --method opus --compress_ratio 16k  \
--local_epochs 5 --learning_rate 0.1 \
--local_epochs_bd 5 --learning_rate_bd 0.1 \
--batch_size 128 --num_epochs 400 --patience 999 \
--sample_rate 16000 --n_mfcc 13 --n_fft 2048 --hop_length 512 --n_mels 128 \
--iid --dirichlet_alpha 0.5 \
--record results --result baseline_13_2048_512 \
--visual \
--save_prepare_data  --save_prepare_data_backdoor --normalize \
--loading_prepare_data --loading_prepare_data_backdoor





python eval.py \
--model ResNet \
--dataset librispeech_30 \
--n_clients 20  --sample_client 10 --aggregate_rate 1 \
--n_malicious 4 --poisoning_rate_client 0.25 --poisoning_rate 1 \
--defense fedavg --attack tibafl --method downsample --d_sample_rate 12000 \
--local_epochs 5 --learning_rate 0.1 \
--local_epochs_bd 5 --learning_rate_bd 0.1 \
--batch_size 128 --num_epochs 400 --patience 999 \
--sample_rate 16000 --n_mfcc 13 --n_fft 2048 --hop_length 512 --n_mels 128 \
--iid --dirichlet_alpha 0.5 \
--record results --result baseline_13_2048_512 \
--visual \
--save_prepare_data  --save_prepare_data_backdoor \
--loading_prepare_data --loading_prepare_data_backdoor


#############################################################################

python eval.py \
--model ResNet \
--dataset librispeech_30 \
--n_clients 20  --sample_client 10 --aggregate_rate 1 \
--n_malicious 4 --poisoning_rate_client 0.25 --poisoning_rate 1 \
--defense fedavg --attack daba --method mp3 \
--local_epochs 5 --learning_rate 0.1 \
--local_epochs_bd 5 --learning_rate_bd 0.1 \
--batch_size 32 --num_epochs 400 --patience 999 \
--sample_rate 16000 --n_mfcc 13 --n_fft 2048 --hop_length 512 --n_mels 128 \
--iid --dirichlet_alpha 0.5 \
--record results --result baseline_13_2048_512 \
--visual \
--save_prepare_data  --save_prepare_data_backdoor \
--loading_prepare_data --loading_prepare_data_backdoor


python eval.py \
--model ResNet \
--dataset librispeech_30 \
--n_clients 20  --sample_client 10 --aggregate_rate 1 \
--n_malicious 4 --poisoning_rate_client 0.25 --poisoning_rate 1 \
--defense fedavg --attack jingleback \
--local_epochs 5 --learning_rate 0.1 \
--local_epochs_bd 5 --learning_rate_bd 0.1 \
--batch_size 32 --num_epochs 400 --patience 999 \
--sample_rate 16000 --n_mfcc 13 --n_fft 2048 --hop_length 512 --n_mels 128 \
--iid --dirichlet_alpha 0.5 \
--record results --result baseline_13_2048_512 \
--visual \
--save_prepare_data  --save_prepare_data_backdoor \
--loading_prepare_data --loading_prepare_data_backdoor


python eval.py \
--model ResNet \
--dataset librispeech_30 \
--n_clients 20  --sample_client 10 --aggregate_rate 1 \
--n_malicious 4 --poisoning_rate_client 0.25 --poisoning_rate 1 \
--defense fedavg --attack flowmur \
--local_epochs 5 --learning_rate 0.1 \
--local_epochs_bd 5 --learning_rate_bd 0.1 \
--batch_size 32 --num_epochs 400 --patience 999 \
--sample_rate 16000 --n_mfcc 13 --n_fft 2048 --hop_length 512 --n_mels 128 \
--iid --dirichlet_alpha 0.5 \
--record results --result baseline_13_2048_512 \
--visual \
--save_prepare_data  --save_prepare_data_backdoor \
--loading_prepare_data --loading_prepare_data_backdoor


python eval.py \
--model ResNet \
--dataset librispeech_30 \
--n_clients 20  --sample_client 10 --aggregate_rate 1 \
--n_malicious 4 --poisoning_rate_client 0.25 --poisoning_rate 1 \
--defense fedavg --attack speedmaster \
--local_epochs 5 --learning_rate 0.1 \
--local_epochs_bd 5 --learning_rate_bd 0.1 \
--batch_size 32 --num_epochs 400 --patience 999 \
--sample_rate 16000 --n_mfcc 13 --n_fft 2048 --hop_length 512 --n_mels 128 \
--iid --dirichlet_alpha 0.5 \
--record results --result baseline_13_2048_512 \
--visual \
--save_prepare_data  --save_prepare_data_backdoor \
--loading_prepare_data --loading_prepare_data_backdoor