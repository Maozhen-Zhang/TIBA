
python -m visual.main_visual \
--model smallcnn \
--dataset scd_10 \
--defense AdvDetect \
--attack jingleback \
--record results \
--result baseline \
--poisoning_rate 0.1 \
--learning_rate 0.0001 --batch_size 256 --num_epochs 50 --patience 999 \
--sample_rate 16000 --n_mfcc 40 --n_fft 400 --hop_length 160 --n_mels 40 \
--save_prepare_data --loading_prepare_data --save_prepare_data_backdoor --loading_prepare_data_backdoor

####################################################################################################################################
python -m visual.main_visual \
--model smallcnn \
--dataset scd_10 \
--defense AdvDetect \
--attack jingleback \
--record results \
--result baseline_13_2048_512 \
--poisoning_rate 0.1 \
--learning_rate 0.0001 --batch_size 256 --num_epochs 50 --patience 999 \
--sample_rate 16000 --n_mfcc 13 --n_fft 2048 --hop_length 512 --n_mels 40 \
--save_prepare_data --loading_prepare_data --save_prepare_data_backdoor --loading_prepare_data_backdoor


python -m visual.main_visual \
--model smallcnn \
--dataset scd_10 \
--defense AdvDetect \
--attack flowmur \
--record results \
--result baseline_13_2048_512 \
--poisoning_rate 0.1 \
--learning_rate 0.0001 --batch_size 256 --num_epochs 50 --patience 999 \
--sample_rate 16000 --n_mfcc 13 --n_fft 2048 --hop_length 512 --n_mels 40 \
--save_prepare_data --loading_prepare_data --save_prepare_data_backdoor --loading_prepare_data_backdoor
