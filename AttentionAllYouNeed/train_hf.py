# Train c_model_hf (MarianMTModel from HF transformers, from scratch).
# Same steps as train_pytorch.py; the differences:
#   - one forward call model(...) instead of encode / decode / project
#   - only padding masks (1 = attend); the causal mask is built inside the decoder
#   - validation uses model.generate() instead of decode.py

import os
import warnings
from datetime import datetime

import torch
import torch.nn as nn
import torchmetrics
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from AttentionAllYouNeed.c_model_hf.model import Transformer
from AttentionAllYouNeed.config import get_config, get_model_folder, get_weights_file_path, latest_weights_file_path
from AttentionAllYouNeed.dataset.build_dataset import get_ds
from AttentionAllYouNeed.utils import vizualize_model_by_keys


# Define the device
device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
print("Using device:", device)
device = torch.device(device)


def train_model(config):

    # Make sure the weights folder exists
    get_model_folder(config).mkdir(parents=True, exist_ok=True)

    # transform text corpus into datasets with encoder_input, decoder_input tensors
    train_dataloader, val_dataloader, tokenizer_src, tokenizer_tgt = get_ds(config)
    model = Transformer(config, tokenizer_src.get_vocab_size(), tokenizer_tgt.get_vocab_size()).to(device)
    src_pad_idx = tokenizer_src.token_to_id('[PAD]')
    tgt_pad_idx = tokenizer_tgt.token_to_id('[PAD]')

    vizualize_model_by_keys(model)
    print(model)

    writer = SummaryWriter(f"{config['experiment_name']}_{datetime.now():%Y-%m-%d_%H-%M}")   # Tensorboard: runs/transl_model_hf_2026-11-26_14-30
    optimizer = torch.optim.Adam(model.parameters(), lr=config['lr'], eps=1e-9)

    initial_epoch = 0
    global_step = 0

    # load checkpoint if config['preload'] is specified
    preload = config['preload']
    model_filename = latest_weights_file_path(config) if preload == 'latest' else get_weights_file_path(config, preload) if preload else None
    if model_filename:
        print(f'Preloading model {model_filename}')
        state = torch.load(model_filename, map_location=device)
        model.load_state_dict(state['model_state_dict'])
        initial_epoch = state['epoch'] + 1
        optimizer.load_state_dict(state['optimizer_state_dict'])
        global_step = state['global_step']
    else:
        print('No model to preload, starting from scratch')

    # make PAD does not contribute to the loss (labels are target tokens -> target [PAD])
    loss_fn = nn.CrossEntropyLoss(ignore_index=tgt_pad_idx, label_smoothing=0.1).to(device)

    ##### TRAIN LOOP
    for epoch in range(initial_epoch, config['num_epochs']):
        torch.cuda.empty_cache()
        model.train()               # set model back to a training mode
        batch_iterator = tqdm(train_dataloader, desc=f"Processing Epoch {epoch:02d}")

        for batch in batch_iterator:
            encoder_input = batch['encoder_input'].to(device)       # (B, seq_len)
            decoder_input = batch['decoder_input'].to(device)       # (B, seq_len)

            # masks in HF convention: 1 = attend, 0 = [PAD]; no causal mask - the decoder adds it itself
            src_pad_mask = model.padding_mask(encoder_input, src_pad_idx)   # (B, seq_len)
            tgt_pad_mask = model.padding_mask(decoder_input, tgt_pad_idx)   # (B, seq_len)

            # FORWARD pass: encoder, decoder and the projection layer in one call
            # (alternative: pass labels=... instead of decoder_input_ids; HF then shifts them right itself
            #  and returns out.loss, but without label smoothing - so we keep our own loss_fn, as in a/b)
            out = model(
                input_ids=encoder_input, attention_mask=src_pad_mask,
                decoder_input_ids=decoder_input, decoder_attention_mask=tgt_pad_mask,
            )
            proj_output = out.logits                                                                    # (B, seq_len, vocab_size)

            # Compute the loss
            label = batch['label'].to(device)   # (B, seq_len)
            loss = loss_fn(proj_output.view(-1, proj_output.size(-1)), label.view(-1))   # size(-1) = max(src, tgt) vocab, see model.py
            batch_iterator.set_postfix({"loss": f"{loss.item():6.3f}"})

            # Log the loss
            writer.add_scalar('train loss', loss.item(), global_step)
            writer.flush()

            # Backpropagate the loss
            loss.backward()

            # Update the weights
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            global_step += 1

        # Run validation at the end of every epoch
        _run_validation(
            model, val_dataloader, tokenizer_src, tokenizer_tgt, config['seq_len'], device,
            lambda msg: batch_iterator.write(msg), global_step, writer
        )

        # Save the model at the end of every epoch
        model_filename = get_weights_file_path(config, f"{epoch:02d}_{loss.item():5.2f}")
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'global_step': global_step
        }, model_filename)


def _run_validation(
        model, validation_ds, tokenizer_src, tokenizer_tgt, max_len, device,
        print_msg, global_step, writer, num_examples=2
):
    model.eval()
    count = 0
    src_pad_idx = tokenizer_src.token_to_id('[PAD]')

    source_texts = []
    expected = []
    predicted = []

    try:
        # get the console window width
        with os.popen('stty size', 'r') as console:
            _, console_width = console.read().split()
            console_width = int(console_width)
    except Exception:
        # If we can't get the console width, use 80 as default
        console_width = 80

    with torch.no_grad():   # disable gradient calculation
        for batch in validation_ds:
            count += 1
            encoder_input = batch["encoder_input"].to(device)   # (1, seq_len)
            assert encoder_input.size(0) == 1, "Batch size must be 1 for validation"

            # HF generation instead of decode.py: num_beams=1 = greedy; output starts with [SOS], like greedy_decode
            model_out = model.generate(
                input_ids=encoder_input, attention_mask=model.padding_mask(encoder_input, src_pad_idx),
                max_length=max_len, num_beams=1, do_sample=False,
            )[0]   # (generated_len,): remove the batch dimension

            source_text = batch["src_text"][0]
            target_text = batch["tgt_text"][0]
            model_out_text = tokenizer_tgt.decode(model_out.detach().cpu().tolist())

            source_texts.append(source_text)
            expected.append(target_text)
            predicted.append(model_out_text)

            # print_msg = tqdm's write(): print() would break the progress bar
            print_msg('-' * console_width)
            print_msg(f"{'SOURCE: ':>12}{source_text}")
            print_msg(f"{'TARGET: ':>12}{target_text}")
            print_msg(f"{'PREDICTED: ':>12}{model_out_text}")

            if count == num_examples:
                print_msg('-' * console_width)
                break

    if writer:
        # Compute the Char Error Rate
        cer = torchmetrics.CharErrorRate()(predicted, expected)
        writer.add_scalar('validation cer', cer, global_step)

        # Compute the Word Error Rate
        wer = torchmetrics.WordErrorRate()(predicted, expected)
        writer.add_scalar('validation wer', wer, global_step)

        # Compute the BLEU metric
        bleu = torchmetrics.BLEUScore()(predicted, [[e] for e in expected])   # BLEU expects a list of references per sentence
        writer.add_scalar('validation BLEU', bleu, global_step)
        writer.flush()


if __name__ == '__main__':
    warnings.filterwarnings("ignore")
    config = get_config()

    # Separate checkpoints and Tensorboard logs from the manual / pytorch models (different layer names)
    config['model_folder'] = f"{config['model_folder']}/hf"         # checkpoints + tokenizers -> model_saved/hf
    config['model_basename'] = 'hf_transl_model_'
    config['experiment_name'] = 'runs/transl_model_hf'

    train_model(config)

    print()
