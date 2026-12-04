"""
Inference (decoding):
    - translate(sentence, model_type="manual" | "pytorch" | "hf", method="greedy" | "beam")
        manual  - a_model_manual,  decoding with decode.py
        pytorch - b_model_pytorch, decoding with decode.py
        hf      - c_model_hf,      decoding with model.generate()

Run from the repo root:
    uv run python -m AttentionAllYouNeed.inference
"""
import torch
from datasets import load_dataset
from tokenizers import Tokenizer

from AttentionAllYouNeed.config import get_config, get_model_folder, latest_weights_file_path
from AttentionAllYouNeed.decode import greedy_decode, beam_search_decode   # shared by both models


################################################
#### Shared helpers
################################################

def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")


def load_tokenizers(config) -> tuple[Tokenizer, Tokenizer]:
    # tokenizers are saved next to the model weights: .../model_saved/{manual|pytorch}/tokenizer_{lang}.json
    folder = get_model_folder(config)
    if not folder.exists():
        raise FileNotFoundError(f"No folder {folder}: train the model first")
    tokenizer_src = Tokenizer.from_file(str(folder / config['tokenizer_file'].format(config['lang_src'])))
    tokenizer_tgt = Tokenizer.from_file(str(folder / config['tokenizer_file'].format(config['lang_tgt'])))
    return tokenizer_src, tokenizer_tgt


def load_checkpoint(model: torch.nn.Module, config, device: torch.device) -> None:
    # Load the latest trained weights into the model
    model_filename = latest_weights_file_path(config)
    if model_filename is None:
        raise FileNotFoundError(f"No checkpoint in {get_model_folder(config)}: train the model first")
    state = torch.load(model_filename, map_location=device)   # map_location: a checkpoint saved on CUDA also loads on MPS/CPU
    model.load_state_dict(state['model_state_dict'])
    model.eval()


def get_sentence(sentence: str | int, config) -> tuple[str, str]:
    # Instead of typing a sentence you can pass a number: index of a sentence in the dataset.
    # Returns (source sentence, reference translation or "" if none)
    if type(sentence) == int or sentence.isdigit():
        ds = load_dataset(config['datasource'], f"{config['lang_src']}-{config['lang_tgt']}", split='train')
        pair = ds[int(sentence)]['translation']
        return pair[config['lang_src']], pair[config['lang_tgt']]
    return sentence, ""


def prepare_source(sentence: str, tokenizer_src: Tokenizer, seq_len: int, device: torch.device) -> torch.Tensor:
    # Text -> fixed-size tensor of token ids, same format as encoder_input in BilingualDataset:
    #   [SOS] w1 w2 ... wn [EOS] [PAD] ... [PAD]   -> (1, seq_len)
    enc = tokenizer_src.encode(sentence)
    assert len(enc.ids) <= seq_len - 2, f"Sentence is too long: {len(enc.ids)} tokens, max is {seq_len - 2}"
    source = torch.cat([
        torch.tensor([tokenizer_src.token_to_id('[SOS]')], dtype=torch.int64),
        torch.tensor(enc.ids, dtype=torch.int64),
        torch.tensor([tokenizer_src.token_to_id('[EOS]')], dtype=torch.int64),
        torch.tensor([tokenizer_src.token_to_id('[PAD]')] * (seq_len - len(enc.ids) - 2), dtype=torch.int64),
    ], dim=0).to(device)
    return source.unsqueeze(0)   # add batch dimension: (seq_len) -> (1, seq_len)


def print_header(title: str, sentence: str, label: str) -> None:
    print(f"\n>>> {title}")
    print(f"{'SOURCE: ':>12}{sentence}")
    if label != "": print(f"{'TARGET: ':>12}{label}")
    print(f"{'PREDICTED: ':>12}", end='')


################################################
#### Translate (manual or pytorch model)
################################################

def translate(sentence: str | int, model_type: str = "manual", method: str = "greedy") -> str:
    config = get_config()

    # Preset: manual vs putorch inmplementation and greedy/beam
    if model_type == "manual":
        from AttentionAllYouNeed.a_model_manual.model import Transformer
        config['model_folder'] = f"{config['model_folder']}/manual"     # same as train_manual.py
    elif model_type == "pytorch":
        from AttentionAllYouNeed.b_model_pytorch.model import Transformer
        config['model_folder'] = f"{config['model_folder']}/pytorch"    # same as train_pytorch.py
        config['model_basename'] = 'pytorch_transl_model_'              # same as train_pytorch.py
    elif model_type == "hf":
        from AttentionAllYouNeed.c_model_hf.model import Transformer
        config['model_folder'] = f"{config['model_folder']}/hf"         # same as train_hf.py
        config['model_basename'] = 'hf_transl_model_'                   # same as train_hf.py
    else:
        raise ValueError(f"Unknown model_type: {model_type!r}, use 'manual', 'pytorch' or 'hf'")

    device = get_device()
    tokenizer_src, tokenizer_tgt = load_tokenizers(config)
    model = Transformer(config, tokenizer_src.get_vocab_size(), tokenizer_tgt.get_vocab_size()).to(device)
    load_checkpoint(model, config, device)

    # DECODING loop (translation)
    sentence, label = get_sentence(sentence, config)
    with torch.no_grad():
        source = prepare_source(sentence, tokenizer_src, config['seq_len'], device)
        # manual:  (1, 1, 1, seq_len); 1 = attend (broadcasts over heads and query positions)
        # pytorch: (1, seq_len),       True = [PAD]
        # hf:      (1, seq_len),       1 = attend
        source_mask = model.padding_mask(source, tokenizer_src.token_to_id('[PAD]'))   # each model builds its own convention

        print_header(f"{model_type}, {method}", sentence, label)
        if model_type == "hf":
            if method not in ("greedy", "beam"):
                raise ValueError(f"Unknown method: {method!r}, use 'greedy' or 'beam'")
            # HF generation instead of decode.py: num_beams=1 = greedy, 3 = beam search (same beam_size as decode.py)
            # prints the whole translation at the end (no word-by-word output)
            model_out = model.generate(
                input_ids=source, attention_mask=source_mask, max_length=config['seq_len'],
                num_beams=1 if method == "greedy" else 3, do_sample=False,
            )[0]   # (generated_len,): remove the batch dimension
            print(tokenizer_tgt.decode(model_out.tolist()))
        elif method == "greedy":
            model_out = greedy_decode(model, source, source_mask, tokenizer_tgt, config['seq_len'], device, verbose=True)
            print()
        elif method == "beam":
            model_out = beam_search_decode(model, source, source_mask, tokenizer_tgt, config['seq_len'], device)
            print(tokenizer_tgt.decode(model_out.tolist()))
        else:
            raise ValueError(f"Unknown method: {method!r}, use 'greedy' or 'beam'")

    return tokenizer_tgt.decode(model_out.tolist())


if __name__ == "__main__":
    test_sentence = "Who is Levin?"

    translate(test_sentence, model_type="manual", method="greedy")
    translate(test_sentence, model_type="manual", method="beam")

    translate(test_sentence, model_type="pytorch", method="greedy")
    translate(test_sentence, model_type="pytorch", method="beam")

    translate(test_sentence, model_type="hf", method="greedy")
    translate(test_sentence, model_type="hf", method="beam")
